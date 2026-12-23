"""The voice service's internal API (/internal/*, revoice.internal) over a fake applier pool."""

import threading
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import uuid
from types import SimpleNamespace as NS

from voicebot import slot_parts
from voicebot.config import Settings

from reapp.services import agent_config_service
from revoice.app import create_app, start_service
from revoice.auth import Ticket
from revoice.config import VoiceConfig
from revoice import settings_apply
from revoice.settings_apply import SlotBuilder
from test_settings_apply import ENTRIES, ENV, FakeSession, Harness, cfg

TOKEN = "internal-secret"
AUTH = {"X-Internal-Token": TOKEN}


@pytest.fixture
def h():
    harness = Harness()
    yield harness
    harness.applier.close()


def client(h, token: str = TOKEN) -> TestClient:
    config = VoiceConfig(internal_token=token, jwt_secret="s")
    app = create_app(config, h.pool, lambda slot, ticket, emit: None, allowed_origins=[], applier=h.applier)
    return TestClient(app)


def test_internal_requires_token(h):
    c = client(h)
    assert c.get("/internal/status").status_code == 401
    assert c.get("/internal/status", headers={"X-Internal-Token": "wrong"}).status_code == 401
    assert c.post("/internal/apply").status_code == 401
    assert c.get("/internal/status", headers=AUTH).status_code == 200
    # An unset INTERNAL_TOKEN refuses everything, an empty header included.
    empty = client(h, token="")
    assert empty.get("/internal/status", headers={"X-Internal-Token": ""}).status_code == 401


def test_catalog_lists_selectable_entries(h):
    entries = client(h).get("/internal/catalog", headers=AUTH).json()
    by_slug = {e["slug"]: e for e in entries}
    assert "nemotron-rt" not in by_slug                    # realtime STT is not a choice here
    assert by_slug["r-f5"] == {"slug": "r-f5", "kind": "tts", "label": "Farhan F5", "family": "f5", "vram_mb": 3000,
                               "reasoning": False}
    assert by_slug["gpt-6-luna"]["reasoning"] is True and by_slug["gemma"]["reasoning"] is False
    assert by_slug["r-stt"]["label"] == "r-stt" and by_slug["r-stt"]["kind"] == "stt"


def test_refs_and_rescan(h):
    c = client(h)
    assert c.get("/internal/tts/refs", params={"model": "r-f5"}, headers=AUTH).json() == [{"id": "ref-r-f5"}]
    assert c.get("/internal/tts/refs", params={"model": "gemma"}, headers=AUTH).status_code == 404
    assert c.get("/internal/tts/refs", params={"model": "nope"}, headers=AUTH).status_code == 404
    entries = c.post("/internal/rescan", headers=AUTH).json()
    assert "r-new" in {e["slug"] for e in entries} and "r-new" in {e.slug for e in h.shared.entries}


def test_apply_and_status(h):
    c = client(h)
    h.saved = replace(h.saved, temperature=0.3)
    body = c.post("/internal/apply", headers=AUTH).json()
    assert body["version"] == 2
    h.applier.wait()
    status = c.get("/internal/status", headers=AUTH).json()
    assert status["slot_limit"] == 3 and status["pending_version"] is None and status["last_error"] is None
    assert [s["state"] for s in status["slots"]] == ["idle"] * 3 and status["draining"] is False


def test_learn_words_runs_on_request_and_after_a_settings_save(h):
    ran = threading.Semaphore(0)
    h.applier._learn_words = ran.release
    c = client(h)
    assert c.post("/internal/learn-words").status_code == 401
    assert c.post("/internal/learn-words", headers=AUTH).status_code == 202 and ran.acquire(timeout=2)
    c.post("/internal/apply", headers=AUTH)
    assert ran.acquire(timeout=2)


def test_preview_returns_wav_in_the_default_text(h):
    r = client(h).post("/internal/preview", json={"text": None, "draft": {"tts_ref": "r1"}}, headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content == b"RIFF-fake"
    _session, text, settings = h.synth_calls[0]
    assert text == "আসসালামু আলাইকুম, আমি আপনাকে কীভাবে সাহায্য করতে পারি?" and settings.tts_ref == "r1"


def test_preview_busy_409(h):
    for _ in range(3):
        h.pool.acquire()
    r = client(h).post("/internal/preview", json={"text": "হ্যালো", "draft": {}}, headers=AUTH)
    assert r.status_code == 409 and r.json() == {"detail": "All voice slots are busy"}


def test_preview_bad_draft_422(h):
    r = client(h).post("/internal/preview", json={"text": None, "draft": {"tts_model": "nope"}}, headers=AUTH)
    assert r.status_code == 422


def test_start_service_builds_the_slot_plan(monkeypatch, tmp_path):
    seen: dict = {}

    def build_shared(settings, **kw):
        seen["settings"] = settings
        return NS(entries=list(ENTRIES), settings=settings, llm_server=None, translit=None,
                  close=lambda: seen.update(closed=True))

    built: list = []

    def build(self, slot_id, settings):
        built.append((slot_id, settings.tts_model, self.logs_dir))
        return FakeSession(slot_id, settings)

    monkeypatch.setattr(slot_parts, "build_shared", build_shared)
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls, *a, **kw: ENV))
    monkeypatch.setattr(agent_config_service, "load", lambda: cfg(tts_model="fish-s2-pro"))
    monkeypatch.setattr(SlotBuilder, "__call__", build)
    monkeypatch.setattr(settings_apply, "gpu_free_mb", lambda: 32000)   # not this machine's GPU
    runtime = start_service(VoiceConfig(internal_token="t", jwt_secret="s", logs_dir=tmp_path))
    try:
        s = seen["settings"]
        assert (s.llama_parallel, s.llama_port, s.llama_container, s.llm_model) == (3, 8092, "realestate-llama",
                                                                                   "gpt-6-luna")
        assert built == [(0, "fish-s2-pro", tmp_path)] and runtime.applier.status()["slot_limit"] == 1
        slot = runtime.pool.slots[0]
        ticket = Ticket(channel="inbound", visitor_id=uuid.uuid4(), call_schedule_id=None)
        first = runtime.call_factory(slot, ticket, lambda e: None)
        second = runtime.call_factory(slot, ticket, lambda e: None)
        assert first._metrics is not None and first._metrics is second._metrics   # the slot's one dispatcher
    finally:
        runtime.close()
    assert seen["closed"] and slot.session.closed
