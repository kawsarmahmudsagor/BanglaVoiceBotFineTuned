from pathlib import Path
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from voicebot import stt
from voicebot.bn.runs import load_entries
from voicebot.catalog import load_catalog, by_slug
from voicebot.config import REPO_ROOT, Settings
from voicebot.web import create_app

CATALOG = REPO_ROOT / "server" / "voicebot" / "catalog.toml"


def test_entry_kwargs_sends_a_hf_repo_through_ensure_ct2(monkeypatch, tmp_path):
    monkeypatch.setattr("voicebot.bn.ct2.ensure_ct2", lambda m, *a, **k: f"/cache/{m.replace('/', '--')}")
    kw = stt.entry_kwargs(by_slug(load_catalog(CATALOG))["whisper-turbo-bn"])
    assert kw["model"] == "/cache/mozilla-ai--whisper-large-v3-turbo-bn" and kw["compute_type"] == "float16"


def test_entry_kwargs_keeps_other_models_untouched():
    from dataclasses import replace
    e = replace(by_slug(load_catalog(CATALOG))["whisper-turbo-bn"], model="small.en")
    assert stt.entry_kwargs(e)["model"] == "small.en"


def test_rescan_endpoint(tmp_path):
    seen = []
    fake = NS(attach=lambda *a: None, detach=lambda: None, close=lambda: None, rag_events=lambda: [],
              rescan=lambda entries: seen.append([e.slug for e in entries if e.engine != "tinyasr"]), catalog=lambda: [{"slug": "x"}])
    with TestClient(create_app(Settings.load(env={"VOICE_RUNS_ROOT": str(tmp_path / "none")}), session_factory=lambda s: fake)) as client:
        r = client.post("/api/catalog/rescan")
    assert r.status_code == 200 and r.json() == [{"slug": "x"}]
    base = [e.slug for e in load_entries(CATALOG, tmp_path / "none") if e.engine != "tinyasr"]  # + bangla-llm where its GGUF exists (VM)
    assert base[:14] == ["whisper-turbo-bn", "fish-transcribe-2-pro-free", "bangla-ctc-small", "indicf5", "chatterbox-bangla",
                         "cosyvoice3-bengali", "cosyvoice3-base", "fish-s3-pro-free", "gpt-6-luna", "gpt-oss-120b",
                         "nemotron-3-5-lightning", "deepseek-v4-1-flash-1017", "qwen3-5-9b",
                         "gemma-4-e4b"]
    assert seen == [base]


def test_rescan_endpoint_refuses_during_a_model_switch(tmp_path):
    fake = NS(attach=lambda *a: None, detach=lambda: None, close=lambda: None, rag_events=lambda: [],
              rescan=lambda entries: False, catalog=lambda: [])
    with TestClient(create_app(Settings.load(env={"VOICE_RUNS_ROOT": str(tmp_path / "none")}), session_factory=lambda s: fake)) as client:
        r = client.post("/api/catalog/rescan")
    assert r.status_code == 409 and "model switch" in r.json()["detail"]


def test_session_rescan_takes_the_switch_guard_and_pushes_the_catalog():
    from voicebot.catalog import Entry
    from voicebot.conversation import Conversation
    from voicebot.llm.base import GenerationParams
    from voicebot.models import ModelManager
    from voicebot.session import VoiceSession

    base = load_catalog(CATALOG)
    models = ModelManager(base, Settings.load(env={}), recorder_factory=None, tts_factory=None)
    models.current = {"stt_final": "whisper-turbo-bn", "stt_realtime": "off", "tts": "indicf5"}
    s = VoiceSession(backend=NS(close=lambda: None), audio=NS(output_format=None, recorder=None, set_sink=lambda f: None), stream=NS(),
                     conversation=Conversation("SYS", 10), params=GenerationParams(0.7, 0.8, 256), voice="v",
                     voices=["v"], info={}, models=models)
    events = []
    s.attach(events.append, lambda b: None)
    run = Entry(slug="r-12345678", kind="tts", role=None, engine="worker", model="/x", device="cuda", family="f5")
    s._switching.acquire()                      # a model switch is running
    assert s.rescan(base + [run]) is False and "r-12345678" not in models.entries and not events
    s._switching.release()
    assert s.rescan(base + [run]) is True and "r-12345678" in models.entries
    assert events[-1]["type"] == "catalog" and "r-12345678" in [e["slug"] for e in events[-1]["entries"]]
    assert not s._switching.locked()
