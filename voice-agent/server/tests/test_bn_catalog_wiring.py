from pathlib import Path
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from voicebot import stt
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


def test_rescan_endpoint(monkeypatch, tmp_path):
    seen = []
    fake = NS(attach=lambda *a: None, detach=lambda: None, close=lambda: None, rag_events=lambda: [],
              rescan=lambda entries: seen.append([e.slug for e in entries]), catalog=lambda: [{"slug": "x"}])
    monkeypatch.setenv("VOICE_RUNS_ROOT", str(tmp_path / "none"))
    with TestClient(create_app(Settings.load(env={}), session_factory=lambda s: fake)) as client:
        r = client.post("/api/catalog/rescan")
    assert r.status_code == 200 and r.json() == [{"slug": "x"}]
    assert seen == [["whisper-turbo-bn", "indicf5", "chatterbox-bangla", "cosyvoice3-bengali", "cosyvoice3-base"]]
