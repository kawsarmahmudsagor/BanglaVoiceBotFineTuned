import threading
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from ytds.api import create_app
from ytds.config import Settings
from ytds.events import EventBus
from ytds.runner import video_dir, vocals_path
from ytds.store import Store

SR = 16000


class FakeGpu:
    def __init__(self):
        self.unloaded: list[str] = []

    def unload(self, name):
        self.unloaded.append(name)


class FakeRunner:
    def __init__(self):
        self.calls, self.llm = [], None
        self.gpu = FakeGpu()
        self.in_flight: set[tuple[str, str]] = set()
        self.stop_on_skip = False  # True: Skip cancels the running stage at once

    def busy(self, dataset_id, video_id):
        return (dataset_id, video_id) in self.in_flight

    def start(self):
        self.calls.append(("start",))

    def stop(self, timeout=5.0):
        self.calls.append(("stop",))

    def enqueue(self, dataset_id):
        self.calls.append(("enqueue", dataset_id))

    def retry(self, dataset_id, video_id):
        self.calls.append(("retry", dataset_id, video_id))

    def start_video(self, dataset_id, video_id, cuts):
        self.calls.append(("start_video", dataset_id, video_id, cuts))

    def skip(self, dataset_id, video_id):
        self.calls.append(("skip", dataset_id, video_id))
        if self.stop_on_skip:
            self.in_flight.discard((dataset_id, video_id))

    def wait_free(self, dataset_id, video_id, timeout):
        return not self.busy(dataset_id, video_id)

    def retry_llm(self, dataset_id):
        self.calls.append(("retry_llm", dataset_id))

    def start_batch(self, dataset_id, video_id):
        self.calls.append(("start_batch", dataset_id, video_id))

    def resume_batch(self, dataset_id, video_id, credit_cap):
        self.calls.append(("resume_batch", dataset_id, video_id, credit_cap))

    def regenerate_clip(self, dataset_id, clip_id, reset_text):
        self.calls.append(("regenerate_clip", dataset_id, clip_id, reset_text))
        return {}

    def finish_batch(self, dataset_id, video_id):
        self.calls.append(("finish_batch", dataset_id, video_id))
        return 0


class FakeLlm:
    ok = True

    def __init__(self, host, model, api_key, timeout=120.0):
        self.host, self.model = host, model

    def show(self):
        return FakeLlm.ok


def fake_extract(url, download=False):
    if "evil" in url:
        return {"id": "../../etc"}
    if "bad" in url:
        raise RuntimeError("Unsupported URL: " + url)
    if "playlist" in url:
        return {"entries": [{"id": "vid1", "url": "https://y/vid1"}, {"id": "vid2", "url": "https://y/vid2"}]}
    return {"id": url.rsplit("/", 1)[-1]}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr("ytds.pipeline.download._default_extract", fake_extract)
    monkeypatch.setattr("ytds.api.settings.OllamaClient", FakeLlm)
    settings = Settings(data_dir=tmp_path / "var", export_dir=tmp_path / "import")
    store, bus, runner = Store(tmp_path / "ytds.db"), EventBus(min_interval_s=0), FakeRunner()
    app = create_app(settings, runner=runner, store=store, bus=bus)
    with TestClient(app) as client:
        yield client, store, bus, runner, settings


def _dataset_with_clips(store, clips, vid="vid1"):
    ds = store.create_dataset("spk", "")
    store.add_video(ds, vid, f"https://y/{vid}")
    base = {"video_id": vid, "status": "auto", "text_final": "ক", "text_source": "stt"}
    store.replace_clips(ds, vid, [{**base, "id": f"{vid}_{i:04d}", "idx": i, **c} for i, c in enumerate(clips)])
    return ds


def test_create_dataset_dedupes_urls(env):
    client, store, _, runner, _ = env
    urls = "https://y/playlist\nhttps://y/vid1\n\nhttps://y/bad\nhttps://y/vid3\n"
    r = client.post("/api/datasets", json={"name": "spk", "urls": urls})
    assert r.status_code == 200
    body = r.json()
    assert body["added"] == 3 and body["duplicates"] == 1
    assert [e["url"] for e in body["errors"]] == ["https://y/bad"]
    ds = body["dataset_id"]
    assert [v["id"] for v in store.list_videos(ds)] == ["vid1", "vid2", "vid3"]
    assert ("enqueue", ds) in runner.calls

    again = client.post(f"/api/datasets/{ds}/videos", json={"urls": "https://y/vid2\nhttps://y/vid4"})
    assert again.json() == {"dataset_id": ds, "added": 1, "duplicates": 1, "errors": []}
    assert client.post("/api/datasets", json={"name": "spk", "urls": "https://y/x"}).status_code == 409

    detail = client.get(f"/api/datasets/{ds}").json()
    assert detail["name"] == "spk" and len(detail["videos"]) == 4
    assert detail["videos"][0]["stages"]["download"] is False
    assert client.get("/api/datasets").json()[0]["id"] == ds


def test_video_actions(env):
    client, store, _, runner, settings = env
    ds = _dataset_with_clips(store, [{"start_s": 0, "end_s": 3}])
    assert client.post(f"/api/datasets/{ds}/videos/vid1/retry").status_code == 200
    assert client.post(f"/api/datasets/{ds}/videos/vid1/skip").status_code == 200
    assert ("retry", ds, "vid1") in runner.calls and ("skip", ds, "vid1") in runner.calls
    assert client.post(f"/api/datasets/{ds}/videos/nope/skip").status_code == 404
    work = video_dir(settings.data_dir, ds, "vid1")
    work.mkdir(parents=True)
    assert client.delete(f"/api/datasets/{ds}/videos/vid1").status_code == 200
    assert store.list_videos(ds) == [] and store.clips(ds) == [] and not work.exists()


def test_review_patch_approve_and_edit(env):
    client, store, _, _, _ = env
    ds = _dataset_with_clips(store, [
        {"start_s": 0, "end_s": 3, "status": "flagged", "cer": 0.2},
        {"start_s": 3, "end_s": 6, "status": "needs_review", "text_source": "translated"},
        {"start_s": 6, "end_s": 9, "status": "pending_llm", "text_final": None},
        {"start_s": 9, "end_s": 12},
    ])
    queue = client.get(f"/api/datasets/{ds}/review").json()
    assert [c["reason"] for c in queue["clips"]] == ["cer", "translated", "pending_llm"]
    assert queue["remaining"] == 3 and queue["reviewed"] == 0
    only = client.get(f"/api/datasets/{ds}/review", params={"reason": "translated"}).json()["clips"]
    assert [c["id"] for c in only] == ["vid1_0001"]

    r = client.patch(f"/api/datasets/{ds}/clips/vid1_0000", json={"text_final": "নতুন", "status": "approved"})
    assert r.status_code == 200 and r.json()["status"] == "approved" and r.json()["text_final"] == "নতুন"
    r = client.patch(f"/api/datasets/{ds}/clips/vid1_0001", json={"text_final": "সম্পাদিত"})
    assert r.json()["status"] == "needs_review" and r.json()["text_final"] == "সম্পাদিত"
    client.patch(f"/api/datasets/{ds}/clips/vid1_0002", json={"status": "rejected"})
    assert client.patch(f"/api/datasets/{ds}/clips/vid1_0002", json={"status": "auto"}).status_code == 422
    assert client.patch(f"/api/datasets/{ds}/clips/nope", json={"status": "approved"}).status_code == 404

    queue = client.get(f"/api/datasets/{ds}/review").json()
    assert [c["id"] for c in queue["clips"]] == ["vid1_0001"]
    assert queue["remaining"] == 1 and queue["reviewed"] == 2
    approved = client.get(f"/api/datasets/{ds}/review", params={"status": "approved"}).json()["clips"]
    assert [(c["id"], c["reason"]) for c in approved] == [("vid1_0000", "cer")]


def test_review_disagree_reason_and_filter(env):
    client, store, _, _, _ = env
    ds = _dataset_with_clips(store, [
        {"start_s": 0, "end_s": 3, "status": "flagged", "flag": "disagree"},
        {"start_s": 3, "end_s": 6, "status": "flagged", "cer": 0.2},
    ])
    r = client.get(f"/api/datasets/{ds}/review", params={"reason": "disagree"})
    assert r.status_code == 200
    assert [c["flag"] for c in r.json()["clips"]] == ["disagree"]
    assert [c["reason"] for c in client.get(f"/api/datasets/{ds}/review").json()["clips"]] == ["disagree", "cer"]


def test_review_reason_new_pipeline_clips_ignore_legacy_cer(env):
    client, store, _, _, _ = env
    ds = _dataset_with_clips(store, [
        {"start_s": 0, "end_s": 3, "status": "needs_review", "cer": 0.03, "text_pick": "b"},
        {"start_s": 3, "end_s": 6, "status": "flagged", "cer": 0.4, "text_pick": "a", "flag": "disagree"},
        {"start_s": 6, "end_s": 9, "status": "needs_review", "cer": 0.02, "text_pick": "b", "flag": "unsplit"},
        {"start_s": 9, "end_s": 12, "status": "flagged", "cer": 0.2},                  # legacy: no pick
        {"start_s": 12, "end_s": 15, "status": "auto", "cer": None, "text_pick": None},  # legacy auto
    ])
    from ytds.api.review import review_reason

    rows = {c["id"]: review_reason(c) for c in store.clips(ds)}
    assert rows == {"vid1_0000": "review", "vid1_0001": "disagree", "vid1_0002": "review",
                    "vid1_0003": "cer", "vid1_0004": "auto"}
    queue = client.get(f"/api/datasets/{ds}/review").json()["clips"]  # every new clip is in the queue
    assert [(c["id"], c["reason"]) for c in queue] == [("vid1_0000", "review"), ("vid1_0001", "disagree"),
                                                       ("vid1_0002", "review"), ("vid1_0003", "cer")]
    r = client.get(f"/api/datasets/{ds}/review", params={"reason": "review"})
    assert [c["id"] for c in r.json()["clips"]] == ["vid1_0000", "vid1_0002"]
    auto = client.get(f"/api/datasets/{ds}/review", params={"status": "auto"}).json()["clips"]
    assert [(c["id"], c["reason"]) for c in auto] == [("vid1_0004", "auto")]
    r = client.patch(f"/api/datasets/{ds}/clips/vid1_0000", json={"status": "approved"})
    assert r.json()["status"] == "approved" and r.json()["reason"] == "review"


def test_export_counts_unapproved_new_clips_as_unreviewed(env):
    client, store, _, _, _ = env
    ds = _dataset_with_clips(store, [
        {"start_s": 0, "end_s": 3},                                                   # legacy auto: exports
        {"start_s": 3, "end_s": 6, "status": "needs_review", "text_pick": "b", "cer": 0.01},
        {"start_s": 6, "end_s": 9, "status": "approved", "text_pick": "a", "cer": 0.01},
    ])
    r = client.post(f"/api/datasets/{ds}/export", json={})
    assert r.status_code == 409 and r.json() == {"unreviewed": 1}


def test_export_409_with_unreviewed(env):
    client, store, _, _, _ = env
    ds = _dataset_with_clips(store, [
        {"start_s": 0, "end_s": 3},
        {"start_s": 3, "end_s": 6, "status": "needs_review", "text_source": "translated"},
    ])
    r = client.post(f"/api/datasets/{ds}/export", json={})
    assert r.status_code == 409 and r.json() == {"unreviewed": 1}

    ds2 = store.create_dataset("empty", "")
    r = client.post(f"/api/datasets/{ds2}/export", json={})
    assert r.status_code == 409 and r.json() == {"error": "nothing to export"}


def test_export_runs_in_background_and_reports_over_ws(env, monkeypatch):
    client, store, _, _, settings = env
    ds = _dataset_with_clips(store, [{"start_s": 0, "end_s": 3}])
    seen = {}
    release = threading.Event()

    def fake_export(store_, dataset_id, out_dir, on_progress, *, data_dir, skip_unreviewed_translated, settings):
        seen.update(out_dir=out_dir, data_dir=data_dir, skip=skip_unreviewed_translated)
        assert settings is env[4]  # provenance resolves model paths from the app's settings
        release.wait(5)
        on_progress(1, 1)
        return {"clips": 1}

    monkeypatch.setattr("ytds.api.dataset.export_dataset", fake_export)
    with client.websocket_connect(f"/ws/datasets/{ds}") as ws:
        r = client.post(f"/api/datasets/{ds}/export", json={})
        assert r.status_code == 202
        assert client.post(f"/api/datasets/{ds}/export", json={}).status_code == 409  # already running
        release.set()
        assert ws.receive_json() == {"type": "progress", "dataset_id": ds, "stage": "export", "done": 1, "total": 1}
        assert ws.receive_json() == {"type": "stage_done", "dataset_id": ds, "stage": "export",
                                     "summary": {"clips": 1}}
    assert seen == {"out_dir": settings.export_dir / "spk", "data_dir": settings.data_dir, "skip": False}


def test_export_skip_unreviewed_translated(env, monkeypatch):
    client, store, _, _, _ = env
    ds = _dataset_with_clips(store, [
        {"start_s": 0, "end_s": 3},
        {"start_s": 3, "end_s": 6, "status": "needs_review", "text_source": "translated"},
    ])
    seen = {}

    def fake_export(store_, dataset_id, out_dir, on_progress, *, data_dir, skip_unreviewed_translated, settings):
        seen["skip"] = skip_unreviewed_translated
        return {"clips": 1}

    monkeypatch.setattr("ytds.api.dataset.export_dataset", fake_export)
    r = client.post(f"/api/datasets/{ds}/export", json={"skip_unreviewed_translated": True})
    assert r.status_code == 202
    for _ in range(200):
        if seen and not client.app.state.exports:
            break
        time.sleep(0.01)
    assert seen == {"skip": True}

    # unreviewed translated clips never count as exportable
    store.update_clip(ds, "vid1_0000", status="rejected")
    r = client.post(f"/api/datasets/{ds}/export", json={"skip_unreviewed_translated": True})
    assert r.status_code == 409 and r.json() == {"error": "nothing to export"}


def test_retry_llm(env):
    client, store, _, runner, _ = env
    ds = store.create_dataset("spk", "")
    r = client.post(f"/api/datasets/{ds}/retry-llm")
    assert r.status_code == 202 and r.json() == {"ok": True}
    assert ("retry_llm", ds) in runner.calls
    assert client.post("/api/datasets/nope/retry-llm").status_code == 404


def test_stats(env):
    client, store, _, _, _ = env
    ds = _dataset_with_clips(store, [
        {"start_s": 0, "end_s": 36},
        {"start_s": 36, "end_s": 72},
        {"start_s": 72, "end_s": 75, "status": "dropped", "drop_reason": "dnsmos"},
        {"start_s": 75, "end_s": 78, "status": "rejected"},
        {"start_s": 78, "end_s": 80, "status": "flagged"},
    ])
    s = client.get(f"/api/datasets/{ds}/stats").json()
    assert s["clips_kept"] == 2 and s["hours_kept"] == pytest.approx(72 / 3600)
    assert s["dropped"]["dnsmos"] == 1 and s["dropped"]["rejected"] == 1 and s["dropped"]["unreviewed"] == 1
    assert s["videos"][0]["video_id"] == "vid1" and s["videos"][0]["clips_kept"] == 2
    assert sum(v["clips"] for v in s["splits"].values()) == 2
    assert sum(v["hours"] for v in s["splits"].values()) == pytest.approx(72 / 3600)


def test_ws_receives_published_event(env):
    client, _, bus, _, _ = env
    with client.websocket_connect("/ws/datasets/ds1") as ws:
        bus.publish({"type": "log", "dataset_id": "other", "message": "not mine"})
        bus.publish({"type": "stage_done", "dataset_id": "ds1", "video_id": "v", "stage": "download"})
        assert ws.receive_json() == {"type": "stage_done", "dataset_id": "ds1", "video_id": "v", "stage": "download"}


def test_clip_audio_supports_range(env):
    client, store, _, _, settings = env
    ds = _dataset_with_clips(store, [{"start_s": 0.5, "end_s": 1.5}])
    vocals = vocals_path(settings.data_dir, ds, "vid1")
    vocals.parent.mkdir(parents=True)
    sf.write(vocals, np.zeros(2 * SR, dtype=np.float32), SR, subtype="PCM_16")

    r = client.get(f"/api/datasets/{ds}/clips/vid1_0000/audio", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100
    cached = video_dir(settings.data_dir, ds, "vid1") / "clips" / "vid1_0000.wav"
    assert sf.info(cached).frames == SR
    full = client.get(f"/api/datasets/{ds}/clips/vid1_0000/audio")
    assert full.status_code == 200 and full.headers["content-type"] == "audio/wav"
    assert client.get(f"/api/datasets/{ds}/clips/nope/audio").status_code == 404


def test_health_shape(env):
    client = env[0]
    body = client.get("/api/health").json()
    assert set(body) == {"llm_ok", "cuda", "ffmpeg"} and all(isinstance(v, bool) for v in body.values())
    assert body["llm_ok"] is True


def test_settings_roundtrip_updates_live_llm(env, tmp_path):
    client, store, _, runner, settings = env
    got = client.get("/api/settings").json()
    assert got["llm_host"] == settings.ollama_host and got["llm_model"] == settings.llm_model
    assert got["thresholds"]["min_bn_ratio"] == 0.5 and got["cookies_path"] == ""

    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n")
    body = {"thresholds": {**got["thresholds"], "min_bn_ratio": 0.7}, "cookies_path": str(cookies),
            "llm_host": "http://h:1", "llm_model": "m2"}
    assert client.put("/api/settings", json=body).status_code == 200
    assert store.get_thresholds().min_bn_ratio == 0.7 and store.get_setting("cookies_path") == str(cookies)
    assert (runner.llm.host, runner.llm.model) == ("http://h:1", "m2")
    assert client.put("/api/settings", json={"cookies_path": str(tmp_path / "missing.txt")}).status_code == 400

    FakeLlm.ok = False
    try:
        r = client.post("/api/settings/llm-test").json()
    finally:
        FakeLlm.ok = True
    assert r["ok"] is False and "m2" in r["error"]

    ds = store.create_dataset("d", "")
    assert client.put(f"/api/datasets/{ds}", json={"speaker": "Rahim"}).status_code == 200
    assert store.get_dataset(ds)["speaker"] == "Rahim"


def test_llm_gpu_in_env_decides_the_llm(env):
    """LLM_GPU=vm: the VM's host and model are used and shown; Settings-page values are not stored."""
    client, store, _, runner, settings = env
    settings.llm_gpu = "vm"
    got = client.get("/api/settings").json()
    assert (got["llm_gpu"], got["llm_host"], got["llm_model"]) == (
        "vm", settings.ollama_host_vm, settings.llm_model_vm)
    r = client.put("/api/settings", json={"llm_host": "http://h:1", "llm_model": "m2"})
    assert r.status_code == 200 and r.json()["llm_host"] == settings.ollama_host_vm
    assert store.get_setting("llm_host") is None
    FakeLlm.ok = False
    try:
        err = client.post("/api/settings/llm-test").json()["error"]
    finally:
        FakeLlm.ok = True
    assert settings.llm_model_vm in err and settings.ollama_host_vm in err


def test_lifespan_starts_and_stops_runner(tmp_path):
    runner = FakeRunner()
    app = create_app(Settings(data_dir=tmp_path), runner=runner, store=Store(tmp_path / "db"), bus=EventBus())
    with TestClient(app):
        assert runner.calls == [("start",)]
    assert runner.calls == [("start",), ("stop",)]


def test_default_runner_wiring_passes_cookies_and_store_llm(tmp_path, monkeypatch):
    from ytds.runner import JobRunner

    calls = []
    monkeypatch.setattr("ytds.pipeline.download.download", lambda *a, **k: calls.append(k) or {})
    store = Store(tmp_path / "ytds.db")
    store.set_setting("llm_model", "from-settings-page")
    app = create_app(Settings(data_dir=tmp_path), store=store, bus=EventBus())
    runner = app.state.runner
    assert isinstance(runner, JobRunner) and runner.llm.model == "from-settings-page"
    assert sorted(runner.gpu._loaders) == ["demucs", "ecapa", "model_a", "model_b"]

    runner.stages.download("v", "u", tmp_path, lambda d, t: None)
    store.set_setting("cookies_path", str(tmp_path / "cookies.txt"))
    runner.stages.download("v", "u", tmp_path, lambda d, t: None)
    assert calls == [{"cookies": None}, {"cookies": tmp_path / "cookies.txt"}]


@pytest.mark.parametrize("name", ["", "   ", "a/b", "a\\b", "..", "a\\..\\b", "a\tb", "C:x", "/abs", "a<b", 'a"b', "a|b", "a?", "a*", "x."])
def test_create_dataset_rejects_unsafe_names(env, name):
    client, store = env[0], env[1]
    assert client.post("/api/datasets", json={"name": name, "urls": "https://y/vid1"}).status_code == 400
    assert store.list_datasets() == []


def test_invalid_video_id_is_a_per_line_error(env):
    client, store = env[0], env[1]
    body = client.post("/api/datasets", json={"name": "spk", "urls": "https://y/evil\nhttps://y/vid1"}).json()
    assert body["added"] == 1 and [e["url"] for e in body["errors"]] == ["https://y/evil"]
    assert [v["id"] for v in store.list_videos(body["dataset_id"])] == ["vid1"]


def test_export_refuses_unrelated_existing_out_dir(env, monkeypatch):
    client, store, _, _, settings = env
    ds = _dataset_with_clips(store, [{"start_s": 0, "end_s": 3}])
    monkeypatch.setattr("ytds.api.dataset.export_dataset", lambda *a, **k: {"clips": 1})
    target = settings.export_dir / "spk"
    target.mkdir(parents=True)
    (target / "keep.txt").write_text("mine")
    r = client.post(f"/api/datasets/{ds}/export", json={})
    assert r.status_code == 409 and r.json() == {"error": "out_dir exists and is not a previous export"}
    assert (target / "keep.txt").read_text() == "mine"

    other = settings.export_dir / "previous"
    other.mkdir()
    (other / "metadata.csv").write_text("file,text,speaker,split\n")
    assert client.post(f"/api/datasets/{ds}/export", json={"out_dir": str(other)}).status_code == 202


def test_video_actions_409_while_exporting(env):
    client, store = env[0], env[1]
    ds = _dataset_with_clips(store, [{"start_s": 0, "end_s": 3}])
    client.app.state.exports.add(ds)
    assert client.post(f"/api/datasets/{ds}/videos/vid1/retry").status_code == 409
    assert client.delete(f"/api/datasets/{ds}/videos/vid1").status_code == 409
    assert [v["id"] for v in store.list_videos(ds)] == ["vid1"]


def test_approve_with_empty_text_is_422(env):
    client, store = env[0], env[1]
    ds = _dataset_with_clips(store, [{"start_s": 0, "end_s": 3, "status": "pending_llm", "text_final": None}])
    url = f"/api/datasets/{ds}/clips/vid1_0000"
    assert client.patch(url, json={"status": "approved"}).status_code == 422
    assert client.patch(url, json={"status": "approved", "text_final": "  "}).status_code == 422
    assert store.get_clip(ds, "vid1_0000")["status"] == "pending_llm"
    assert client.patch(url, json={"status": "approved", "text_final": "ক"}).status_code == 200


def test_settings_lists_stage_models(env):
    client = env[0]
    client.put("/api/settings", json={"llm_model": "m3"})
    models = client.get("/api/settings").json()["models"]
    assert set(models) == {"separate", "vad", "dnsmos", "speaker", "model_a", "model_b", "llm"}
    assert "translate" not in models
    assert models["separate"] == "htdemucs" and models["llm"] == "m3"
    assert models["model_a"].startswith("Whisper") and models["model_b"].startswith("Qwen3-ASR 0.6B")


def test_settings_transcription_choices(env, tmp_path):
    client, store, _, runner, _ = env
    body = client.get("/api/settings").json()
    tr = body["transcription"]
    assert tr["a"]["current"] == "whisper-bn-ft2" and tr["b"]["current"] == "qwen3-asr-bn-ft1"
    opts = tr["a"]["options"] + tr["b"]["options"]
    assert len(opts) == 5
    assert all(set(o) == {"id", "label", "available", "expected"} for o in opts)
    moz = next(o for o in opts if o["id"] == "whisper-bn-mozilla")
    assert moz["available"] is True and moz["expected"] == "mozilla-ai/whisper-large-v3-turbo-bn"

    r = client.put("/api/settings", json={"model_a": "whisper-bn-mozilla"})
    assert r.status_code == 200
    assert r.json()["transcription"]["a"]["current"] == "whisper-bn-mozilla"
    assert store.get_setting("model_a") == "whisper-bn-mozilla"
    assert runner.gpu.unloaded == ["model_a"]

    assert client.put("/api/settings", json={"model_b": "whisper-bn-ft1"}).status_code == 422
    assert client.put("/api/settings", json={"model_a": "nope"}).status_code == 422
    assert store.get_setting("model_b") is None and runner.gpu.unloaded == ["model_a"]


def test_settings_rejects_unavailable_local_model(tmp_path, monkeypatch):
    monkeypatch.setattr("ytds.api.settings.OllamaClient", FakeLlm)
    missing = str(tmp_path / "no-such-model")
    settings = Settings(data_dir=tmp_path / "var", model_a_path=missing)
    runner = FakeRunner()
    app = create_app(settings, runner=runner, store=Store(tmp_path / "ytds.db"), bus=EventBus())
    with TestClient(app) as client:
        a = client.get("/api/settings").json()["transcription"]["a"]["options"][0]
        assert a == {"id": "whisper-bn-ft2", "label": a["label"], "available": False, "expected": missing}
        client.put("/api/settings", json={"model_a": "whisper-bn-mozilla"})
        r = client.put("/api/settings", json={"model_a": "whisper-bn-ft2"})
        assert r.status_code == 422 and missing in r.json()["detail"]
        assert runner.gpu.unloaded == ["model_a"]


@pytest.mark.parametrize("status", ["queued", "running", "skipped", "failed"])
def test_delete_refused_while_stage_will_not_stop(env, status):
    client, store, _, runner, _ = env
    ds = _dataset_with_clips(store, [{"start_s": 0, "end_s": 3}])
    store.update_video(ds, "vid1", status=status)
    runner.in_flight.add((ds, "vid1"))  # a stage that does not stop in time
    r = client.delete(f"/api/datasets/{ds}/videos/vid1")
    assert r.status_code == 409
    assert r.json()["detail"] == "video is still stopping; try again in a few seconds"
    assert ("skip", ds, "vid1") in runner.calls  # delete asked the stage to stop
    assert [v["id"] for v in store.list_videos(ds)] == ["vid1"]


def test_delete_stops_a_running_video_then_deletes(env):
    client, store, _, runner, _ = env
    ds = _dataset_with_clips(store, [{"start_s": 0, "end_s": 3}])
    store.update_video(ds, "vid1", status="running")
    runner.in_flight.add((ds, "vid1"))
    runner.stop_on_skip = True
    assert client.delete(f"/api/datasets/{ds}/videos/vid1").status_code == 200
    assert ("skip", ds, "vid1") in runner.calls and store.list_videos(ds) == []


def test_review_lists_auto_clips_on_request(env):
    client, store, _, _, _ = env
    ds = _dataset_with_clips(store, [
        {"start_s": 0, "end_s": 3, "status": "auto", "text_source": "stt", "cer": None, "text_final": "এক"},
        {"start_s": 3, "end_s": 6, "status": "flagged", "text_source": "stt", "cer": 0.2},
    ])
    queue = client.get(f"/api/datasets/{ds}/review").json()
    assert [c["id"] for c in queue["clips"]] == ["vid1_0001"]  # auto clips are not in the default queue
    auto = client.get(f"/api/datasets/{ds}/review", params={"status": "auto"}).json()["clips"]
    assert [(c["id"], c["reason"]) for c in auto] == [("vid1_0000", "auto")]
    r = client.patch(f"/api/datasets/{ds}/clips/vid1_0000", json={"status": "approved"})
    approved = client.get(f"/api/datasets/{ds}/review", params={"status": "approved"}).json()["clips"]
    assert r.status_code == 200 and [c["reason"] for c in approved] == ["auto"]


def test_settings_resending_current_unavailable_model_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr("ytds.api.settings.OllamaClient", FakeLlm)
    settings = Settings(data_dir=tmp_path / "var", model_a_path=str(tmp_path / "no-such-model"))
    runner, store = FakeRunner(), Store(tmp_path / "ytds.db")
    app = create_app(settings, runner=runner, store=store, bus=EventBus())
    with TestClient(app) as client:
        body = client.get("/api/settings").json()
        body["thresholds"]["clip_min_s"] = 14.0
        r = client.put("/api/settings", json={"thresholds": body["thresholds"], "model_a": "whisper-bn-ft2"})
        assert r.status_code == 200
        assert store.get_thresholds().clip_min_s == 14.0
        assert runner.gpu.unloaded == []
        assert client.put("/api/settings", json={"model_a": "qwen3-asr-bn-ft1"}).status_code == 422


def test_create_empty_dataset_needs_allow_empty(env):
    client, store, _, runner, _ = env
    assert client.post("/api/datasets", json={"name": "spk", "urls": ""}).status_code == 400
    r = client.post("/api/datasets", json={"name": "spk", "urls": "", "allow_empty": True})
    assert r.status_code == 200
    body = r.json()
    assert body["added"] == 0 and body["duplicates"] == 0 and body["errors"] == []
    assert store.get_dataset(body["dataset_id"])["name"] == "spk"
    assert store.list_videos(body["dataset_id"]) == []
    assert ("enqueue", body["dataset_id"]) not in runner.calls


# STT provider (spec 2026-12-03 ElevenLabs §6)
KEYS = "sk_alpha111,sk_beta222,sk_gamma333"


def _keyed_client(tmp_path, monkeypatch, keys=KEYS):
    monkeypatch.setattr("ytds.api.settings.OllamaClient", FakeLlm)
    settings = Settings(data_dir=tmp_path / "var", elevenlabs_api_keys=keys)
    store = Store(tmp_path / "ytds.db")
    return TestClient(create_app(settings, runner=FakeRunner(), store=store, bus=EventBus())), store


def test_settings_stt_block(tmp_path, monkeypatch):
    client, _ = _keyed_client(tmp_path, monkeypatch)
    with client:
        r = client.get("/api/settings")
        assert r.json()["stt"] == {"provider": "local", "keys": 3, "exhausted": 0, "dead": 0, "model": "scribe_v3"}
        assert not any(k in r.text for k in KEYS.split(","))


def test_put_stt_provider_requires_keys(env, tmp_path, monkeypatch):
    client, store = env[0], env[1]
    assert client.put("/api/settings", json={"stt_provider": "elevenlabs"}).status_code == 422
    assert store.stt_provider() == "local"
    keyed, kstore = _keyed_client(tmp_path / "k", monkeypatch)
    with keyed:
        r = keyed.put("/api/settings", json={"stt_provider": "elevenlabs"})
        assert r.status_code == 200 and r.json()["stt"]["provider"] == "elevenlabs"
        assert kstore.stt_provider() == "elevenlabs"
        assert not any(k in r.text for k in KEYS.split(","))


def test_put_stt_provider_rejects_unknown(env):
    client, store = env[0], env[1]
    assert client.put("/api/settings", json={"stt_provider": "openai"}).status_code == 422
    assert store.get_setting("stt_provider") is None


def test_stage_models_elevenlabs_label(tmp_path, monkeypatch):
    client, _ = _keyed_client(tmp_path, monkeypatch)
    with client:
        client.put("/api/settings", json={"stt_provider": "elevenlabs"})
        a = client.get("/api/settings").json()["models"]["model_a"]
        assert a.startswith("ElevenLabs scribe_v3 (fallback: Whisper")


# --- trimming clips in review (spec 2026-12-03-ytds-review-trim) ---

def _trim_clip(store):
    return _dataset_with_clips(store, [{"start_s": 10.0, "end_s": 20.0, "text_final": "এক দুই তিন।"}])


def _patch(client, ds, body, clip="vid1_0000"):
    return client.patch(f"/api/datasets/{ds}/clips/{clip}", json=body)


def test_trim_saves_bounds_and_originals_once(env):
    client, store, *_ = env
    ds = _trim_clip(store)
    r = _patch(client, ds, {"start_s": 11, "end_s": 18, "text_final": "এক দুই।"})
    assert r.status_code == 200
    c = store.get_clip(ds, "vid1_0000")
    assert (c["start_s"], c["end_s"], c["text_final"]) == (11, 18, "এক দুই।")
    assert (c["cut_from_start_s"], c["cut_from_end_s"], c["cut_from_text"]) == (10, 20, "এক দুই তিন।")
    assert r.json()["cut_from_start_s"] == 10
    assert _patch(client, ds, {"end_s": 15}).status_code == 200
    c = store.get_clip(ds, "vid1_0000")
    assert (c["start_s"], c["end_s"], c["cut_from_end_s"], c["cut_from_text"]) == (11, 15, 20, "এক দুই তিন।")


def test_trim_rejects_bad_bounds(env):
    client, store, *_ = env
    ds = _trim_clip(store)
    for body in ({"start_s": 9.5}, {"end_s": 20.5}, {"start_s": 15, "end_s": 15}, {"start_s": 12, "end_s": 12.9}):
        assert _patch(client, ds, body).status_code == 422, body
    assert _patch(client, ds, {"start_s": 11, "end_s": 18}).status_code == 200
    assert _patch(client, ds, {"start_s": 10.2}).status_code == 200  # still inside the original span
    assert store.get_clip(ds, "vid1_0000")["cut_from_start_s"] == 10


def test_trim_reset_restores(env):
    client, store, *_ = env
    ds = _trim_clip(store)
    _patch(client, ds, {"start_s": 11, "end_s": 18, "text_final": "এক দুই।"})
    assert _patch(client, ds, {"reset": True, "end_s": 15}).status_code == 422
    r = _patch(client, ds, {"reset": True})
    assert r.status_code == 200
    c = store.get_clip(ds, "vid1_0000")
    assert (c["start_s"], c["end_s"], c["text_final"]) == (10, 20, "এক দুই তিন।")
    assert c["cut_from_start_s"] is None and c["cut_from_end_s"] is None and c["cut_from_text"] is None
    assert _patch(client, ds, {"reset": True}).status_code == 422


def test_trim_with_approve_in_one_request(env):
    client, store, *_ = env
    ds = _trim_clip(store)
    r = _patch(client, ds, {"end_s": 15, "text_final": "এক।", "status": "approved"})
    assert r.status_code == 200
    c = store.get_clip(ds, "vid1_0000")
    assert (c["status"], c["end_s"], c["text_final"]) == ("approved", 15, "এক।")


def test_clip_words_inside_original_span(env):
    client, store, *_ = env
    ds = _trim_clip(store)
    store.replace_pieces(ds, "vid1", [
        {"idx": 0, "range_idx": 0, "start_s": 9.0, "end_s": 10.6, "stt_source": "elevenlabs",
         "words": [{"text": "a", "start": 9.0, "end": 9.5}, {"text": "b", "start": 10.2, "end": 10.6}]},
        {"idx": 1, "range_idx": 0, "start_s": 19.0, "end_s": 20.5, "stt_source": "elevenlabs",
         "words": [{"text": "c", "start": 19.0, "end": 19.8}, {"text": "d", "start": 20.1, "end": 20.5}]},
        {"idx": 2, "range_idx": 0, "start_s": 12.0, "end_s": 13.0},
    ])
    url = f"/api/datasets/{ds}/clips/vid1_0000/words"
    assert [w["text"] for w in client.get(url).json()["words"]] == ["b", "c"]
    _patch(client, ds, {"start_s": 11, "end_s": 18})
    assert [w["text"] for w in client.get(url).json()["words"]] == ["b", "c"]
    store.add_video(ds, "vid2", "https://y/vid2")
    store.replace_clips(ds, "vid2", [{"id": "vid2_0000", "video_id": "vid2", "idx": 0, "start_s": 1.0, "end_s": 3.0,
                                      "status": "auto", "text_final": "ক", "text_source": "stt"}])
    assert client.get(f"/api/datasets/{ds}/clips/vid2_0000/words").json() == {"words": []}
    assert client.get(f"/api/datasets/{ds}/clips/nope/words").status_code == 404


def test_clip_audio_orig_span(env):
    import io
    client, store, _, _, settings = env
    ds = _trim_clip(store)
    vocals = vocals_path(settings.data_dir, ds, "vid1")
    vocals.parent.mkdir(parents=True)
    sf.write(vocals, np.zeros(30 * SR, dtype=np.float32), SR, subtype="PCM_16")
    _patch(client, ds, {"start_s": 11, "end_s": 18})
    url = f"/api/datasets/{ds}/clips/vid1_0000/audio"
    assert sf.info(io.BytesIO(client.get(url).content)).frames == 7 * SR
    assert sf.info(io.BytesIO(client.get(url + "?span=orig").content)).frames == 10 * SR


def test_clip_audio_cache_follows_a_moved_span(env):
    """A trim that keeps the length but moves the span must not serve the old cached slice."""
    import io
    client, store, _, _, settings = env
    ds = _trim_clip(store)
    vocals = vocals_path(settings.data_dir, ds, "vid1")
    vocals.parent.mkdir(parents=True)
    sf.write(vocals, (np.arange(30 * SR) / (30 * SR)).astype(np.float32), SR, subtype="PCM_16")
    url = f"/api/datasets/{ds}/clips/vid1_0000/audio"
    _patch(client, ds, {"start_s": 11, "end_s": 18})
    a, _ = sf.read(io.BytesIO(client.get(url).content))
    _patch(client, ds, {"start_s": 12, "end_s": 19})
    b, _ = sf.read(io.BytesIO(client.get(url).content))
    assert len(a) == len(b) and b[0] > a[0] + 0.02


def test_trim_reset_with_other_fields_is_422(env):
    client, store, *_ = env
    ds = _trim_clip(store)
    _patch(client, ds, {"start_s": 11, "end_s": 18})
    for body in ({"reset": True, "text_pick": "a"}, {"reset": True, "status": "approved"},
                 {"reset": True, "text_final": "x"}):
        assert _patch(client, ds, body).status_code == 422, body
    assert store.get_clip(ds, "vid1_0000")["start_s"] == 11


def test_trim_allows_a_millisecond_past_the_edges_and_clamps(env):
    """The card rounds handle times to 1 ms: an edge at 72.9899375 arrives as 72.99."""
    client, store, *_ = env
    ds = _dataset_with_clips(store, [{"start_s": 60.0000625, "end_s": 72.9899375, "text_final": "ক"}])
    assert _patch(client, ds, {"start_s": 60.0, "end_s": 72.99}).status_code == 200
    c = store.get_clip(ds, "vid1_0000")
    assert (c["start_s"], c["end_s"]) == (60.0000625, 72.9899375)
    assert _patch(client, ds, {"end_s": 72.992}).status_code == 422
