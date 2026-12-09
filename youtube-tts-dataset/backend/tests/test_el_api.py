import io

import httpx
import numpy as np
import openpyxl
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from test_api import FakeLlm, FakeRunner
from ytds.api import create_app
from ytds.config import Settings
from ytds.events import EventBus
from ytds.pipeline.eltts import TtsClient, TtsKeyRejected, TtsOutOfCredits
from ytds.runner import video_dir
from ytds.store import Store

CUST, SELL = "ক্রেতা", "বিক্রেতা"
KEY = "sk-very-secret-key"
SUB = {"character_limit": 10000, "character_count": 2000, "tier": "starter", "next_character_count_reset_unix": 1}
VOICES = {"voices": [{"voice_id": "v1", "name": "Farhan", "category": "cloned"},
                     {"voice_id": "v2", "name": "Stock", "category": "premade"}]}


def handler(request: httpx.Request) -> httpx.Response:
    if request.headers.get("xi-api-key") != KEY:
        return httpx.Response(401, json={"detail": {"status": "invalid_api_key", "message": "bad key"}})
    if request.url.path == "/v2/voices":
        return httpx.Response(200, json=VOICES)
    if request.url.path == "/v1/user/subscription":
        return httpx.Response(200, json=SUB)
    return httpx.Response(404)


class Factory:
    def __init__(self, key=KEY):
        self.key, self.clients = key, []

    def __call__(self):
        c = TtsClient(self.key, transport=httpx.MockTransport(handler), sleep=lambda s: None)
        self.clients.append(c)
        return c


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr("ytds.api.settings.OllamaClient", FakeLlm)
    settings = Settings(data_dir=tmp_path / "var", export_dir=tmp_path / "import", elevenlabs_tts_key=KEY)
    store, runner = Store(tmp_path / "ytds.db"), FakeRunner()
    app = create_app(settings, runner=runner, store=store, bus=EventBus(min_interval_s=0))
    app.state.tts_factory = Factory()
    with TestClient(app) as client:
        yield client, store, runner, settings


def _book(sheets) -> bytes:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for title, rows in sheets.items():
        ws = wb.create_sheet(title)
        ws.append([CUST, SELL])
        for r in rows:
            ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


BOOK = _book({"c1": [["a", "s1"], ["b", "s2"]], "c2": [["c", "t1"]]})


def _el_ds(store, name="lina"):
    return store.create_dataset(name, "", kind="elevenlabs", voice_id="v1", voice_name="Farhan", tts_model="eleven_v3")


def _batch(store, ds, vid="sheet_x", lines=None, status="awaiting_cut", **fields):
    """lines: [(conv, text, gen_state)] in order."""
    store.add_video(ds, vid, "sheet:x.xlsx", origin="elevenlabs", source="sheet", status=status)
    store.update_video(ds, vid, side="seller", **fields)
    store.mark_stage(ds, vid, "parse", True)
    lines = lines if lines is not None else [("c1", "এক।", "pending"), ("c1", "দুই।", "pending"),
                                             ("c1", "তিন।", "skipped_dup"), ("c2", "চার।", "pending"),
                                             ("c2", "পাঁচ?", "skipped_cut")]
    store.replace_clips(ds, vid, [
        {"id": f"{vid}_{i:04d}", "idx": i, "status": None, "start_s": 0.0, "end_s": 0.0, "text_src": t,
         "context_prev": "ctx", "conv": conv, "turn": i + 1, "gen_state": g}
        for i, (conv, t, g) in enumerate(lines)])
    return vid


def _video(store, ds, vid):
    return next(v for v in store.list_videos(ds) if v["id"] == vid)


# --- datasets
def test_create_elevenlabs_dataset_requires_voice_and_key(env, tmp_path):
    client, store, _, settings = env
    r = client.post("/api/datasets", json={"name": "a", "kind": "elevenlabs", "tts_model": "eleven_v3"})
    assert r.status_code == 422
    r = client.post("/api/datasets", json={"name": "a", "kind": "elevenlabs", "voice_id": "v1"})
    assert r.status_code == 422
    r = client.post("/api/datasets", json={"name": "a", "kind": "elevenlabs", "voice_id": "v1", "tts_model": "eleven_v9"})
    assert r.status_code == 422
    r = client.post("/api/datasets", json={"name": "a", "kind": "nope", "urls": ""})
    assert r.status_code == 422
    r = client.post("/api/datasets", json={"name": "lina", "kind": "elevenlabs", "voice_id": "v1",
                                           "voice_name": "Farhan", "tts_model": "eleven_v4"})
    assert r.status_code == 200
    ds = store.get_dataset(r.json()["dataset_id"])
    assert (ds["kind"], ds["voice_id"], ds["voice_name"], ds["tts_model"]) == ("elevenlabs", "v1", "Farhan", "eleven_v4")

    # no key (and no test factory): 400 tts_key_missing naming the variable
    app = create_app(Settings(data_dir=tmp_path / "v2"), runner=FakeRunner(), store=Store(tmp_path / "d2.db"))
    with TestClient(app) as c2:
        r = c2.post("/api/datasets", json={"name": "b", "kind": "elevenlabs", "voice_id": "v1", "tts_model": "eleven_v3"})
        assert r.status_code == 400
        assert r.json()["detail"]["error"] == "tts_key_missing"
        assert "ELEVENLABS_TTS_KEY" in r.json()["detail"]["message"]


def test_voices_and_subscription_routes(env, tmp_path):
    client, store, _, settings = env
    r = client.get("/api/elevenlabs/voices")
    assert r.status_code == 200 and [v["id"] for v in r.json()] == ["v1"]
    r = client.get("/api/elevenlabs/subscription")
    assert r.status_code == 200 and r.json()["remaining"] == 8000
    assert KEY not in client.get("/api/elevenlabs/voices").text
    assert all(c._http.is_closed for c in client.app.state.tts_factory.clients)

    client.app.state.tts_factory = Factory("wrong")
    for path in ("voices", "subscription"):
        r = client.get(f"/api/elevenlabs/{path}")
        assert r.status_code == 400 and r.json()["detail"]["error"] == "tts_key_rejected"
        assert "ELEVENLABS_TTS_KEY" in r.json()["detail"]["message"]

    app = create_app(Settings(data_dir=tmp_path / "v2"), runner=FakeRunner(), store=Store(tmp_path / "d2.db"))
    with TestClient(app) as c2:
        for path in ("voices", "subscription"):
            r = c2.get(f"/api/elevenlabs/{path}")
            assert r.status_code == 400 and r.json()["detail"]["error"] == "tts_key_missing"
            assert "ELEVENLABS_TTS_KEY" in r.json()["detail"]["message"]


# --- sheets
def _upload(client, ds, body=BOOK, filename="calls.xlsx", side="seller"):
    return client.post(f"/api/datasets/{ds}/studio/sheets", params={"filename": filename, "side": side}, content=body)


def test_sheet_upload_creates_batch_and_enqueues(env):
    client, store, runner, settings = env
    ds = _el_ds(store)
    r = _upload(client, ds)
    assert r.status_code == 200
    vid = r.json()["video_id"]
    assert vid.startswith("sheet_") and len(vid) == len("sheet_") + 11
    v = _video(store, ds, vid)
    assert (v["origin"], v["source"], v["status"], v["side"], v["title"]) == (
        "elevenlabs", "sheet", "queued", "seller", "calls.xlsx")
    assert (video_dir(settings.data_dir, ds, vid) / "sheet.xlsx").read_bytes() == BOOK
    assert ("enqueue", ds) in runner.calls
    assert not list((settings.data_dir / "videos" / ds).glob(".upload-*"))

    assert _upload(client, ds, filename="a.csv").status_code == 400
    assert _upload(client, ds, body=b"", filename="e.xlsx").status_code == 400
    assert _upload(client, ds, side="both").status_code == 422
    assert client.post(f"/api/datasets/{ds}/studio/sheets", params={"side": "seller"}, content=BOOK).status_code == 400


def test_sheet_upload_dedupes_same_file(env):
    client, store, runner, settings = env
    ds = _el_ds(store)
    first = _upload(client, ds).json()["video_id"]
    r = _upload(client, ds, filename="copy.xlsx")
    assert r.status_code == 409 and r.json()["detail"]["video_id"] == first
    assert len(store.list_videos(ds)) == 1
    assert not list((settings.data_dir / "videos" / ds).glob(".upload-*"))


def test_wrong_kind_refused_both_ways(env):
    client, store, _, _ = env
    el, yt = _el_ds(store), store.create_dataset("spk", "")
    for path, kw in ((f"/api/datasets/{el}/studio/videos", {"json": {"url": "https://y/vid1"}}),
                     (f"/api/datasets/{el}/studio/upload?filename=a.wav", {"content": b"abc"}),
                     (f"/api/datasets/{yt}/studio/sheets?filename=a.xlsx&side=seller", {"content": BOOK})):
        r = client.post(path, **kw)
        assert r.status_code == 400 and r.json()["detail"]["error"] == "wrong_dataset_kind", path
    assert store.list_videos(el) == [] and store.list_videos(yt) == []


# --- plan
def test_plan_counts_and_pilot(env):
    client, store, _, _ = env
    ds = _el_ds(store)
    vid = _batch(store, ds)
    r = client.get(f"/api/datasets/{ds}/videos/{vid}/plan")
    assert r.status_code == 200
    plan = r.json()
    c1, c2 = (len("এক।") + len("দুই।")), len("চার।")
    assert plan["conversations"] == [{"conv": "c1", "lines": 2, "chars": c1, "dup": 1, "cut": 0},
                                     {"conv": "c2", "lines": 1, "chars": c2, "dup": 0, "cut": 1}]
    assert (plan["lines"], plan["chars"]) == (3, c1 + c2)
    assert plan["pilot"] == {"conv": "c1", "lines": 2, "chars": c1}

    store.mark_stage(ds, vid, "parse", False)
    assert client.get(f"/api/datasets/{ds}/videos/{vid}/plan").status_code == 409
    assert client.get(f"/api/datasets/{ds}/videos/nope/plan").status_code == 404


# --- start
def _start(client, ds, vid, **body):
    return client.post(f"/api/datasets/{ds}/videos/{vid}/start", json={"credit_cap": 5000, "stability": 0.5, **body})


def test_start_clamps_cap_and_calls_runner(env):
    client, store, runner, _ = env
    ds = _el_ds(store)
    vid = _batch(store, ds)
    r = _start(client, ds, vid, credit_cap=50000, stability=1.0)
    assert r.status_code == 200 and r.json() == {"video_id": vid, "credit_cap": 8000}
    v = _video(store, ds, vid)
    assert (v["credit_cap"], v["stability"]) == (8000, 1.0)
    assert ("start_batch", ds, vid) in runner.calls
    assert all(c._http.is_closed for c in client.app.state.tts_factory.clients)

    # validation and state
    assert _start(client, ds, vid, stability=0.3).status_code == 422
    assert _start(client, ds, vid, credit_cap="many").status_code == 422
    store.update_video(ds, vid, status="running")
    assert _start(client, ds, vid).status_code == 409


def test_start_rejects_cap_below_first_line(env):
    client, store, runner, _ = env
    ds = _el_ds(store)
    vid = _batch(store, ds)
    r = _start(client, ds, vid, credit_cap=len("এক।") - 1)
    assert r.status_code == 400 and r.json()["detail"]["error"] == "cap_below_first_line"
    assert _video(store, ds, vid)["credit_cap"] is None and not any(c[0] == "start_batch" for c in runner.calls)
    assert _start(client, ds, vid, credit_cap=len("এক।")).status_code == 200


def test_start_pilot_splits_first_conversation(env):
    client, store, runner, _ = env
    ds = _el_ds(store)
    vid = _batch(store, ds, lines=[("c1", "এক।", "skipped_dup"), ("c1", "দুই।", "pending"), ("c1", "তিন।", "pending"),
                                   ("c2", "চার।", "pending")])
    r = _start(client, ds, vid, pilot=True, stability=0.0)
    assert r.status_code == 200 and r.json() == {"video_id": f"{vid}-pilot", "credit_cap": 5000}
    pilot = _video(store, ds, f"{vid}-pilot")
    assert (pilot["pilot"], pilot["parent"], pilot["title"] is not None, pilot["origin"]) == (1, vid, True, "elevenlabs")
    assert pilot["title"].endswith(" (pilot)") and pilot["side"] == "seller"
    assert (pilot["credit_cap"], pilot["stability"]) == (5000, 0.0)
    assert store.stage_done(ds, pilot["id"], "parse")
    rows = store.clips(ds, video_id=pilot["id"])
    assert [(c["id"], c["idx"], c["conv"], c["text_src"], c["gen_state"], c["context_prev"]) for c in rows] == [
        (f"{vid}-pilot_0000", 0, "c1", "এক।", "skipped_dup", "ctx"),
        (f"{vid}-pilot_0001", 1, "c1", "দুই।", "pending", "ctx"),
        (f"{vid}-pilot_0002", 2, "c1", "তিন।", "pending", "ctx")]
    assert ("start_batch", ds, f"{vid}-pilot") in runner.calls
    parent = _video(store, ds, vid)
    assert parent["status"] == "awaiting_cut" and parent["credit_cap"] is None
    assert len(store.clips(ds, video_id=vid)) == 4
    # a second pilot is refused
    assert _start(client, ds, vid, pilot=True).status_code == 409


# --- resume
def test_resume_requires_paused(env):
    client, store, runner, _ = env
    ds = _el_ds(store)
    vid = _batch(store, ds, status="running", credit_cap=100)
    url = f"/api/datasets/{ds}/videos/{vid}/resume"
    assert client.post(url, json={}).status_code == 409
    store.update_video(ds, vid, status="paused", pause_reason="cap")
    r = client.post(url, json={"credit_cap": 99999})
    assert r.status_code == 200 and r.json() == {"video_id": vid, "credit_cap": 8000}
    assert ("resume_batch", ds, vid, 8000) in runner.calls
    store.update_video(ds, vid, status="failed")
    assert client.post(url, json={}).status_code == 200
    assert ("resume_batch", ds, vid, None) in runner.calls
    yt = store.create_dataset("spk", "")
    store.add_video(yt, "v", "u", status="failed")
    assert client.post(f"/api/datasets/{yt}/videos/v/resume", json={}).status_code == 400


# --- settings, lists
def test_settings_reports_tts_key_set_without_key(env, tmp_path):
    client, *_ = env
    r = client.get("/api/settings")
    assert r.json()["tts"] == {"key_set": True, "model_choices": ["eleven_v3", "eleven_v4", "eleven_v4_turbo"]}
    assert KEY not in r.text
    app = create_app(Settings(data_dir=tmp_path / "v2"), runner=FakeRunner(), store=Store(tmp_path / "d2.db"))
    with TestClient(app) as c2:
        assert c2.get("/api/settings").json()["tts"]["key_set"] is False


def test_studio_list_includes_batches_with_tts_block(env):
    client, store, _, _ = env
    ds = _el_ds(store)
    vid = _batch(store, ds, credit_cap=900, chars_used=40, pause_reason="cap", status="paused")
    store.update_clip(ds, f"{vid}_0000", gen_state="done")
    store.update_clip(ds, f"{vid}_0001", gen_state="failed")
    rows = client.get(f"/api/datasets/{ds}/studio/videos").json()
    assert len(rows) == 1
    b = rows[0]
    assert (b["id"], b["source"], b["status"]) == (vid, "sheet", "paused")
    assert list(b["stages"]) == ["parse", "generate", "prepare", "check", "transliterate"]
    assert b["stages"]["parse"] is True
    assert b["tts"] == {"side": "seller", "credit_cap": 900, "chars_used": 40, "pause_reason": "cap", "pilot": False,
                        "parent": None, "stability": None, "lines": {"total": 3, "done": 1, "failed": 1, "skipped": 2}}
    yt = store.create_dataset("spk", "")
    store.add_video(yt, "vid1", "u", origin="studio", status="awaiting_cut")
    assert client.get(f"/api/datasets/{yt}/studio/videos").json()[0]["tts"] is None


def test_get_dataset_stages_use_batch_list(env):
    client, store, _, _ = env
    ds = _el_ds(store)
    vid = _batch(store, ds)
    body = client.get(f"/api/datasets/{ds}").json()
    assert body["kind"] == "elevenlabs"
    assert list(body["videos"][0]["stages"]) == ["parse", "generate", "prepare", "check", "transliterate"]
    assert body["videos"][0]["stages"]["parse"] is True


# --- generated clips: audio, takes, regenerate, choose take
def _wav(path, secs, tail=0.3, sr=24000):
    t = np.arange(int(secs * sr)) / sr
    y = np.concatenate([0.3 * np.sin(2 * np.pi * 220 * t), np.zeros(int(tail * sr))]).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, y, sr, subtype="PCM_16")
    return len(y) / sr


def _gen(env, status="done"):
    """A done batch with one generated clip and two prepared takes (take 2 chosen, 2.3 s; take 1 is 1.5 s)."""
    client, store, _, settings = env
    ds = _el_ds(store)
    vid = _batch(store, ds, status=status, lines=[("c1", "এক।", "done"), ("c1", "দুই।", "skipped_dup"),
                                                  ("c1", "তিন।", "failed")])
    vd = video_dir(settings.data_dir, ds, vid)
    secs = {}
    for n, (s, cer, heard) in enumerate([(1.2, 0.4, "ভুল"), (2.0, 0.0, "এক।")], 1):
        t = store.add_take(ds, f"{vid}_0000", seed=n, raw_file=f"tts/{n}.pcm", fmt="pcm_24000", chars=3)
        secs[n] = _wav(vd / f"clips/0000_c1_1_t{n}.wav", s)
        store.update_take(ds, f"{vid}_0000", t, wav_file=f"clips/0000_c1_1_t{n}.wav", scribe_text=heard, cer=cer)
    store.update_clip(ds, f"{vid}_0000", status="needs_review", end_s=secs[2], text_final="এক।", text_a="এক।",
                      cer=0.0, checked=1)
    return client, store, ds, vid, f"{vid}_0000", secs


def _url(ds, cid, tail):
    return f"/api/datasets/{ds}/clips/{cid}/{tail}"


def test_clip_audio_serves_chosen_take(env):
    client, store, ds, vid, cid, secs = _gen(env)
    r = client.get(_url(ds, cid, "audio"))
    assert r.status_code == 200
    y, sr = sf.read(io.BytesIO(r.content))
    assert sr == 24000 and len(y) / sr == pytest.approx(secs[2], abs=1e-3)
    # a trim cuts the same file; the original span stays reachable
    assert client.patch(f"/api/datasets/{ds}/clips/{cid}", json={"start_s": 0.5, "end_s": 1.8}).status_code == 200
    y, _ = sf.read(io.BytesIO(client.get(_url(ds, cid, "audio")).content))
    assert len(y) / 24000 == pytest.approx(1.3, abs=1e-3)
    y, _ = sf.read(io.BytesIO(client.get(_url(ds, cid, "audio") + "?span=orig").content))
    assert len(y) / 24000 == pytest.approx(secs[2], abs=1e-3)
    # no prepared wav
    store.update_take(ds, cid, 2, wav_file=None)
    r = client.get(_url(ds, cid, "audio"))
    assert r.status_code == 404 and r.json()["detail"] == "take not prepared yet"


def test_video_clips_lists_takes_and_hides_skipped(env):
    client, store, ds, vid, cid, secs = _gen(env)
    rows = client.get(f"/api/datasets/{ds}/videos/{vid}/clips").json()
    assert [c["id"] for c in rows] == [f"{vid}_0000", f"{vid}_0002"]  # skipped_dup is not reviewable, failed is
    assert rows[0]["takes"] == [{"take": 1, "seed": 1, "chosen": False, "cer": 0.4},
                                {"take": 2, "seed": 2, "chosen": True, "cer": 0.0}]
    assert rows[1]["gen_state"] == "failed" and rows[1]["takes"] == []


def test_choose_take_moves_clip_fields(env):
    client, store, ds, vid, cid, secs = _gen(env)
    store.update_clip(ds, cid, status="approved", start_s=0.2, end_s=1.0, cut_from_start_s=0.0,
                      cut_from_end_s=secs[2], cut_from_text="এক। পুরো")
    r = client.post(_url(ds, cid, "take"), json={"take": 1})
    assert r.status_code == 200
    c = r.json()
    assert (c["start_s"], c["end_s"]) == (0.0, pytest.approx(secs[1], abs=1e-3))
    assert (c["text_a"], c["cer"], c["flag"], c["status"]) == ("ভুল", 0.4, "mismatch", "flagged")
    assert c["cut_from_start_s"] is None and c["cut_from_text"] is None and c["text_final"] == "এক। পুরো"
    assert [t["chosen"] for t in c["takes"]] == [True, False]
    assert store.chosen_take(ds, cid)["take"] == 1
    # back to the clean take: no flag
    c = client.post(_url(ds, cid, "take"), json={"take": 2}).json()
    assert (c["cer"], c["flag"], c["status"]) == (0.0, None, "needs_review")
    assert client.post(_url(ds, cid, "take"), json={"take": 9}).status_code == 404
    assert client.post(_url(ds, f"{vid}_9999", "take"), json={"take": 1}).status_code == 404


def test_regenerate_route_maps_errors(env):
    client, store, ds, vid, cid, secs = _gen(env)
    runner = client.app.state.runner
    r = client.post(_url(ds, cid, "regenerate"), json={})
    assert r.status_code == 200 and ("regenerate_clip", ds, cid, False) in runner.calls
    assert r.json()["takes"][-1]["chosen"] is True  # the clip comes back with its takes
    client.post(_url(ds, cid, "regenerate"), json={"reset_text": True})
    assert ("regenerate_clip", ds, cid, True) in runner.calls

    def boom(exc):
        def f(*a):
            raise exc
        return f

    runner.regenerate_clip = boom(TtsOutOfCredits("out"))
    r = client.post(_url(ds, cid, "regenerate"), json={})
    assert r.status_code == 402 and r.json()["detail"]["error"] == "out_of_credits"
    runner.regenerate_clip = boom(TtsKeyRejected("bad"))
    r = client.post(_url(ds, cid, "regenerate"), json={})
    assert r.status_code == 400 and r.json()["detail"]["error"] == "tts_key_rejected"
    assert KEY not in r.text
    # a YouTube-style clip is not generated
    yt = store.create_dataset("yt", "S")
    store.add_video(yt, "v1", "http://x")
    store.replace_clips(yt, "v1", [{"id": "v1_0000", "video_id": "v1", "idx": 0, "start_s": 0.0, "end_s": 3.0,
                                    "status": "approved"}])
    assert client.post(_url(yt, "v1_0000", "regenerate"), json={}).status_code == 400


def test_regenerate_and_take_refused_while_batch_runs(env):
    client, store, ds, vid, cid, secs = _gen(env)
    runner = client.app.state.runner
    for status in ("queued", "running"):
        store.update_video(ds, vid, status=status)
        for tail, body in (("regenerate", {}), ("take", {"take": 1})):
            r = client.post(_url(ds, cid, tail), json=body)
            assert r.status_code == 409 and r.json()["detail"]["error"] == "batch_busy"
    assert not any(c[0] == "regenerate_clip" for c in runner.calls) and store.chosen_take(ds, cid)["take"] == 2


# --- final-review fixes
@pytest.mark.parametrize("status", ["queued", "running", "paused"])
def test_start_refused_while_pilot_runs(env, status):
    client, store, runner, _ = env
    ds = _el_ds(store)
    vid = _batch(store, ds)
    assert _start(client, ds, vid, pilot=True).status_code == 200
    store.update_video(ds, f"{vid}-pilot", status=status)
    r = _start(client, ds, vid)
    assert r.status_code == 409
    assert r.json()["detail"]["error"] == "pilot_running" and r.json()["detail"]["video_id"] == f"{vid}-pilot"
    assert ("start_batch", ds, vid) not in runner.calls
    store.update_video(ds, f"{vid}-pilot", status="done")
    assert _start(client, ds, vid).status_code == 200


def test_resume_clamp_keeps_what_the_batch_spent(env):
    client, store, runner, _ = env
    ds = _el_ds(store)
    vid = _batch(store, ds, status="paused", credit_cap=3000, chars_used=3000, pause_reason="cap")
    r = client.post(f"/api/datasets/{ds}/videos/{vid}/resume", json={"credit_cap": 99999})
    assert r.status_code == 200 and r.json()["credit_cap"] == 3000 + 8000  # spent + remaining on the key
    assert ("resume_batch", ds, vid, 11000) in runner.calls
    r = client.post(f"/api/datasets/{ds}/videos/{vid}/resume", json={"credit_cap": 5000})
    assert r.json()["credit_cap"] == 5000


def test_finish_requires_paused(env):
    client, store, runner, _ = env
    ds = _el_ds(store)
    vid = _batch(store, ds, status="running", credit_cap=100)
    url = f"/api/datasets/{ds}/videos/{vid}/finish"
    r = client.post(url)
    assert r.status_code == 409
    assert not any(c[0] == "finish_batch" for c in runner.calls)
    store.update_video(ds, vid, status="paused", pause_reason="cap")
    r = client.post(url)
    assert r.status_code == 200 and r.json()["video_id"] == vid
    assert ("finish_batch", ds, vid) in runner.calls


def test_clip_audio_plays_any_prepared_take(env):
    client, store, ds, vid, cid, secs = _gen(env)
    assert client.patch(f"/api/datasets/{ds}/clips/{cid}", json={"start_s": 0.5, "end_s": 1.8}).status_code == 200
    y, sr = sf.read(io.BytesIO(client.get(_url(ds, cid, "audio") + "?take=1").content))
    assert len(y) / sr == pytest.approx(secs[1], abs=1e-3)  # the trim belongs to the chosen take only
    y, sr = sf.read(io.BytesIO(client.get(_url(ds, cid, "audio") + "?take=2").content))
    assert len(y) / sr == pytest.approx(1.3, abs=1e-3)
    assert client.get(_url(ds, cid, "audio") + "?take=9").status_code == 404
    store.update_take(ds, cid, 1, wav_file=None)
    assert client.get(_url(ds, cid, "audio") + "?take=1").status_code == 404


def test_choose_take_checks_against_bangla_script_text(env):
    client, store, ds, vid, cid, secs = _gen(env)
    store.update_clip(ds, cid, text_src="OK।", text_auto="ওকে।")
    store.update_take(ds, cid, 1, scribe_text="ওকে", cer=1.0)
    c = client.post(_url(ds, cid, "take"), json={"take": 1}).json()
    assert (c["cer"], c["flag"], c["status"]) == (0.0, None, "needs_review")


# --- transcripts (.txt)
TXT = "এক।\nদুই।\n".encode()


def _text_batch(store, ds, vid="text_x", n=12, extra=()):
    store.add_video(ds, vid, "transcript:s.txt", origin="elevenlabs", source="transcript", status="awaiting_cut")
    store.update_video(ds, vid, title="s.txt")
    store.mark_stage(ds, vid, "parse", True)
    lines = [(f"লাইন {i}।", "pending") for i in range(1, n + 1)] + list(extra)
    store.replace_clips(ds, vid, [
        {"id": f"{vid}_{i:04d}", "idx": i, "status": None, "start_s": 0.0, "end_s": 0.0, "text_src": t,
         "context_prev": None, "conv": "s.txt", "turn": i + 1, "gen_state": g}
        for i, (t, g) in enumerate(lines)])
    return vid, [t for t, _ in lines]


def test_transcript_upload_creates_text_batch(env):
    client, store, runner, settings = env
    ds = _el_ds(store)
    r = _upload(client, ds, body=TXT, filename="Sonya.TXT", side="both")  # side ignored for text
    assert r.status_code == 200
    vid = r.json()["video_id"]
    assert vid.startswith("text_") and len(vid) == len("text_") + 11
    v = _video(store, ds, vid)
    assert (v["origin"], v["source"], v["side"], v["title"], v["status"]) == (
        "elevenlabs", "transcript", None, "Sonya.TXT", "queued")
    assert (video_dir(settings.data_dir, ds, vid) / "transcript.txt").read_bytes() == TXT
    assert ("enqueue", ds) in runner.calls
    r = _upload(client, ds, body=TXT, filename="again.txt")
    assert r.status_code == 409 and "this transcript is already in the dataset" in str(r.json()["detail"])
    r = _upload(client, ds, filename="a.csv")
    assert r.status_code == 400 and "the file must be an .xlsx sheet or a .txt transcript" in str(r.json()["detail"])


def test_transcript_plan_pilot_is_first_ten_lines(env):
    client, store, _, _ = env
    ds = _el_ds(store)
    vid, texts = _text_batch(store, ds, extra=[("পুরনো।", "skipped_dup")])
    plan = client.get(f"/api/datasets/{ds}/videos/{vid}/plan").json()
    assert plan["conversations"] == [{"conv": "s.txt", "lines": 12, "chars": sum(map(len, texts[:12])),
                                      "dup": 1, "cut": 0}]
    assert plan["pilot"] == {"conv": "s.txt", "lines": 10, "chars": sum(map(len, texts[:10]))}


def test_transcript_pilot_keeps_source(env):
    client, store, runner, _ = env
    ds = _el_ds(store)
    vid, texts = _text_batch(store, ds)
    r = _start(client, ds, vid, pilot=True)
    assert r.status_code == 200 and r.json()["video_id"] == f"{vid}-pilot"
    pilot = _video(store, ds, f"{vid}-pilot")
    assert (pilot["source"], pilot["pilot"], pilot["parent"], pilot["side"]) == ("transcript", 1, vid, None)
    rows = store.clips(ds, video_id=pilot["id"])
    assert [c["text_src"] for c in rows] == texts[:10] and [c["turn"] for c in rows] == list(range(1, 11))
    assert all(c["context_prev"] is None for c in rows)


def test_create_elevenlabs_dataset_accepts_v4_turbo(env):
    client, store, _, _ = env
    r = client.post("/api/datasets", json={"name": "turbo", "kind": "elevenlabs", "voice_id": "v1",
                                           "voice_name": "Lina", "tts_model": "eleven_v4_turbo"})
    assert r.status_code == 200
    assert store.get_dataset(r.json()["dataset_id"])["tts_model"] == "eleven_v4_turbo"
    r = client.post("/api/datasets", json={"name": "v5", "kind": "elevenlabs", "voice_id": "v1", "tts_model": "eleven_v5"})
    assert r.status_code == 422
