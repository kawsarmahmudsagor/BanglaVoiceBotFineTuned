import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ytds.config import Settings
from ytds.pipeline import STAGES
from ytds.runner import GPU_STAGES, JobRunner, StageFns, cut_dir, vocals_path
from ytds.store import Store

IDLE_S = 10
BN = "আমি বাংলায় কথা বলছি এখানে"
CMAP = [{"range_idx": 0, "cut_start_s": 0.0, "cut_end_s": 60.0, "orig_start_s": 0.0}]


class FakeBus:
    def __init__(self):
        self.events, self._lock = [], threading.Lock()

    def publish(self, event):
        with self._lock:
            self.events.append(dict(event))

    def of(self, type_):
        with self._lock:
            return [e for e in self.events if e["type"] == type_]


def stages_for(bus, vid):
    """Stages that ran for `vid`, in order (done, failed or cancelled)."""
    with bus._lock:
        return [e["stage"] for e in bus.events
                if e["type"] in ("stage_done", "stage_failed", "stage_cancelled") and e.get("video_id") == vid]


class FakeModel:
    def __init__(self, option_id):
        self.option_id = option_id


class FakeGpu:
    """Caches one model like GpuWorker; model_a/model_b carry `.option_id` read when they load."""

    def __init__(self, order, options=None):
        self.used, self.order = [], order
        self.options = options or {}
        self.loaded, self._model = None, None

    def use(self, name):
        self.used.append(name)
        self.order.append(("use", name))
        if self.loaded != name:
            if name in ("model_a", "model_b"):
                self._model = FakeModel(self.options.get(name, lambda: f"fake-{name[-1]}")())
            else:
                self._model = name
            self.loaded = name
        return self._model

    def release(self):
        self.order.append(("release",))
        self.loaded = self._model = None

    def unload(self, name):
        if self.loaded == name:
            self.loaded = self._model = None


def _vid(path) -> str:
    return Path(path).parent.parent.name  # <dataset>/<video>/<stage>/<file>


def _fake_punct(text):
    """A full stop after every word "end": a sentence end the LLM can see, wherever it is in its input."""
    return " ".join(w + "।" if w == "end" else w for w in text.split())


def default_texts(vid, i):
    t = f"{vid} {BN}" + (" end" if i % 3 == 2 else "")
    return t, t


class Fakes:
    """Stage fakes with the real stage signatures; `log` records (stage, video_id) in call order."""

    def __init__(self, n_pieces=12, piece_s=4.0, gap_s=0.5, fail=None, texts=None):
        self.log, self._lock = [], threading.Lock()
        self.n_pieces, self.piece_s, self.gap_s = n_pieces, piece_s, gap_s
        self.fail = fail or {}  # (stage, video_id) -> exception
        self.texts = texts or default_texts  # (vid, piece idx) -> (text_a, text_b)
        self.llm_up = True
        self.llm_down_if = None  # text -> bool: the LLM fails for these texts
        self.cuts_seen = {}
        self.download_kw, self.ingested = {}, {}
        self.order = []  # shared with the FakeGpu: use / release / llm / llm_unload in call order
        self.el = None  # (vid, piece idx) -> Scribe text or None; set with an ElevenLabs stub on the runner
        self.el_words = None  # (vid, piece, text) -> Scribe word list (default: none)
        self.seen = {}  # stage -> piece idxs it was given (transcribe_a/b)
        self.llm_texts = []  # every LLM input, in order

    def _rec(self, stage, vid):
        with self._lock:
            self.log.append((stage, vid))
        exc = self.fail.get((stage, vid))
        if exc:
            raise exc

    def calls_for(self, vid):
        with self._lock:
            return [s for s, v in self.log if v == vid]

    def download(self, video_id, url, out_dir, on_progress, **kw):
        self._rec("download", video_id)
        self.download_kw[video_id] = kw
        on_progress(50, 100)
        on_progress(100, 100)
        meta = {"title": f"title {video_id}", "duration_s": 60.0}
        if kw.get("keep_video"):
            meta["media"] = "download/video.mp4"
        return meta

    def ingest(self, src, out_dir, on_progress):
        vid = Path(out_dir).parent.name
        self._rec("ingest", vid)
        self.ingested[vid] = (Path(src), Path(out_dir))
        on_progress(100, 100)
        return {"title": "upload", "duration_s": 42.0, "media": f"download/{Path(src).name}"}

    def cut(self, audio_wav, out_dir, cuts):
        vid = Path(out_dir).parent.name
        self._rec("cut", vid)
        self.cuts_seen[vid] = cuts
        assert Path(audio_wav).parent.name == "download"
        return [dict(m) for m in CMAP]

    def separate(self, audio_wav, out_wav, model, segment_s, on_progress):
        assert model == "demucs"
        assert Path(audio_wav).parent.name == "cut"
        self._rec("separate", _vid(out_wav))
        on_progress(1, 1)

    def pieces(self, vocals_wav, cmap, th):
        assert cmap == CMAP
        self._rec("pieces", _vid(vocals_wav))
        step = self.piece_s + self.gap_s
        return [{"idx": i, "range_idx": 0, "start_s": i * step, "end_s": i * step + self.piece_s}
                for i in range(self.n_pieces)]

    def transcribe_a(self, pieces, vocals_wav, model, on_progress):  # Whisper: text + stats
        vid = _vid(vocals_wav)
        self._rec("transcribe_a", vid)
        self.seen.setdefault("transcribe_a", []).extend(p["idx"] for p in pieces)
        on_progress(len(pieces), len(pieces))
        return [{"text": self.texts(vid, p["idx"])[0], "tokens": 10, "compression": 1.2, "retry_failed": False}
                for p in pieces]

    def transcribe_b(self, pieces, vocals_wav, model, on_progress):  # Qwen: text
        vid = _vid(vocals_wav)
        self._rec("transcribe_b", vid)
        self.seen.setdefault("transcribe_b", []).extend(p["idx"] for p in pieces)
        on_progress(len(pieces), len(pieces))
        return [self.texts(vid, p["idx"])[1] for p in pieces]

    def quality(self, vocals_wav, clips, th, scorer=None, embedder=None):
        assert embedder == "ecapa"
        self._rec("quality", _vid(vocals_wav))
        for c in clips:
            c.update(dnsmos=3.5, speaker_sim=0.9, drop_reason=None)
        return clips

    def punctuate(self, text, llm):
        self._rec("punctuate", text.split()[0] if text.split() else "")
        self.llm_texts.append(text)
        self.order.append(("llm",))
        if not self.llm_up or (self.llm_down_if and self.llm_down_if(text)):
            return text, True
        return _fake_punct(text), False

    def transcribe_el(self, pieces, vocals_wav, client, on_progress):
        vid = _vid(vocals_wav)
        self._rec("transcribe_el", vid)
        on_progress(len(pieces), len(pieces))
        out = [self.el(vid, p["idx"]) for p in pieces]
        if any(t is None for t in out):
            client.available = False  # the fake ran out of credits
        words = self.el_words or (lambda vid, p, t: [])
        return [None if t is None else {"text": t, "words": words(vid, p, t)} for p, t in zip(pieces, out)]

    def transliterate(self, texts, llm, on_progress=None):  # Latin English -> Bangla script
        self.translit_seen = getattr(self, "translit_seen", []) + [t for t in texts if "Facebook" in t]
        return [(t.replace("Facebook", "ফেসবুক"), False) for t in texts]

    def llm_unload(self, llm):
        self.order.append(("llm_unload",))

    def stage_fns(self):
        return StageFns(download=self.download, cut=self.cut, separate=self.separate, pieces=self.pieces,
                        transcribe_a=self.transcribe_a, transcribe_b=self.transcribe_b, quality=self.quality,
                        punctuate=self.punctuate, llm_unload=self.llm_unload, ingest=self.ingest,
                        transcribe_el=self.transcribe_el, transliterate=self.transliterate)


@pytest.fixture
def env(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    bus = FakeBus()
    settings = Settings(data_dir=tmp_path / "var")
    runners = []

    def make(fakes, gpu=None):
        r = JobRunner(store, bus, gpu or FakeGpu(fakes.order), llm=object(), settings=settings,
                      stages=fakes.stage_fns())
        runners.append(r)
        return r

    yield store, bus, settings, make
    for r in runners:
        r.stop()


def _dataset(store, *vids, **kw):
    ds = store.create_dataset("d", "spk")
    for v in vids:
        store.add_video(ds, v, f"https://youtu.be/{v}", **kw)
    return ds


def _video(store, ds, vid):
    return next(v for v in store.list_videos(ds) if v["id"] == vid)


def _run(runner, ds):
    runner.start()
    runner.enqueue(ds)
    assert runner.wait_idle(IDLE_S)


def _kept(c):
    return c["text_b"] if c["text_pick"] == "b" else c["text_a"]


def test_stage_constants():
    assert STAGES == ("download", "cut", "separate", "pieces", "transcribe_a", "transcribe_b",
                      "punctuate_pieces", "group", "quality", "select", "punctuate")
    assert GPU_STAGES == ("separate", "transcribe_a", "transcribe_b", "punctuate_pieces", "quality", "punctuate",
                          "transliterate")  # transliterate: ElevenLabs TTS batches only


def test_runs_all_stages_in_order(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    _run(make(fakes), ds)

    assert stages_for(bus, "v1") == list(STAGES)
    v = _video(store, ds, "v1")
    assert v["status"] == "done" and v["warning"] is None and v["error"] is None
    assert v["title"] == "title v1"
    assert (v["model_a"], v["model_b"]) == ("fake-a", "fake-b")
    assert all(store.stage_done(ds, "v1", s) for s in STAGES)
    assert "transcribe_el" not in fakes.calls_for("v1")  # provider local: ElevenLabs is never called
    assert json.loads((cut_dir(settings.data_dir, ds, "v1") / "map.json").read_text(encoding="utf-8")) == CMAP

    pieces = store.pieces(ds, "v1")
    assert len(pieces) == 12
    assert all(p["text_a"] == p["text_b"] and p["a_tokens"] == 10 and p["a_compression"] == 1.2 for p in pieces)
    assert all(p["broken"] == 0 and p["no_punct"] == 0 for p in pieces)
    assert [p["text"].endswith("।") for p in pieces] == [i % 3 == 2 for i in range(12)]

    th = store.get_thresholds()
    clips = store.clips(ds, video_id="v1")
    assert [c["id"] for c in clips] == [f"v1_{i:04d}" for i in range(len(clips))]
    live = [c for c in clips if c["status"] != "dropped"]
    assert len(live) == 4
    for c in live:
        dur = c["end_s"] - c["start_s"]
        assert dur <= th.clip_max_s + 0.2
        assert dur >= th.clip_min_s or (dur >= th.tail_min_s and c["text_final"].endswith("।"))
        assert c["range_idx"] == 0 and c["flag"] is None and c["status"] == "needs_review"
        assert c["text_pick"] == "a" and c["cer"] == 0.0 and c["text_source"] == "stt"
        assert c["text_final"] == _fake_punct(_kept(c)) and c["no_punct"] == 0
        assert c["dnsmos"] == 3.5
    assert [e["stage"] for e in bus.of("stage_done")] == list(STAGES)
    assert len(bus.of("video_done")) == 1
    progress = bus.of("progress")
    assert {"dataset_id": ds, "video_id": "v1", "stage": "download", "done": 50, "total": 100}.items() \
        <= progress[0].items()
    assert "eta_s" in progress[0]


def test_dashboard_video_runs_straight_through(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    _run(make(fakes), ds)
    assert fakes.cuts_seen == {"v1": None}
    assert _video(store, ds, "v1")["status"] == "done"


def test_studio_video_stops_at_awaiting_cut(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1", origin="studio", status="fetching")
    seen = []
    orig = fakes.download

    def download(video_id, url, out_dir, on_progress, **kw):
        seen.append(_video(store, ds, video_id)["status"])
        return orig(video_id, url, out_dir, on_progress, **kw)

    fakes.download = download
    runner = make(fakes)
    runner.stages.download = download
    _run(runner, ds)
    assert seen == ["fetching"]  # the status stays fetching while it downloads
    assert _video(store, ds, "v1")["status"] == "awaiting_cut"
    assert fakes.calls_for("v1") == ["download"]

    runner.start_video(ds, "v1", [[0, 30]])
    assert runner.wait_idle(IDLE_S)
    v = _video(store, ds, "v1")
    assert v["status"] == "done" and json.loads(v["cuts"]) == [[0, 30]]
    assert fakes.cuts_seen == {"v1": [[0, 30]]}
    assert stages_for(bus, "v1") == list(STAGES)


def test_restart_keeps_awaiting_cut_and_resumes_fetching(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store)
    store.add_video(ds, "v1", "u1", origin="studio", status="awaiting_cut")
    store.mark_stage(ds, "v1", "download", True)
    store.add_video(ds, "v2", "u2", origin="studio", status="fetching")  # download never finished
    store.add_video(ds, "v3", "u3", origin="studio", status="fetching")  # died after marking download done
    store.mark_stage(ds, "v3", "download", True)

    runner = make(fakes)
    runner.start()  # no enqueue: start alone resumes
    assert runner.wait_idle(IDLE_S)
    assert _video(store, ds, "v1")["status"] == "awaiting_cut"
    assert _video(store, ds, "v2")["status"] == "awaiting_cut"
    assert _video(store, ds, "v3")["status"] == "awaiting_cut"
    assert fakes.log == [("download", "v2")]


def test_retry_studio_download_returns_to_fetching(env):
    store, bus, settings, make = env
    fakes = Fakes(fail={("download", "v1"): RuntimeError("yt-dlp: 403")})
    ds = _dataset(store, "v1", origin="studio", status="fetching")
    runner = make(fakes)
    _run(runner, ds)
    assert _video(store, ds, "v1")["status"] == "failed"

    fakes.fail = {}
    seen = []
    orig = fakes.download

    def download(video_id, url, out_dir, on_progress, **kw):
        seen.append(_video(store, ds, video_id)["status"])
        return orig(video_id, url, out_dir, on_progress, **kw)

    runner.stages.download = download
    runner.retry(ds, "v1")
    assert runner.wait_idle(IDLE_S)
    assert seen == ["fetching"]
    assert _video(store, ds, "v1")["status"] == "awaiting_cut"


def test_resume_skips_done_stages(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    store.mark_stage(ds, "v1", "download", True)
    _run(make(fakes), ds)

    assert stages_for(bus, "v1") == list(STAGES[1:])
    assert "download" not in fakes.calls_for("v1")
    assert _video(store, ds, "v1")["status"] == "done"


def test_failure_isolated_to_video(env):
    store, bus, settings, make = env
    fakes = Fakes(fail={("pieces", "v1"): RuntimeError("vad exploded")})
    ds = _dataset(store, "v1", "v2")
    _run(make(fakes), ds)

    v1, v2 = _video(store, ds, "v1"), _video(store, ds, "v2")
    assert v1["status"] == "failed" and v1["error"] == "vad exploded"
    assert v2["status"] == "done"
    assert stages_for(bus, "v1") == ["download", "cut", "separate", "pieces"]
    assert not store.stage_done(ds, "v1", "pieces")
    failed = bus.of("stage_failed")
    assert len(failed) == 1
    assert failed[0]["video_id"] == "v1" and failed[0]["stage"] == "pieces"
    assert failed[0]["error"] == "vad exploded"


def test_gpu_stage_major_across_videos(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1", "v2")
    for v in ("v1", "v2"):  # both ready for separate at once
        store.mark_stage(ds, v, "download", True)
        store.mark_stage(ds, v, "cut", True)
        d = cut_dir(settings.data_dir, ds, v)
        d.mkdir(parents=True)
        (d / "map.json").write_text(json.dumps(CMAP), encoding="utf-8")
    _run(make(fakes), ds)

    seq = [s for s, _ in fakes.log]
    assert seq.count("separate") == 2 and seq.count("transcribe_a") == 2
    assert max(i for i, s in enumerate(seq) if s == "separate") < min(i for i, s in enumerate(seq) if s == "transcribe_a")
    assert all(_video(store, ds, v)["status"] == "done" for v in ("v1", "v2"))


def test_llm_is_a_gpu_tenant(env):
    """release -> LLM work -> llm_unload -> next model load, for every LLM stage."""
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1", "v2")
    _run(make(fakes), ds)

    order = fakes.order
    assert ("llm",) in order and ("llm_unload",) in order
    state = "free"
    for ev in order:
        if ev[0] == "release":
            state = "free"
        elif ev[0] == "llm":
            assert state in ("free", "llm"), f"LLM ran while a model was loaded: {order}"
            state = "llm"
        elif ev[0] == "llm_unload":
            state = "free"
        elif ev[0] == "use":
            assert state != "llm", f"model loaded before the LLM was unloaded: {order}"
            state = "model"
    assert state != "llm"


def test_no_speech_video_done_with_warning(env):
    store, bus, settings, make = env
    fakes = Fakes(n_pieces=0)
    ds = _dataset(store, "v1")
    runner = make(fakes)
    _run(runner, ds)

    v = _video(store, ds, "v1")
    assert v["status"] == "done"
    assert v["warning"] == "<30 s clean audio"
    assert store.clips(ds, video_id="v1") == []
    assert "model_a" not in runner.gpu.used and "ecapa" not in runner.gpu.used  # nothing to load models for
    assert len(bus.of("video_done")) == 1


def test_short_kept_audio_warns(env):
    store, bus, settings, make = env
    fakes = Fakes(n_pieces=6)  # two 13 s clips
    ds = _dataset(store, "v1")
    _run(make(fakes), ds)
    assert _video(store, ds, "v1")["warning"] == "<30 s clean audio"


def test_running_reset_on_start(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    for s in STAGES[:7]:  # through punctuate_pieces
        store.mark_stage(ds, "v1", s, True)
    store.replace_pieces(ds, "v1", [
        {"idx": i, "range_idx": 0, "start_s": i * 4.5, "end_s": i * 4.5 + 4, "text_a": default_texts("v1", i)[0],
         "text_b": default_texts("v1", i)[1], "a_compression": 1.0,
         "text": default_texts("v1", i)[0] + ("।" if i % 3 == 2 else "")} for i in range(12)
    ])
    store.update_video(ds, "v1", status="running")  # backend died mid-job

    runner = make(fakes)
    runner.start()
    assert runner.wait_idle(IDLE_S)

    assert stages_for(bus, "v1") == ["group", "quality", "select", "punctuate"]
    assert _video(store, ds, "v1")["status"] == "done"
    assert len([c for c in store.clips(ds, video_id="v1") if c["status"] == "needs_review"]) == 4


def _english_a_repeat_b(vid, i):
    """Pieces 0-1: both models empty (broken pieces). Then model A English and model B a loop of one word:
    each piece passes on its own (B is fine), but every clip of them has both texts broken."""
    if i < 2:
        return "", ""
    return "hello this is english speech", "আচ্ছা আচ্ছা আচ্ছা" + (" end" if i == 11 else "")


def test_broken_pieces_and_bad_stt(env):
    store, bus, settings, make = env
    fakes = Fakes(texts=_english_a_repeat_b)
    ds = _dataset(store, "v1")
    _run(make(fakes), ds)

    pieces = store.pieces(ds, "v1")
    assert [p["broken"] for p in pieces] == [1, 1] + [0] * 10
    clips = store.clips(ds, video_id="v1")
    assert clips and all(c["start_s"] >= pieces[1]["end_s"] for c in clips)  # broken audio is in no clip
    assert all(c["status"] == "dropped" and c["drop_reason"] == "bad_stt" for c in clips)
    v = _video(store, ds, "v1")
    assert v["status"] == "done" and v["warning"] == "<30 s clean audio; poor STT"


def test_llm_down_flags_unsplit_and_retry_regroups(env):
    store, bus, settings, make = env
    fakes = Fakes()
    fakes.llm_up = False
    ds = _dataset(store, "v1")
    runner = make(fakes)
    _run(runner, ds)
    clips = store.clips(ds, video_id="v1")
    live = [c for c in clips if c["status"] != "dropped"]
    assert live and all(c["flag"] == "unsplit" and c["status"] == "needs_review" for c in live)
    assert all(c["no_punct"] == 1 and c["text_final"] == _kept(c) for c in live)

    fakes.llm_up = True
    fakes.order.clear()
    runner.retry_llm(ds)
    assert runner.wait_idle(IDLE_S)
    clips = store.clips(ds, video_id="v1")
    live = [c for c in clips if c["status"] != "dropped"]
    assert len(live) == 4
    assert all(c["flag"] is None and c["status"] == "needs_review" for c in live)
    assert all(c["no_punct"] == 0 and c["text_final"] == _fake_punct(_kept(c)) for c in live)
    assert all(c["text_final"].endswith("end।") for c in live)
    assert all(p["no_punct"] == 0 for p in store.pieces(ds, "v1"))
    assert _video(store, ds, "v1")["status"] == "done"
    # the retry obeys the GPU tenancy too
    assert fakes.order[0] == ("release",) and fakes.order[-1] == ("llm_unload",)


def test_one_rejected_piece_keeps_sentence_grouping(env):
    """A piece whose punctuation alone was rejected (no_punct) just does not end a sentence; the range is still
    grouped at sentence ends. Only a range where every piece is no_punct (LLM down) is grouped unsplit."""
    store, bus, settings, make = env
    fakes = Fakes(texts=lambda vid, i: (lambda t: (t, t))(default_texts(vid, i)[0] + (" ফেল" if i == 4 else "")))
    fakes.llm_down_if = lambda text: "ফেল" in text.split()
    ds = _dataset(store, "v1")
    _run(make(fakes), ds)
    pieces = store.pieces(ds, "v1")
    # piece 3 is only ever sent along with piece 4, its next piece, so it is left unpunctuated too
    assert [p["no_punct"] for p in pieces] == [int(i in (3, 4)) for i in range(12)]
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert len(live) == 4
    assert all(c["flag"] is None and c["status"] == "needs_review" for c in live)
    th = store.get_thresholds()
    assert all(c["end_s"] - c["start_s"] >= th.tail_min_s for c in live)


def test_llm_retry_skips_regroup_when_a_clip_was_reviewed(env):
    store, bus, settings, make = env
    fakes = Fakes()
    fakes.llm_up = False
    ds = _dataset(store, "v1")
    runner = make(fakes)
    _run(runner, ds)
    first = store.clips(ds, video_id="v1")[0]
    store.update_clip(ds, first["id"], status="approved")
    before = store.clips(ds, video_id="v1")

    fakes.llm_up = True
    runner.retry_llm(ds)
    assert runner.wait_idle(IDLE_S)
    after = store.clips(ds, video_id="v1")
    assert [(c["id"], c["start_s"], c["end_s"], c["flag"]) for c in after] == \
        [(c["id"], c["start_s"], c["end_s"], c["flag"]) for c in before]
    assert after[0]["status"] == "approved"


def test_model_change_mid_stage_keeps_started_model(env):
    store, bus, settings, make = env
    fakes = Fakes()
    gpu = FakeGpu(fakes.order, options={"model_a": lambda: store.get_setting("model_a") or "fake-a"})
    ds = _dataset(store, "v1")
    orig = fakes.transcribe_a

    def transcribe_a(pieces, vocals_wav, model, on_progress):
        if _vid(vocals_wav) == "v1":  # Settings change while the stage runs
            store.set_setting("model_a", "new-a")
            gpu.unload("model_a")
        return orig(pieces, vocals_wav, model, on_progress)

    fakes.transcribe_a = transcribe_a
    runner = JobRunner(store, bus, gpu, llm=object(), settings=settings, stages=fakes.stage_fns())
    try:
        _run(runner, ds)
        assert _video(store, ds, "v1")["model_a"] == "fake-a"
        store.add_video(ds, "v2", "u2")
        runner.enqueue(ds)
        assert runner.wait_idle(IDLE_S)
        assert _video(store, ds, "v2")["model_a"] == "new-a"  # the next run uses the new model
    finally:
        runner.stop()


def test_retry_reruns_failed_stage(env):
    store, bus, settings, make = env
    fakes = Fakes(fail={("pieces", "v1"): RuntimeError("boom")})
    ds = _dataset(store, "v1")
    runner = make(fakes)
    _run(runner, ds)
    assert _video(store, ds, "v1")["status"] == "failed"

    fakes.fail = {}
    runner.retry(ds, "v1")
    assert runner.wait_idle(IDLE_S)
    v = _video(store, ds, "v1")
    assert v["status"] == "done" and v["error"] is None
    assert fakes.calls_for("v1").count("download") == 1  # download/cut/separate not rerun
    assert fakes.calls_for("v1").count("separate") == 1


def test_skip_video(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1", "v2")
    runner = make(fakes)
    runner.skip(ds, "v1")
    _run(runner, ds)
    assert _video(store, ds, "v1")["status"] == "skipped"
    assert fakes.calls_for("v1") == []
    assert _video(store, ds, "v2")["status"] == "done"


def test_retry_llm_punctuates_no_punct_clips(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    # clip-level punctuation fails, piece-level works
    fakes.llm_down_if = lambda text: store.stage_done(ds, "v1", "punctuate_pieces")
    runner = make(fakes)
    _run(runner, ds)
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert all(c["flag"] is None and c["no_punct"] == 1 for c in live)

    fakes.llm_down_if = None
    runner.retry_llm(ds)
    assert runner.wait_idle(IDLE_S)
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert all(c["no_punct"] == 0 and c["text_final"] == _fake_punct(_kept(c)) for c in live)
    assert all(c["text_final"].endswith("end।") for c in live)
    assert _video(store, ds, "v1")["status"] == "done"


def test_pieces_punctuated_in_context(env):
    """The LLM sees several pieces at once, and a piece's text only ends in a full stop where a sentence ends."""
    store, bus, settings, make = env
    fakes = Fakes()
    inputs = []
    orig = fakes.punctuate

    def punctuate(text, llm):
        inputs.append(text)
        out, no_punct = orig(text, llm)
        return (out if out.endswith("।") else out + "।"), no_punct  # like the LLM: a stop at the end of its input

    fakes.punctuate = punctuate
    ds = _dataset(store, "v1")
    _run(make(fakes), ds)
    pieces = store.pieces(ds, "v1")
    assert [p["text"].endswith("।") for p in pieces] == [i % 3 == 2 or i == 11 for i in range(12)]
    assert all(p["no_punct"] == 0 for p in pieces)
    assert any(t.count("আমি") > 1 for t in inputs)  # windows of several pieces, not one call per piece
    clips = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert clips and all(c["flag"] is None for c in clips)


def test_remote_llm_needs_no_gpu_swap(env):
    """An LLM on another machine (the VM) shares no VRAM: no release before it, no unload after it."""
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    remote = type("RemoteLlm", (), {"local": False})()
    runner = JobRunner(store, bus, FakeGpu(fakes.order), llm=remote, settings=settings, stages=fakes.stage_fns())
    try:
        _run(runner, ds)
        assert _video(store, ds, "v1")["status"] == "done"
        assert ("llm",) in fakes.order
        assert ("release",) not in fakes.order and ("llm_unload",) not in fakes.order
    finally:
        runner.stop()


def test_vocals_and_cut_path_layout(tmp_path):
    assert vocals_path(tmp_path, "ds1", "abc") == tmp_path / "videos" / "ds1" / "abc" / "separate" / "vocals.wav"
    assert cut_dir(tmp_path, "ds1", "abc") == tmp_path / "videos" / "ds1" / "abc" / "cut"


def test_review_edit_during_punctuate_survives(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    orig = fakes.punctuate
    acted = []

    def punctuate(text, llm):  # the reviewer acts after the clip-level punctuate took its snapshot
        if store.stage_done(ds, "v1", "punctuate_pieces") and not acted:
            acted.append(1)
            store.update_clip(ds, "v1_0002", text_final="edited")
            store.update_clip(ds, "v1_0003", text_final="human", status="approved")
        return orig(text, llm)

    fakes.punctuate = punctuate
    _run(make(fakes), ds)
    clips = {c["id"]: c for c in store.clips(ds, video_id="v1")}
    assert (clips["v1_0002"]["status"], clips["v1_0002"]["text_final"]) == ("needs_review", "edited")
    assert (clips["v1_0003"]["status"], clips["v1_0003"]["text_final"]) == ("approved", "human")
    assert clips["v1_0000"]["text_final"] == _kept(clips["v1_0000"]) + "।"
    assert _video(store, ds, "v1")["status"] == "done"


def test_retry_llm_keeps_review_edits_and_approvals(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    fakes.llm_down_if = lambda text: store.stage_done(ds, "v1", "punctuate_pieces")  # clip-level only
    runner = make(fakes)
    _run(runner, ds)
    c1 = store.get_clip(ds, "v1_0001")
    store.update_clip(ds, "v1_0000", text_final="fixed words")
    store.update_clip(ds, "v1_0001", text_final=_kept(c1), status="approved")

    fakes.llm_down_if = None
    runner.retry_llm(ds)
    assert runner.wait_idle(IDLE_S)
    clips = {c["id"]: c for c in store.clips(ds, video_id="v1")}
    assert clips["v1_0000"]["text_final"] == "fixed words"
    assert (clips["v1_0001"]["status"], clips["v1_0001"]["text_final"]) == ("approved", _kept(c1))
    assert clips["v1_0002"]["text_final"] == _kept(clips["v1_0002"]) + "।" and clips["v1_0002"]["no_punct"] == 0


def test_legacy_clip_punctuate_reads_text_a_when_no_pick(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    for s in STAGES[:-1]:
        store.mark_stage(ds, "v1", s, True)
    store.replace_clips(ds, "v1", [
        {"id": "v1_0000", "idx": 0, "start_s": 0, "end_s": 40, "text_a": "v1 old end", "text_b": "other",
         "status": "auto"},
        {"id": "v1_0001", "idx": 1, "start_s": 40, "end_s": 50, "text_a": "x", "text_source": "translated",
         "text_final": "bn", "status": "needs_review"},
    ])
    _run(make(fakes), ds)
    clips = {c["id"]: c for c in store.clips(ds, video_id="v1")}
    assert clips["v1_0000"]["text_final"] == "v1 old end।"
    assert clips["v1_0001"]["text_final"] == "bn"  # a translated legacy clip is left as it is


def test_default_transcribe_a_whisper_adapter(tmp_path):
    wav = tmp_path / "v.wav"
    sf.write(str(wav), np.zeros(16000 * 3, dtype="float32"), 16000)
    seen, progress = {}, []

    def model(audio16k, pieces):
        seen.update(n=len(audio16k), pieces=pieces)
        return [{"text": "t", "tokens": 1, "compression": 1.0, "retry_failed": False}]

    fn = StageFns.default().transcribe_a
    out = fn([{"idx": 0, "start_s": 0.0, "end_s": 2.0}], wav, model, lambda d, t: progress.append((d, t)))
    assert out == [{"text": "t", "tokens": 1, "compression": 1.0, "retry_failed": False}]
    assert seen["n"] == 48000 and seen["pieces"] == [{"idx": 0, "start_s": 0.0, "end_s": 2.0}]
    assert progress == [(1, 1)]


def test_default_llm_unload_calls_client():
    calls = []

    class Llm:
        def unload(self):
            calls.append(1)

    StageFns.default().llm_unload(Llm())
    StageFns.default().llm_unload(object())  # a client without unload is fine
    assert calls == [1]


class FlakyStore(Store):
    """Raises sqlite3.OperationalError once from a chosen store call made by a runner thread."""

    def __init__(self, path):
        super().__init__(path)
        self.fail_failed_update = 0   # update_video(status="failed") calls left to fail
        self.fail_stage_done = 0      # stage_done calls (scheduling reads) from ytds-* threads left to fail

    def update_video(self, dataset_id, video_id, **fields):
        if fields.get("status") == "failed" and self.fail_failed_update:
            self.fail_failed_update -= 1
            raise sqlite3.OperationalError("database or disk is full")
        return super().update_video(dataset_id, video_id, **fields)

    def stage_done(self, dataset_id, video_id, stage):
        if self.fail_stage_done and threading.current_thread().name.startswith("ytds-"):
            self.fail_stage_done -= 1
            raise sqlite3.OperationalError("database is locked")
        return super().stage_done(dataset_id, video_id, stage)


def _flaky_runner(tmp_path, fakes):
    store = FlakyStore(tmp_path / "flaky.sqlite")
    bus = FakeBus()
    r = JobRunner(store, bus, FakeGpu(fakes.order), llm=object(), settings=Settings(data_dir=tmp_path / "var"),
                  stages=fakes.stage_fns())
    return store, bus, r


@pytest.mark.parametrize("stage", ["separate", "pieces"])  # GPU thread, pool thread
def test_store_error_while_failing_a_video_keeps_worker_alive(tmp_path, stage):
    fakes = Fakes(fail={(stage, "v1"): RuntimeError("stage boom")})
    store, bus, runner = _flaky_runner(tmp_path, fakes)
    store.fail_failed_update = 1
    ds = _dataset(store, "v1", "v2", "v3")
    try:
        _run(runner, ds)
        assert all(t.is_alive() for t in runner._threads)
        v1 = _video(store, ds, "v1")
        assert v1["status"] == "failed" and v1["error"] == "stage boom"
        assert all(_video(store, ds, v)["status"] == "done" for v in ("v2", "v3"))
        assert bus.of("log")
    finally:
        runner.stop()


def test_store_error_in_scheduling_keeps_workers_alive(tmp_path):
    fakes = Fakes()
    store, bus, runner = _flaky_runner(tmp_path, fakes)
    ds = _dataset(store, "v1", "v2")
    orig = fakes.download

    def download(video_id, url, out_dir, on_progress, **kw):
        store.fail_stage_done = 3  # the next scheduling reads in runner threads fail
        return orig(video_id, url, out_dir, on_progress, **kw)

    runner.stages.download = download
    try:
        _run(runner, ds)
        assert all(t.is_alive() for t in runner._threads)
        assert all(_video(store, ds, v)["status"] == "done" for v in ("v1", "v2"))
        assert bus.of("log")
    finally:
        runner.stop()


def test_busy_until_running_stage_ends_even_after_skip(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    entered, release = threading.Event(), threading.Event()
    orig = fakes.pieces

    def pieces(vocals_wav, cmap, th):
        entered.set()
        assert release.wait(IDLE_S)
        return orig(vocals_wav, cmap, th)

    fakes.pieces = pieces
    runner = make(fakes)
    assert runner.busy(ds, "v1") is False
    runner.start()
    runner.enqueue(ds)
    assert entered.wait(IDLE_S)
    runner.skip(ds, "v1")
    assert runner.busy(ds, "v1") is True  # Skip does not stop the running stage
    release.set()
    assert runner.wait_idle(IDLE_S)
    assert runner.busy(ds, "v1") is False
    assert _video(store, ds, "v1")["status"] == "skipped"


def test_skip_cancels_running_stage(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1", "v2")
    entered = threading.Event()
    orig = fakes.separate

    def separate(audio_wav, out_wav, model, segment_s, on_progress):
        if _vid(out_wav) != "v1":
            return orig(audio_wav, out_wav, model, segment_s, on_progress)
        entered.set()
        for i in range(10_000):  # a long stage that reports progress; only a cancel ends it early
            on_progress(i, 10_000)
            time.sleep(0.01)
        raise AssertionError("stage was not cancelled")

    fakes.separate = separate
    runner = make(fakes)
    runner.start()
    try:
        runner.enqueue(ds)
        assert entered.wait(IDLE_S)
        runner.skip(ds, "v1")
        assert runner.wait_idle(IDLE_S)
        v1 = _video(store, ds, "v1")
        assert v1["status"] == "skipped" and v1["error"] is None
        assert not store.stage_done(ds, "v1", "separate")
        assert "pieces" not in fakes.calls_for("v1")
        assert runner.busy(ds, "v1") is False
        assert _video(store, ds, "v2")["status"] == "done"
        assert not bus.of("stage_failed")
    finally:
        runner.stop()


def test_retry_after_cancel_runs_the_stage_again(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    runner = make(fakes)
    runner.skip(ds, "v1")  # not in flight: nothing to cancel, and no cancel left behind
    runner.retry(ds, "v1")
    _run(runner, ds)
    assert _video(store, ds, "v1")["status"] == "done"


def test_regroup_failure_marks_video_failed_and_retry_recovers(env):
    store, bus, settings, make = env
    fakes = Fakes()
    fakes.llm_up = False
    ds = _dataset(store, "v1")
    runner = make(fakes)
    _run(runner, ds)
    assert any(c["flag"] == "unsplit" for c in store.clips(ds, video_id="v1"))

    fakes.llm_up = True
    fakes.fail = {("quality", "v1"): RuntimeError("ecapa boom")}
    runner.retry_llm(ds)
    assert runner.wait_idle(IDLE_S)
    v = _video(store, ds, "v1")
    assert v["status"] == "failed" and v["error"] == "ecapa boom"  # not "done" with half-built clips

    fakes.fail = {}
    runner.retry(ds, "v1")
    assert runner.wait_idle(IDLE_S)
    assert _video(store, ds, "v1")["status"] == "done"
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert len(live) == 4 and all(c["flag"] is None and c["status"] == "needs_review" for c in live)
    assert all(c["text_final"] == _kept(c) + "।" for c in live)


def test_restart_mid_regroup_resumes(env):
    store, bus, settings, make = env
    fakes = Fakes()
    fakes.llm_up = False
    ds = _dataset(store, "v1")
    first = make(fakes)
    _run(first, ds)
    first.stop()

    fakes.llm_up = True
    first._run_llm_retry(ds)  # schedules the regroup; no worker threads run it
    assert not any(store.stage_done(ds, "v1", s) for s in STAGES[6:])
    assert _video(store, ds, "v1")["status"] == "queued"
    store.update_video(ds, "v1", status="running")  # the backend died while the regroup's first stage ran

    second = make(fakes)
    second.start()
    assert second.wait_idle(IDLE_S)
    assert _video(store, ds, "v1")["status"] == "done"
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert len(live) == 4 and all(c["flag"] is None and c["status"] == "needs_review" for c in live)


def test_review_before_regroup_group_keeps_clips(env):
    """A clip reviewed after Retry LLM scheduled the regroup but before group ran is not wiped."""
    store, bus, settings, make = env
    fakes = Fakes()
    fakes.llm_up = False
    ds = _dataset(store, "v1")
    runner = make(fakes)
    _run(runner, ds)
    runner.stop()

    fakes.llm_up = True
    runner._run_llm_retry(ds)
    before = store.clips(ds, video_id="v1")
    store.update_clip(ds, before[0]["id"], status="approved")

    second = make(fakes)
    second.start()
    assert second.wait_idle(IDLE_S)
    after = store.clips(ds, video_id="v1")
    assert [(c["id"], c["start_s"], c["end_s"], c["flag"]) for c in after] == \
        [(c["id"], c["start_s"], c["end_s"], c["flag"]) for c in before]
    assert after[0]["status"] == "approved"
    assert _video(store, ds, "v1")["status"] == "done"


@pytest.mark.parametrize("stopped", [True, False])
def test_retry_of_unstarted_studio_video_returns_to_awaiting_cut(env, stopped):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1", origin="studio", status="fetching")
    runner = make(fakes)
    _run(runner, ds)
    assert _video(store, ds, "v1")["status"] == "awaiting_cut"
    if stopped:
        runner.skip(ds, "v1")
    runner.retry(ds, "v1")
    assert runner.wait_idle(IDLE_S)
    assert _video(store, ds, "v1")["status"] == "awaiting_cut"
    assert fakes.calls_for("v1") == ["download"]  # the whole video was not processed without ranges


@pytest.mark.parametrize("cuts", [[[0, 30]], None])
def test_retry_of_started_studio_video_failed_at_cut_runs(env, cuts):
    store, bus, settings, make = env
    fakes = Fakes(fail={("cut", "v1"): RuntimeError("bad file")})
    ds = _dataset(store, "v1", origin="studio", status="fetching")
    runner = make(fakes)
    _run(runner, ds)
    runner.start_video(ds, "v1", cuts)
    assert runner.wait_idle(IDLE_S)
    assert _video(store, ds, "v1")["status"] == "failed"

    fakes.fail = {}
    runner.retry(ds, "v1")
    assert runner.wait_idle(IDLE_S)
    assert _video(store, ds, "v1")["status"] == "done"
    assert fakes.cuts_seen["v1"] == (cuts or [])


def test_download_dispatch_by_origin_and_source(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "dash")
    store.add_video(ds, "yt", "https://youtu.be/yt", origin="studio", status="fetching")
    store.add_video(ds, "local_abc", "local:talk.mkv", origin="studio", source="local", status="fetching")
    store.update_video(ds, "local_abc", title="talk.mkv")
    upload = settings.data_dir / "videos" / ds / "local_abc" / "download" / "upload.mkv"
    upload.parent.mkdir(parents=True)
    upload.write_bytes(b"x")
    _run(make(fakes), ds)

    assert fakes.download_kw == {"dash": {}, "yt": {"keep_video": True}}
    assert fakes.ingested == {"local_abc": (upload, upload.parent)}
    assert "download" not in fakes.calls_for("local_abc")
    yt, local = _video(store, ds, "yt"), _video(store, ds, "local_abc")
    assert (yt["status"], yt["media"], yt["duration_s"]) == ("awaiting_cut", "download/video.mp4", 60.0)
    assert (local["status"], local["media"], local["duration_s"]) == ("awaiting_cut", "download/upload.mkv", 42.0)
    assert local["title"] == "talk.mkv"  # the uploaded file name, not the "upload" stem
    assert _video(store, ds, "dash")["media"] is None


def test_local_download_without_upload_fails(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store)
    store.add_video(ds, "local_abc", "local:talk.mkv", origin="studio", source="local", status="fetching")
    _run(make(fakes), ds)
    v = _video(store, ds, "local_abc")
    assert v["status"] == "failed" and "upload" in v["error"]
    assert fakes.ingested == {}


# --- pause markers (spec 2026-12-03)
def _uneven_pieces(fakes):
    """Pieces 0-4, 4.5-8.5 (0.5 s pause before), 8.5-12.5 (touching): a pause after piece 0 only, and the range end."""
    def pieces(vocals_wav, cmap, th):
        fakes._rec("pieces", _vid(vocals_wav))
        return [{"idx": 0, "range_idx": 0, "start_s": 0.0, "end_s": 4.0},
                {"idx": 1, "range_idx": 0, "start_s": 4.5, "end_s": 8.5},
                {"idx": 2, "range_idx": 0, "start_s": 8.5, "end_s": 12.5}]
    fakes.pieces = pieces


def _recording(fakes, store, ds):
    seen = {"pieces": [], "clips": []}
    orig = fakes.punctuate

    def punctuate(text, llm):
        seen["clips" if store.stage_done(ds, "v1", "punctuate_pieces") else "pieces"].append(text)
        return orig(text, llm)
    fakes.punctuate = punctuate
    return seen


def test_piece_punctuation_gets_pause_marks(env):
    store, bus, settings, make = env
    fakes = Fakes()
    _uneven_pieces(fakes)
    ds = _dataset(store, "v1")
    seen = _recording(fakes, store, ds)
    _run(make(fakes), ds)
    t = [fakes.texts("v1", i)[0] for i in range(3)]
    assert seen["pieces"][0] == f"{t[0]} ‖ {t[1]} {t[2]} ‖"
    assert all("‖" not in (p["text"] or "") for p in store.pieces(ds, "v1"))


def test_clip_punctuation_marks_and_strips(env):
    store, bus, settings, make = env
    fakes = Fakes()
    _uneven_pieces(fakes)
    ds = _dataset(store, "v1")
    seen = _recording(fakes, store, ds)
    _run(make(fakes), ds)
    assert seen["clips"] and all(t.endswith(" ‖") for t in seen["clips"])
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert live and all("‖" not in c["text_final"] for c in live)


def _ellipsis_at_clip_stage(fakes, store, ds):
    orig = fakes.punctuate

    def punctuate(text, llm):
        out, no_punct = orig(text, llm)
        if store.stage_done(ds, "v1", "punctuate_pieces"):
            out = out.rstrip("‖ ").rstrip("।") + "..."
        return out, no_punct
    fakes.punctuate = punctuate


def test_clip_trailing_ellipsis_flags_incomplete(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    _ellipsis_at_clip_stage(fakes, store, ds)
    _run(make(fakes), ds)
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert live and all(c["flag"] == "incomplete_sentence" for c in live)


def test_clip_trailing_ellipsis_keeps_disagree(env):
    store, bus, settings, make = env
    fakes = Fakes(texts=lambda vid, i: (f"{vid} আমি যাই end", f"{vid} সে বসে আছে অনেক দূরে end"))
    ds = _dataset(store, "v1")
    _ellipsis_at_clip_stage(fakes, store, ds)
    _run(make(fakes), ds)
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert live and all(c["flag"] == "disagree" for c in live)


def test_marked_clip_text_legacy_without_pieces():
    from ytds.runner import kept_text, marked_clip_text

    c = {"range_idx": 0, "start_s": 0.0, "end_s": 10.0, "text_a": "আমি যাই", "text_b": "x", "text_pick": None}
    assert marked_clip_text(c, [], 0.3) == kept_text(c) + " ‖"  # legacy clips end on a pause: may end in ।


def test_clip_llm_down_stores_exact_kept_text(env):
    """No punctuation: text_final stays exactly the kept STT text, so Retry LLM still sees machine text."""
    store, bus, settings, make = env
    fakes = Fakes(texts=lambda vid, i: (f"{vid}  {BN}" + ("  end" if i % 3 == 2 else ""),) * 2)  # double spaces
    ds = _dataset(store, "v1")
    fakes.llm_down_if = lambda text: store.stage_done(ds, "v1", "punctuate_pieces")
    _run(make(fakes), ds)
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert live and all(c["no_punct"] == 1 and c["text_final"] == _kept(c) for c in live)


# ElevenLabs provider (spec 2026-12-03 ElevenLabs §5)
EL_WORD = "স্ক্রাইব"  # only in Scribe texts


class StubEleven:
    def __init__(self):
        self.available, self.model_id = True, "scribe_v3"


def _el_text(vid, i):
    return _fake_punct(f"{vid} {EL_WORD} {BN}" + (" end" if i % 3 == 2 else ""))


def _el_runner(make, store, fakes, el):
    store.set_setting("stt_provider", "elevenlabs")
    fakes.el = el
    r = make(fakes)
    r.eleven = StubEleven()
    return r


def test_elevenlabs_all_pieces(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    _run(_el_runner(make, store, fakes, _el_text), ds)

    assert _video(store, ds, "v1")["status"] == "done"
    assert not [o for o in fakes.order if o[0] == "use" and o[1] in ("model_a", "model_b")]
    assert "punctuate" not in fakes.calls_for("v1") and fakes.llm_texts == []
    pieces = store.pieces(ds, "v1")
    assert all(p["stt_source"] == "elevenlabs" and p["text"] == p["text_a"] and p["text_b"] is None for p in pieces)
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert live
    for c in live:
        assert c["flag"] is None and c["cer"] is None and c["text_pick"] == "a"
        assert c["text_final"] == c["text_a"] and c["no_punct"] == 0
    v = _video(store, ds, "v1")
    assert (v["model_a"], v["model_b"]) == ("elevenlabs:scribe_v3", None)


def test_elevenlabs_exhausted_midway_falls_back(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    _run(_el_runner(make, store, fakes, lambda vid, i: _el_text(vid, i) if i < 6 else None), ds)

    assert _video(store, ds, "v1")["status"] == "done"
    assert fakes.seen["transcribe_a"] == list(range(6, 12))
    assert fakes.seen["transcribe_b"] == list(range(6, 12))
    pieces = store.pieces(ds, "v1")
    assert [p["stt_source"] for p in pieces] == ["elevenlabs"] * 6 + [None] * 6
    assert all(p["text"] == p["text_a"] for p in pieces[:6])
    assert _video(store, ds, "v1")["model_a"] == "elevenlabs:scribe_v3+fake-a"
    assert "ElevenLabs credits exhausted: using the local models" in [e["message"] for e in bus.of("log")]


def test_elevenlabs_piece_llm_sees_only_local_text(env):
    """punctuate_pieces runs the LLM over local pieces only; Scribe pieces keep their own punctuation."""
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    r = _el_runner(make, store, fakes, lambda vid, i: _el_text(vid, i) if i < 6 else None)
    store_texts = []
    orig = fakes.punctuate

    def punct(text, llm):
        if not store.stage_done(ds, "v1", "punctuate_pieces"):
            store_texts.append(text)
        return orig(text, llm)

    r.stages.punctuate = punct
    _run(r, ds)
    assert store_texts and not any(EL_WORD in t for t in store_texts)


def test_elevenlabs_provider_without_keys_runs_local(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    store.set_setting("stt_provider", "elevenlabs")
    fakes.el = _el_text
    r = make(fakes)
    assert not r.eleven.available  # Settings() has no keys
    _run(r, ds)
    assert "transcribe_el" not in fakes.calls_for("v1")
    v = _video(store, ds, "v1")
    assert (v["model_a"], v["model_b"]) == ("fake-a", "fake-b")
    assert all(p["stt_source"] is None for p in store.pieces(ds, "v1"))


def test_marked_clip_text_b_pick_keeps_scribe_pieces():
    from ytds.runner import marked_clip_text

    pieces = [{"idx": 0, "range_idx": 0, "start_s": 0.0, "end_s": 2.0, "broken": 0, "stt_source": "elevenlabs",
               "text_a": "স্ক্রাইব লেখা।", "text_b": None},
              {"idx": 1, "range_idx": 0, "start_s": 2.1, "end_s": 4.0, "broken": 0, "stt_source": None,
               "text_a": "হুইস্পার", "text_b": "কোয়েন"}]
    clip = {"range_idx": 0, "start_s": 0.0, "end_s": 4.0, "text_pick": "b", "text_a": "", "text_b": ""}
    assert marked_clip_text(clip, pieces, 0.3).startswith("স্ক্রাইব লেখা। কোয়েন")


def test_elevenlabs_text_kept_when_model_a_fails(env):
    """Scribe text is paid for: when the local half of transcribe_a fails, a retry does not send it again."""
    store, bus, settings, make = env
    fakes = Fakes(fail={("transcribe_a", "v1"): RuntimeError("model A folder is wrong")})
    ds = _dataset(store, "v1")
    sent = []
    el = lambda vid, i: (sent.append(i), _el_text(vid, i) if i < 6 else None)[1]  # noqa: E731
    r = _el_runner(make, store, fakes, el)
    _run(r, ds)
    assert _video(store, ds, "v1")["status"] == "failed"
    assert [p["stt_source"] for p in store.pieces(ds, "v1")] == ["elevenlabs"] * 6 + [None] * 6
    sent.clear()
    fakes.fail.clear()
    r.eleven.available = True  # e.g. a chunk failed; keys are still usable
    r.retry(ds, "v1")
    assert r.wait_idle(IDLE_S)
    assert _video(store, ds, "v1")["status"] == "done"
    assert sent == list(range(6, 12))
    assert [p["stt_source"] for p in store.pieces(ds, "v1")] == ["elevenlabs"] * 6 + [None] * 6


def _sources(bus, stage):
    return [e.get("source") for e in bus.of("progress") if e["stage"] == stage]


def test_progress_events_name_the_stt_source(env):
    """The Prepare screen labels the transcribe bars from `source` (ElevenLabs vs the local models)."""
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    _run(_el_runner(make, store, fakes, lambda vid, i: _el_text(vid, i) if i < 6 else None), ds)
    a = [e for e in bus.of("progress") if e["stage"] == "transcribe_a"]
    assert (a[0]["source"], a[0]["done"], a[0]["total"]) == ("elevenlabs", 0, 12)  # shown before the first chunk
    assert _sources(bus, "transcribe_a")[-1] == "local"  # the fallback for the 6 pieces ElevenLabs left
    assert set(_sources(bus, "transcribe_b")) == {"local"}


def test_progress_source_local_provider(env):
    store, bus, settings, make = env
    ds = _dataset(store, "v1")
    _run(make(Fakes()), ds)
    assert set(_sources(bus, "transcribe_a")) == {"local"}


def test_elevenlabs_latin_words_written_in_bangla(env):
    """Scribe writes English words in Latin letters; the clip text gets them in Bangla script (raw text_a kept)."""
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    _run(_el_runner(make, store, fakes, lambda vid, i: _el_text(vid, i).replace(EL_WORD, "Facebook")), ds)
    pieces = store.pieces(ds, "v1")
    assert len(fakes.translit_seen) == 12
    assert all("Facebook" in p["text_a"] and "ফেসবুক" in p["text"] and not p["broken"] for p in pieces)
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert live and all("Facebook" not in c["text_a"] and "ফেসবুক" in c["text_final"] for c in live)


def test_dropped_clips_get_their_text(env):
    store, bus, settings, make = env
    fakes = Fakes()
    real_quality = fakes.quality

    def quality(vocals_wav, clips, th, scorer=None, embedder=None):
        clips = real_quality(vocals_wav, clips, th, embedder=embedder)
        clips[0].update(status="dropped", drop_reason="dnsmos", dnsmos=2.0)
        return clips

    fakes.quality = quality
    ds = _dataset(store, "v1")
    _run(make(fakes), ds)
    c = store.clips(ds, video_id="v1")[0]
    assert (c["status"], c["drop_reason"]) == ("dropped", "dnsmos")
    assert BN in (c["text_a"] or "")


def _even_words(vid, p, text, inner_gap=0.0):
    """Words spread over the piece; after an inner "।" the next word starts inner_gap later."""
    toks = text.split()
    step = (p["end_s"] - p["start_s"] - inner_gap) / len(toks)
    out, t = [], p["start_s"]
    for w in toks:
        out.append({"text": w, "start": round(t, 3), "end": round(t + step * 0.9, 3)})
        t += step + (inner_gap if w.endswith("।") else 0.0)
    return out


def test_elevenlabs_pieces_split_at_inner_sentence_end(env):
    """A Scribe sentence end inside a piece, followed by a 0.5 s pause, becomes a piece boundary."""
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    # every 3rd piece has an inner sentence end mid-piece: "<vid> স্ক্রাইব শেষ। <BN...>"
    # only the inner ends can close a clip: the other pieces have no sentence end
    text = lambda vid, i: f"{vid} {EL_WORD} শেষ। {BN}" if i % 3 == 1 else f"{vid} {EL_WORD} {BN}"  # noqa: E731
    fakes.el_words = lambda vid, p, t: _even_words(vid, p, t, inner_gap=0.5)
    _run(_el_runner(make, store, fakes, text), ds)

    pieces = store.pieces(ds, "v1")
    assert len(pieces) == 12 + 4  # the 4 pieces with an inner end were split in two
    assert [p["idx"] for p in pieces] == list(range(16))
    assert all(a["end_s"] <= b["start_s"] for a, b in zip(pieces, pieces[1:]))
    firsts = [p for p in pieces if p["text"].endswith("শেষ।")]
    assert len(firsts) == 4 and all(isinstance(p["words"], list) and p["words"] for p in firsts)
    nxt = {p["idx"]: p for p in pieces}
    assert all(nxt[p["idx"] + 1]["start_s"] - p["end_s"] >= 0.3 for p in firsts)
    live = [c for c in store.clips(ds, video_id="v1") if c["status"] != "dropped"]
    assert any(c["text_final"].endswith("শেষ।") for c in live)  # a clip now ends at the inner sentence end


def test_elevenlabs_short_inner_pause_not_split(env):
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    text = lambda vid, i: (f"{vid} {EL_WORD} শেষ। {BN}" if i % 3 == 1 else _el_text(vid, i))  # noqa: E731
    fakes.el_words = lambda vid, p, t: _even_words(vid, p, t, inner_gap=0.1)
    _run(_el_runner(make, store, fakes, text), ds)
    assert len(store.pieces(ds, "v1")) == 12


def _inner_end_text(vid, i):
    return f"{vid} {EL_WORD} শেষ। {BN}" if i % 3 == 1 else f"{vid} {EL_WORD} {BN}"


def _check_order(pieces):
    assert [p["idx"] for p in pieces] == list(range(len(pieces)))
    assert all(a["end_s"] <= b["start_s"] for a, b in zip(pieces, pieces[1:]))


def test_split_mixed_video_interleaves_local_and_scribe_pieces(env):
    """Credits run out midway: split Scribe parts and local pieces are numbered in time order; model A gets only
    the local pieces."""
    store, bus, settings, make = env
    fakes = Fakes()
    ds = _dataset(store, "v1")
    fakes.el_words = lambda vid, p, t: _even_words(vid, p, t, inner_gap=0.5)
    _run(_el_runner(make, store, fakes, lambda vid, i: _inner_end_text(vid, i) if i < 6 else None), ds)
    pieces = store.pieces(ds, "v1")
    _check_order(pieces)
    assert [p["stt_source"] for p in pieces] == ["elevenlabs"] * 8 + [None] * 6  # pieces 1 and 4 were split
    assert len(fakes.seen["transcribe_a"]) == 6


def test_split_pieces_kept_on_retry(env):
    """transcribe_a fails after the Scribe parts were saved: the retry keeps them as they are."""
    store, bus, settings, make = env
    fakes = Fakes(fail={("transcribe_a", "v1"): RuntimeError("model A folder is wrong")})
    ds = _dataset(store, "v1")
    sent = []
    fakes.el_words = lambda vid, p, t: _even_words(vid, p, t, inner_gap=0.5)
    el = lambda vid, i: (sent.append(i), _inner_end_text(vid, i) if i < 6 else None)[1]  # noqa: E731
    r = _el_runner(make, store, fakes, el)
    _run(r, ds)
    first = [(p["start_s"], p["end_s"], p["text_a"]) for p in store.pieces(ds, "v1") if p["stt_source"]]
    assert len(first) == 8
    sent.clear()
    fakes.fail.clear()
    r.eleven.available = True
    r.retry(ds, "v1")
    assert r.wait_idle(IDLE_S)
    pieces = store.pieces(ds, "v1")
    _check_order(pieces)
    assert [(p["start_s"], p["end_s"], p["text_a"]) for p in pieces if p["stt_source"]] == first
    assert len(sent) == 6 and _video(store, ds, "v1")["status"] == "done"
