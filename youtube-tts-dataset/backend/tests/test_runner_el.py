"""Runner stages of ElevenLabs TTS batches (spec 2026-12-08): parse, generate, prepare, check, transliterate.
No real ElevenLabs call: FakeTts stands in for TtsClient and StubScribe for the Scribe client."""
import io
import threading
import time
from pathlib import Path

import numpy as np
import openpyxl
import pytest
import soundfile as sf

from test_runner import IDLE_S, FakeBus, FakeGpu, Fakes, stages_for
from ytds.config import Settings
from ytds.pipeline import EL_STAGES, STAGES
from ytds.pipeline.elevenlabs import ElevenLabsExhausted, ElevenLabsFailed
from ytds.pipeline.eltts import MAYBE_CHARGED, TtsFailed, TtsKeyRejected, TtsMaybeCharged, TtsOutOfCredits, TtsResult
from ytds.runner import GPU_STAGES, LLM_STAGES, BatchPaused, JobRunner, video_dir
from ytds.store import Store

SR = 24000
CUST, SELL = "ক্রেতা", "বিক্রেতা"


def tone(seconds: float = 1.2, freq: float = 220.0, amp: float = 0.3) -> bytes:
    t = np.arange(int(SR * seconds)) / SR
    return (np.sin(2 * np.pi * freq * t) * amp * 32767).astype("<i2").tobytes()


class FakeTts:
    """Records every speak call. Each text gets its own tone frequency (so StubScribe can tell which line it
    hears); 1.2 s by default, or what script[text] says: seconds of tone, raw bytes, an exception, or a list of
    those used one per call (the last one repeats). delays[text]: seconds the call takes. cost = len(text)."""

    def __init__(self, script=None, delays=None):
        self.calls, self.ok, self.closed = [], [], 0
        self.script = dict(script or {})
        self.delays = dict(delays or {})
        self.texts: list[str] = []  # frequency registry
        self._lock = threading.Lock()

    def freq(self, text: str) -> float:
        with self._lock:
            if text not in self.texts:
                self.texts.append(text)
            return 200.0 + 10.0 * self.texts.index(text)

    def audio(self, text: str, seconds: float = 1.2) -> bytes:
        return tone(seconds, self.freq(text))

    def speak(self, text, *, voice_id, model_id, seed, stability, context=None):
        with self._lock:
            self.calls.append({"text": text, "voice_id": voice_id, "model_id": model_id, "seed": seed,
                               "stability": stability, "context": context})
            todo = self.script.get(text, 1.2)
            if isinstance(todo, list):
                todo = todo.pop(0) if len(todo) > 1 else todo[0]
        time.sleep(self.delays.get(text, 0.0))
        if isinstance(todo, Exception):
            raise todo
        with self._lock:
            self.ok.append(text)
        audio = todo if isinstance(todo, bytes) else self.audio(text, todo)
        return TtsResult(audio, "pcm_24000", len(text))

    def close(self):
        self.closed += 1


class StubScribe:
    """Scribe stand-in: finds which line the audio is by its tone and hears it exactly, or what
    heard(call_no, spoken) returns (a text, or an exception to raise)."""

    def __init__(self, tts: FakeTts, heard=None):
        self.available, self.model_id = True, "scribe_v3"
        self.tts, self.heard = tts, heard
        self.calls: list[str] = []

    def transcribe(self, flac: bytes):
        y, sr = sf.read(io.BytesIO(flac), dtype="float32")
        f = np.argmax(np.abs(np.fft.rfft(y * np.hanning(len(y))))) * sr / len(y)
        spoken = self.tts.texts[round((f - 200.0) / 10.0)]
        n = len(self.calls)
        self.calls.append(spoken)
        out = self.heard(n, spoken) if self.heard else spoken
        if isinstance(out, Exception):
            raise out
        return [{"type": "word", "text": w, "start": 0.0, "end": 0.1} for w in out.split()]


def write_sheet(path: Path, convs: dict[str, list[tuple[str | None, str | None]]]) -> None:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in convs.items():
        ws = wb.create_sheet(name)
        ws.append([CUST, SELL])
        for r in rows:
            ws.append(list(r))
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def line(ch: str, n: int) -> str:
    """A normalized line of exactly n characters (n-1 letters and a danda)."""
    return ch * (n - 1) + "।"


@pytest.fixture
def env(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    bus = FakeBus()
    settings = Settings(data_dir=tmp_path / "var")
    runners = []

    def make(fakes, tts, scribe=None):
        r = JobRunner(store, bus, FakeGpu(fakes.order), llm=object(), settings=settings,
                      stages=fakes.stage_fns(), tts_factory=lambda: tts)
        r.eleven = scribe or StubScribe(tts)
        runners.append(r)
        return r

    yield store, bus, settings, make
    for r in runners:
        r.stop()


def el_dataset(store):
    return store.create_dataset("lina", "spk", kind="elevenlabs", voice_id="VOICE", voice_name="Lina",
                                tts_model="eleven_v3")


def add_batch(store, settings, ds, vid, convs, *, cap=100_000, side="seller", stability=None):
    store.add_video(ds, vid, "", origin="elevenlabs", source="sheet", status="queued")
    store.update_video(ds, vid, side=side, credit_cap=cap, stability=stability, title=f"{vid}.xlsx")
    write_sheet(video_dir(settings.data_dir, ds, vid) / "sheet.xlsx", convs)


def seller(*texts, customer="কেমন আছেন?"):
    return [(customer, t) for t in texts]


def run(runner, ds):
    runner.start()
    runner.enqueue(ds)
    assert runner.wait_idle(IDLE_S)


def video(store, ds, vid):
    return next(v for v in store.list_videos(ds) if v["id"] == vid)


def by_idx(store, ds, vid):
    return store.clips(ds, video_id=vid)


def test_constants():
    assert GPU_STAGES[-1] == "transliterate" and "transliterate" in LLM_STAGES
    assert not set(EL_STAGES[:-1]) & set(GPU_STAGES)  # the other EL stages run in the pool
    assert BatchPaused("cap").reason == "cap"


def test_el_batch_runs_its_own_stages(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    add_batch(store, settings, ds, "b1", {"conv one": seller(line("ক", 6), "Facebook এ দেখুন।"),
                                         "conv two": seller(line("খ", 8))})
    store.add_video(ds, "v1", "https://youtu.be/v1")  # a YouTube video in the same dataset
    fakes = Fakes()
    threads = []
    orig = fakes.transliterate

    def translit(texts, llm, on_progress=None):
        threads.append(threading.current_thread().name)
        return orig(texts, llm, on_progress)

    fakes.transliterate = translit
    tts = FakeTts()
    run(make(fakes, tts), ds)

    assert stages_for(bus, "b1") == list(EL_STAGES)
    assert stages_for(bus, "v1") == list(STAGES)
    assert video(store, ds, "b1")["status"] == "done" and video(store, ds, "v1")["status"] == "done"
    assert threads == ["ytds-gpu"]  # transliterate runs on the GPU/LLM thread
    assert [c["text"] for c in tts.calls] == [line("ক", 6), "Facebook এ দেখুন।", line("খ", 8)]
    assert all(c["voice_id"] == "VOICE" and c["model_id"] == "eleven_v3" and c["stability"] == 0.5
               and c["context"] == "কেমন আছেন?" for c in tts.calls)
    assert tts.closed == 1
    clips = by_idx(store, ds, "b1")
    assert [c["id"] for c in clips] == ["b1_0000", "b1_0001", "b1_0002"]
    assert [(c["conv"], c["turn"]) for c in clips] == [("conv one", 1), ("conv one", 2), ("conv two", 1)]
    assert all(c["gen_state"] == "done" and c["status"] == "needs_review" and c["checked"] == 1 for c in clips)
    assert clips[1]["text_auto"] == clips[1]["text_final"] == "ফেসবুক এ দেখুন।"
    t = store.chosen_take(ds, "b1_0000")
    assert t["take"] == 1 and t["fmt"] == "pcm_24000" and t["chars"] == 6
    vdir = video_dir(settings.data_dir, ds, "b1")
    assert (vdir / t["raw_file"]).read_bytes() == tts.audio(line("ক", 6))
    assert t["raw_file"] == "tts/0000_conv_one_1_t1.pcm" and t["wav_file"] == "clips/0000_conv_one_1_t1.wav"
    assert (vdir / t["wav_file"]).is_file()
    assert clips[0]["start_s"] == 0 and clips[0]["end_s"] == pytest.approx(1.5, abs=0.02)
    assert video(store, ds, "b1")["chars_used"] == 6 + len("Facebook এ দেখুন।") + 8
    assert len(bus.of("video_done")) == 2


def test_conversations_whose_names_collide_get_their_own_files(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    a, b = line("ক", 6), line("খ", 6)
    add_batch(store, settings, ds, "b1", {"কাল": seller(a), "কিল": seller(b)})  # safe(): both "ক_ল"
    tts = FakeTts()
    run(make(Fakes(), tts), ds)
    t0, t1 = store.chosen_take(ds, "b1_0000"), store.chosen_take(ds, "b1_0001")
    assert t0["raw_file"] != t1["raw_file"] and t0["wav_file"] != t1["wav_file"]
    vdir = video_dir(settings.data_dir, ds, "b1")
    assert (vdir / t0["raw_file"]).read_bytes() == tts.audio(a)
    assert (vdir / t1["raw_file"]).read_bytes() == tts.audio(b)
    assert [c["status"] for c in by_idx(store, ds, "b1")] == ["needs_review", "needs_review"]  # each heard its own


def test_parse_then_awaits_start(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    add_batch(store, settings, ds, "b1", {"c1": [("দাম কত?", "৫০০ টাকা."), ("ঠিক আছে", None),
                                               ("আর?", "লেখা � কাটা")]}, cap=None)
    tts = FakeTts()
    r = make(Fakes(), tts)
    run(r, ds)
    assert video(store, ds, "b1")["status"] == "awaiting_cut"
    assert [e["video_id"] for e in bus.of("awaiting_cut")] == ["b1"]
    assert stages_for(bus, "b1") == ["parse"] and tts.calls == []
    clips = by_idx(store, ds, "b1")
    assert [(c["id"], c["idx"], c["text_src"], c["context_prev"], c["turn"], c["gen_state"], c["status"])
            for c in clips] == [("b1_0000", 0, "৫০০ টাকা।", "দাম কত?", 1, "pending", None),
                                ("b1_0001", 1, "লেখা � কাটা।", "আর?", 3, "skipped_cut", None)]
    assert all(c["start_s"] == 0 and c["end_s"] == 0 for c in clips)

    store.update_video(ds, "b1", credit_cap=1000)
    r.start_batch(ds, "b1")
    assert r.wait_idle(IDLE_S)
    assert video(store, ds, "b1")["status"] == "done"
    assert [c["text"] for c in tts.calls] == ["৫০০ টাকা।"]


def test_parse_bad_sheet_fails_with_its_message(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    store.add_video(ds, "b1", "", origin="elevenlabs", source="sheet", status="queued")
    wb = openpyxl.Workbook()
    wb.active.title = "bad one"
    wb.active.append(["a", "b"])
    p = video_dir(settings.data_dir, ds, "b1") / "sheet.xlsx"
    p.parent.mkdir(parents=True)
    wb.save(p)
    run(make(Fakes(), FakeTts()), ds)
    v = video(store, ds, "b1")
    assert v["status"] == "failed" and "bad one" in v["error"]


def test_generate_stops_at_first_line_over_cap(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    l1, l2, l3 = line("ক", 10), line("খ", 50), line("গ", 5)
    add_batch(store, settings, ds, "b1", {"c": seller(l1, l2, l3)}, cap=20)
    tts = FakeTts()
    r = make(Fakes(), tts)
    run(r, ds)
    v = video(store, ds, "b1")
    assert [c["text"] for c in tts.calls] == [l1]  # l3 would fit, but order is kept
    assert (v["status"], v["pause_reason"], v["chars_used"]) == ("paused", "cap", 10)
    assert [c["gen_state"] for c in by_idx(store, ds, "b1")] == ["done", "pending", "pending"]
    assert not store.stage_done(ds, "b1", "generate")
    assert bus.of("paused")[-1]["reason"] == "cap" and bus.of("paused")[-1]["video_id"] == "b1"
    prog = [e for e in bus.of("progress") if e["stage"] == "generate"]
    assert prog[-1]["done"] == 1 and prog[-1]["total"] == 3
    assert (prog[-1]["chars_used"], prog[-1]["credit_cap"]) == (10, 20)

    r.stop()
    r2 = make(Fakes(), tts)
    r2.start()  # a restart leaves a paused batch alone
    assert r2.wait_idle(IDLE_S)
    assert video(store, ds, "b1")["status"] == "paused" and len(tts.calls) == 1

    r2.resume_batch(ds, "b1", 100)
    assert r2.wait_idle(IDLE_S)
    v = video(store, ds, "b1")
    assert (v["status"], v["pause_reason"], v["credit_cap"], v["chars_used"]) == ("done", None, 100, 65)
    assert [c["text"] for c in tts.calls] == [l1, l2, l3]


def test_generate_counts_lines_in_flight_against_cap(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    l1, l2, l3 = line("ক", 10), line("খ", 10), line("গ", 10)
    add_batch(store, settings, ds, "b1", {"c": seller(l1, l2, l3)}, cap=20)
    tts = FakeTts(delays={l2: 0.5})  # line 2 is still in flight when line 1 is done
    run(make(Fakes(), tts), ds)
    v = video(store, ds, "b1")
    assert [c["text"] for c in tts.calls] == [l1, l2]
    assert (v["status"], v["pause_reason"], v["chars_used"]) == ("paused", "cap", 20)


def test_generate_resume_after_restart_sends_only_pending(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    l1, l2, l3 = line("ক", 7), line("খ", 9), line("গ", 11)
    add_batch(store, settings, ds, "b1", {"c": seller(l1, l2, l3)}, cap=None)
    tts = FakeTts()
    r = make(Fakes(), tts)
    run(r, ds)
    r.stop()
    # the app died mid-generate: line 1 fully saved; line 2 got its take but not its gen_state or chars_used
    vdir = video_dir(settings.data_dir, ds, "b1")
    for i, clip_id in enumerate(("b1_0000", "b1_0001")):
        (vdir / "tts").mkdir(parents=True, exist_ok=True)
        (vdir / "tts" / f"c_{i + 1}_t1.pcm").write_bytes(tts.audio([l1, l2][i]))
        store.add_take(ds, clip_id, seed=1, raw_file=f"tts/c_{i + 1}_t1.pcm", fmt="pcm_24000", chars=[7, 9][i])
    store.update_clip(ds, "b1_0000", gen_state="done")
    store.update_video(ds, "b1", status="running", credit_cap=1000, chars_used=7)
    r2 = make(Fakes(), tts)
    r2.start()  # no enqueue: start alone resumes
    assert r2.wait_idle(IDLE_S)
    assert [c["text"] for c in tts.calls] == [l3]
    v = video(store, ds, "b1")
    assert (v["status"], v["chars_used"]) == ("done", 7 + 9 + 11)
    assert [c["gen_state"] for c in by_idx(store, ds, "b1")] == ["done"] * 3
    assert [len(store.takes(ds, f"b1_000{i}")) for i in range(3)] == [1, 1, 1]


def test_out_of_credits_pauses_and_resume_continues(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    texts = [line(ch, 6) for ch in "কখগঘঙচ"]
    add_batch(store, settings, ds, "b1", {"c": seller(*texts)})
    tts = FakeTts({t: TtsOutOfCredits("ElevenLabs key is out of credits") for t in texts[1:]})
    r = make(Fakes(), tts)
    run(r, ds)
    v = video(store, ds, "b1")
    assert (v["status"], v["pause_reason"]) == ("paused", "credits")
    states = [c["gen_state"] for c in by_idx(store, ds, "b1")]
    assert states[0] == "done" and set(states[1:]) == {"pending"}
    assert v["chars_used"] == 6
    assert len(tts.calls) <= 3  # stops submitting: only lines already in flight finish

    tts.script = {}
    r.resume_batch(ds, "b1", None)
    assert r.wait_idle(IDLE_S)
    v = video(store, ds, "b1")
    assert (v["status"], v["chars_used"]) == ("done", 36)
    assert sorted(tts.ok) == sorted(texts)  # every line paid for exactly once


def test_key_rejected_pauses(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    add_batch(store, settings, ds, "b1", {"c": seller(line("ক", 6))})
    tts = FakeTts({line("ক", 6): TtsKeyRejected("ElevenLabs rejected the key")})
    run(make(Fakes(), tts), ds)
    v = video(store, ds, "b1")
    assert (v["status"], v["pause_reason"], v["chars_used"]) == ("paused", "key", 0)
    assert tts.closed == 1


def test_failed_line_does_not_stop_batch(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    texts = [line("ক", 6), line("খ", 6), line("গ", 6)]
    add_batch(store, settings, ds, "b1", {"c": seller(*texts)})
    tts = FakeTts({texts[1]: TtsFailed("ElevenLabs HTTP 422: bad text")})
    run(make(Fakes(), tts), ds)
    assert video(store, ds, "b1")["status"] == "done"
    clips = by_idx(store, ds, "b1")
    assert [c["gen_state"] for c in clips] == ["done", "failed", "done"]
    assert clips[1]["gen_error"] == "ElevenLabs HTTP 422: bad text" and store.takes(ds, "b1_0001") == []
    assert video(store, ds, "b1")["chars_used"] == 12


def test_unexpected_generate_error_fails_and_retry_resumes(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    texts = [line("ক", 6), line("খ", 6)]
    add_batch(store, settings, ds, "b1", {"c": seller(*texts)})
    tts = FakeTts({texts[1]: RuntimeError("disk full")})
    r = make(Fakes(), tts)
    run(r, ds)
    v = video(store, ds, "b1")
    assert v["status"] == "failed" and "disk full" in v["error"]
    tts.script = {}
    r.retry(ds, "b1")
    assert r.wait_idle(IDLE_S)
    assert video(store, ds, "b1")["status"] == "done"
    assert tts.ok == texts


def test_dup_lines_skipped_and_free(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    old, late, new = line("ক", 6), line("খ", 7), line("গ", 8)
    store.add_video(ds, "b0", "", origin="elevenlabs", source="sheet", status="done")
    store.replace_clips(ds, "b0", [{"id": "b0_0000", "idx": 0, "text_src": old, "gen_state": "done"},
                                   {"id": "b0_0001", "idx": 1, "text_src": new, "gen_state": "failed"}])
    add_batch(store, settings, ds, "b1", {"c": seller(old, new, late, new)}, cap=None)
    tts = FakeTts()
    r = make(Fakes(), tts)
    run(r, ds)
    assert [c["gen_state"] for c in by_idx(store, ds, "b1")] == ["skipped_dup", "pending", "pending", "skipped_dup"]
    # a pilot generated after the parse: its line is skipped right before it would be sent (deviation 3)
    store.add_video(ds, "b1-pilot", "", origin="elevenlabs", source="sheet", status="done")
    store.replace_clips(ds, "b1-pilot", [{"id": "b1-pilot_0000", "idx": 0, "text_src": late, "gen_state": "done"}])
    store.update_video(ds, "b1", credit_cap=1000)
    r.start_batch(ds, "b1")
    assert r.wait_idle(IDLE_S)
    assert [c["text"] for c in tts.calls] == [new]
    assert [c["gen_state"] for c in by_idx(store, ds, "b1")] == ["skipped_dup", "done", "skipped_dup", "skipped_dup"]
    assert video(store, ds, "b1")["chars_used"] == 8


def test_prepare_drops_short_clips(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    short, silent, ok = line("ক", 6), line("খ", 6), line("গ", 6)
    add_batch(store, settings, ds, "b1", {"c": seller(short, silent, ok)})
    tts = FakeTts({short: 0.5, silent: bytes(SR * 2)})
    scribe = StubScribe(tts)
    run(make(Fakes(), tts, scribe), ds)
    clips = by_idx(store, ds, "b1")
    assert (clips[0]["status"], clips[0]["drop_reason"]) == ("dropped", "length")
    assert clips[0]["end_s"] == pytest.approx(0.8, abs=0.02)
    assert (clips[1]["status"], clips[1]["drop_reason"], clips[1]["gen_error"]) == ("dropped", "length", "no speech")
    assert store.chosen_take(ds, "b1_0001")["wav_file"] is None
    assert clips[2]["status"] == "needs_review" and clips[2]["end_s"] == pytest.approx(1.5, abs=0.02)
    assert len(scribe.calls) == 1  # dropped clips are not checked


def test_check_flags_mismatch_and_not_checked(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    texts = ["মোট ২৪৫০ টাকা।", "আপনার অর্ডার হয়েছে।", line("গ", 6), line("ঘ", 6), line("ঙ", 6)]
    add_batch(store, settings, ds, "b1", {"c": seller(*texts)})
    heard = {0: "মোট 2450 টাকা", 1: "একদম অন্য কথা", 2: ElevenLabsFailed("ElevenLabs HTTP 400: bad"),
             3: ElevenLabsExhausted("all keys out")}
    tts = FakeTts()
    scribe = StubScribe(tts, lambda n, spoken: heard.get(n, spoken))
    run(make(Fakes(), tts, scribe), ds)
    assert video(store, ds, "b1")["status"] == "done" and store.stage_done(ds, "b1", "check")
    assert len(scribe.calls) == 4  # nothing is sent after the keys ran out
    c = by_idx(store, ds, "b1")
    assert (c[0]["status"], c[0]["flag"], c[0]["cer"], c[0]["checked"], c[0]["text_a"]) == \
        ("needs_review", None, 0.0, 1, "মোট 2450 টাকা")
    assert (c[1]["status"], c[1]["flag"], c[1]["checked"]) == ("flagged", "mismatch", 1) and c[1]["cer"] > 0.15
    for x in c[2:]:
        assert (x["status"], x["flag"], x["checked"]) == ("needs_review", "not_checked", 0)
    t = store.chosen_take(ds, "b1_0001")
    assert t["scribe_text"] == "একদম অন্য কথা" and t["cer"] == c[1]["cer"]


def test_transliterate_fills_text_auto_and_keeps_edits(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    texts = ["Facebook পেজে দেখুন।", "Facebook লিংক দিচ্ছি।", "XYZ কোড দিন।", "XYZ নম্বর বলুন।"]
    add_batch(store, settings, ds, "b1", {"c": seller(*texts)}, cap=None)
    fakes = Fakes()
    orig = fakes.transliterate

    def translit(ts, llm, on_progress=None):
        return [(t, True) if "XYZ" in t else r for t, r in zip(ts, orig(ts, llm, on_progress))]

    fakes.transliterate = translit
    tts = FakeTts()
    scribe = StubScribe(tts, lambda n, spoken: "সম্পূর্ণ ভিন্ন কিছু শোনা গেল" if n == 3 else spoken)
    r = make(fakes, tts, scribe)
    run(r, ds)
    store.update_clip(ds, "b1_0001", text_final="আমার লেখা")  # an edit made before the batch finished
    store.update_video(ds, "b1", credit_cap=1000)
    r.start_batch(ds, "b1")
    assert r.wait_idle(IDLE_S)
    c = by_idx(store, ds, "b1")
    assert (c[0]["text_auto"], c[0]["text_final"]) == ("ফেসবুক পেজে দেখুন।", "ফেসবুক পেজে দেখুন।")
    assert (c[1]["text_auto"], c[1]["text_final"]) == ("ফেসবুক লিংক দিচ্ছি।", "আমার লেখা")
    assert (c[2]["text_auto"], c[2]["text_final"], c[2]["flag"]) == (texts[2], texts[2], "script_guard")
    assert c[3]["flag"] == "mismatch"  # a guard failure does not hide a mismatch
    assert c[0]["status"] == "needs_review" and all(x["status"] != "approved" for x in c)


def test_regenerate_adds_take_and_keeps_text(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    text = line("ক", 6)
    add_batch(store, settings, ds, "b1", {"c": seller(text)}, stability=1.0)
    tts = FakeTts({text: [1.2, 2.0]})
    r = make(Fakes(), tts)
    run(r, ds)
    store.update_clip(ds, "b1_0000", text_final="রিভিউ করা লেখা", status="approved")

    out = r.regenerate_clip(ds, "b1_0000", reset_text=False)
    assert out["id"] == "b1_0000" and out["text_final"] == "রিভিউ করা লেখা"
    assert (out["status"], out["gen_state"], out["checked"]) == ("needs_review", "done", 1)
    assert out["end_s"] == pytest.approx(2.3, abs=0.02) and out["start_s"] == 0
    takes = store.takes(ds, "b1_0000")
    assert [(t["take"], t["chosen"]) for t in takes] == [(1, 0), (2, 1)]
    assert takes[1]["raw_file"] == "tts/0000_c_1_t2.pcm" and takes[1]["wav_file"] == "clips/0000_c_1_t2.wav"
    assert takes[1]["cer"] == 0.0 and takes[1]["seed"] == tts.calls[1]["seed"]
    assert tts.calls[1]["stability"] == 1.0 and tts.calls[1]["context"] == "কেমন আছেন?"
    assert video(store, ds, "b1")["chars_used"] == 12
    assert not r.busy(ds, "b1")

    out = r.regenerate_clip(ds, "b1_0000", reset_text=True)
    assert out["text_final"] == out["text_auto"] == text
    assert len(store.takes(ds, "b1_0000")) == 3 and video(store, ds, "b1")["chars_used"] == 18


def test_regenerate_out_of_credits_leaves_clip(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    text = line("ক", 6)
    add_batch(store, settings, ds, "b1", {"c": seller(text)})
    tts = FakeTts()
    r = make(Fakes(), tts)
    run(r, ds)
    before = store.get_clip(ds, "b1_0000")
    for err in (TtsOutOfCredits("out"), TtsKeyRejected("key")):
        tts.script = {text: err}
        with pytest.raises(type(err)):
            r.regenerate_clip(ds, "b1_0000", reset_text=True)
    assert store.get_clip(ds, "b1_0000") == before
    assert len(store.takes(ds, "b1_0000")) == 1 and video(store, ds, "b1")["chars_used"] == 6
    assert not r.busy(ds, "b1")


# --- final-review fixes
def test_maybe_charged_line_fails_and_counts_as_spent(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    l1, l2 = line("ক", 10), line("খ", 7)
    add_batch(store, settings, ds, "b1", {"c": seller(l1, l2)})
    tts = FakeTts({l1: TtsMaybeCharged(MAYBE_CHARGED)})
    run(make(Fakes(), tts), ds)
    c = by_idx(store, ds, "b1")
    assert (c[0]["gen_state"], c[0]["gen_error"]) == (
        "failed", "Request timed out after sending; ElevenLabs may have charged for it.")
    assert c[1]["gen_state"] == "done"
    assert [x["text"] for x in tts.calls] == [l1, l2]
    assert video(store, ds, "b1")["chars_used"] == 17  # the timed-out line counts as spent


def test_regenerate_maybe_charged_counts_as_spent(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    text = line("ক", 6)
    add_batch(store, settings, ds, "b1", {"c": seller(text)})
    tts = FakeTts()
    r = make(Fakes(), tts)
    run(r, ds)
    tts.script = {text: TtsMaybeCharged(MAYBE_CHARGED)}
    with pytest.raises(TtsMaybeCharged):
        r.regenerate_clip(ds, "b1_0000", reset_text=False)
    assert video(store, ds, "b1")["chars_used"] == 12 and len(store.takes(ds, "b1_0000")) == 1


def test_generate_runs_one_batch_at_a_time_per_dataset(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    add_batch(store, settings, ds, "b1", {"c": seller(*[line("ক", 4 + i) for i in range(3)])})
    add_batch(store, settings, ds, "b2", {"c": seller(*[line("খ", 4 + i) for i in range(3)])})
    active = {"ক": 0, "খ": 0}
    overlap = []
    lock = threading.Lock()

    class Tracking(FakeTts):
        def speak(self, text, **kw):
            with lock:
                active[text[0]] += 1
                if all(active.values()):
                    overlap.append(text)
            try:
                time.sleep(0.05)
                return super().speak(text, **kw)
            finally:
                with lock:
                    active[text[0]] -= 1

    tts = Tracking()
    run(make(Fakes(), tts), ds)
    assert overlap == []  # the second batch waited for the first one's generate stage
    assert video(store, ds, "b1")["status"] == video(store, ds, "b2")["status"] == "done"
    assert len(tts.calls) == 6


def test_transliterate_rechecks_against_bangla_script(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    texts = ["Facebook পেজে দেখুন।", line("গ", 6), line("ঘ", 6)]
    add_batch(store, settings, ds, "b1", {"c": seller(*texts)})
    fakes = Fakes()
    orig = fakes.transliterate

    def translit(ts, llm, on_progress=None):
        return [(t, True) if t[0] in "গঘ" else r for t, r in zip(ts, orig(ts, llm, on_progress))]

    fakes.transliterate = translit
    tts = FakeTts()

    def heard(n, spoken):
        if n == 2:
            return ElevenLabsExhausted("all keys out")
        return spoken.replace("Facebook", "ফেসবুক")  # Scribe writes the English word in Bangla script

    r = make(fakes, tts, StubScribe(tts, heard))
    run(r, ds)
    c = by_idx(store, ds, "b1")
    assert (c[0]["flag"], c[0]["status"], c[0]["cer"]) == (None, "needs_review", 0.0)
    assert store.chosen_take(ds, "b1_0000")["cer"] == 0.0
    assert c[1]["flag"] == "script_guard"
    assert (c[2]["flag"], c[2]["checked"]) == ("not_checked", 0)  # a guard failure does not hide not_checked

    # a reviewed clip keeps its status; only cer and flag follow
    store.update_clip(ds, "b1_0000", status="approved", flag="mismatch", cer=0.9)
    store.update_take(ds, "b1_0000", 1, cer=0.9)
    r._stage_transliterate(ds, "b1")
    c0 = store.get_clip(ds, "b1_0000")
    assert (c0["status"], c0["flag"], c0["cer"]) == ("approved", None, 0.0)

    # a regenerated take is checked against the Bangla-script text too
    out = r.regenerate_clip(ds, "b1_0000", reset_text=False)
    assert (out["flag"], out["status"], out["cer"]) == (None, "needs_review", 0.0)


def test_regenerate_serialized_per_batch(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    text = line("ক", 6)
    add_batch(store, settings, ds, "b1", {"c": seller(text)})
    tts = FakeTts()
    r = make(Fakes(), tts)
    run(r, ds)
    slow_video, slow_takes = r._video, store.takes

    def video_slowly(*a):
        v = slow_video(*a)
        time.sleep(0.05)
        return v

    def takes_slowly(*a):
        t = slow_takes(*a)
        time.sleep(0.05)
        return t

    r._video, store.takes = video_slowly, takes_slowly
    errors = []

    def regen():
        try:
            r.regenerate_clip(ds, "b1_0000", reset_text=False)
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=regen) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    store.takes = slow_takes
    assert errors == []
    takes = store.takes(ds, "b1_0000")
    assert [t["take"] for t in takes] == [1, 2, 3]
    assert len({t["raw_file"] for t in takes}) == 3
    assert video(store, ds, "b1")["chars_used"] == 18


def test_finish_paused_batch_reviews_what_exists(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    l1, l2, l3 = line("ক", 10), line("খ", 50), line("গ", 5)
    add_batch(store, settings, ds, "b1", {"c": seller(l1, l2, l3)}, cap=20)
    tts = FakeTts()
    r = make(Fakes(), tts)
    run(r, ds)
    assert video(store, ds, "b1")["status"] == "paused"
    assert r.finish_batch(ds, "b1") == 2
    assert r.wait_idle(IDLE_S)
    v = video(store, ds, "b1")
    assert v["status"] == "done" and store.stage_done(ds, "b1", "generate")
    c = by_idx(store, ds, "b1")
    assert [x["gen_state"] for x in c] == ["done", "skipped_cap", "skipped_cap"]
    assert c[0]["status"] == "needs_review" and c[1]["status"] is None
    assert [x["text"] for x in tts.calls] == [l1]
    # the lines left out are not duplicates: a later sheet can generate them
    add_batch(store, settings, ds, "b2", {"c": seller(l2, l3)})
    r.enqueue(ds)
    assert r.wait_idle(IDLE_S)
    assert [x["text"] for x in tts.calls] == [l1, l2, l3]


# --- transcripts (.txt)
def add_text_batch(store, settings, ds, vid, text: str, *, cap=100_000, title="s.txt"):
    store.add_video(ds, vid, "", origin="elevenlabs", source="transcript", status="queued")
    store.update_video(ds, vid, credit_cap=cap, title=title)
    p = video_dir(settings.data_dir, ds, vid) / "transcript.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_parse_picks_transcript_parser(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    a = line("ক", 6)
    add_text_batch(store, settings, ds, "t1", f"{a[:-1]}\n\n{line('খ', 7)}\n")
    tts = FakeTts()
    run(make(Fakes(), tts), ds)
    assert video(store, ds, "t1")["status"] == "done"
    clips = by_idx(store, ds, "t1")
    assert [(c["text_src"], c["conv"], c["turn"], c["context_prev"]) for c in clips] == [
        (a, "s.txt", 1, None), (line("খ", 7), "s.txt", 3, None)]
    assert [(c["text"], c["context"]) for c in tts.calls] == [(a, None), (line("খ", 7), None)]


def test_second_transcript_skips_lines_already_generated(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    a, b, c = line("ক", 6), line("খ", 7), line("গ", 8)
    add_text_batch(store, settings, ds, "t1", f"{a}\n{b}\n")
    tts = FakeTts()
    r = make(Fakes(), tts)
    run(r, ds)
    add_text_batch(store, settings, ds, "t2", f"{b}\n{c}\n", cap=None, title="full.txt")
    r.enqueue(ds)
    assert r.wait_idle(IDLE_S)
    assert [x["gen_state"] for x in by_idx(store, ds, "t2")] == ["skipped_dup", "pending"]


def test_parse_bad_transcript_fails_with_its_message(env):
    store, bus, settings, make = env
    ds = el_dataset(store)
    store.add_video(ds, "t1", "", origin="elevenlabs", source="transcript", status="queued")
    p = video_dir(settings.data_dir, ds, "t1") / "transcript.txt"
    p.parent.mkdir(parents=True)
    p.write_bytes("এক।".encode("utf-16"))
    run(make(Fakes(), FakeTts()), ds)
    v = video(store, ds, "t1")
    assert v["status"] == "failed" and "UTF-8" in v["error"]
