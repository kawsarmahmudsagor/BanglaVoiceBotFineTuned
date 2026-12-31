from pathlib import Path
from dataclasses import replace
"""Task 5: Bangla TTS through the tts-playground workers. A fake WorkerClient stands in for the worker process."""
import threading, time
from types import SimpleNamespace as NS

import pytest
from app.core.text import bn_normalize

from voicebot.audio_io import BrowserAudio, play_kwargs
from voicebot.bn import UNSUPPORTED
from voicebot.bn.playground import WorkerError, textsplit
from voicebot.bn.tts_worker import (DEFAULT_F5_FAST, DEFAULT_NFE_STEP, BanglaWorkerEngine, list_refs, make_worker_stream, take_sentence_timings)
from voicebot.catalog import Entry
from voicebot.config import Settings
from voicebot.conversation import Conversation
from voicebot.llm.base import GenerationParams
from voicebot.models import ModelManager
from voicebot.session import VoiceSession
from voicebot.tts import output_format

PCM = b"\x01\x00" * 480
LATE = b"\x02\x00" * 480
DONE = ("J", {"ev": "done", "synth_s": 0.2, "audio_s": 0.5})


class FakeClient:
    """Like tts-playground's WorkerClient: load() starts the worker, synth() yields its frames."""
    def __init__(self, family="chatterbox", script=None):
        self.family, self.sample_rate, self.cmd = family, None, ["fake-worker", family]
        self.loads, self.reqs, self.closed, self._alive = [], [], False, False
        self.script = script or (lambda client, req: iter([("A", PCM), DONE]))
    def alive(self): return self._alive
    def load(self, ckpt, device="cuda"):
        self.loads.append((ckpt, device)); self._alive, self.sample_rate = True, 24000
        return {"ev": "loaded", "sample_rate": 24000}
    def synth(self, req):
        if not self._alive: raise WorkerError("worker is not running")
        self.reqs.append(req)
        yield from self.script(self, req)
    def die(self): self._alive = False
    def close(self): self.closed, self._alive = True, False


def loaded(client=None, **kw):
    client = client or FakeClient(**kw); client.load("ckpt"); return client


def run_entry(tmp_path, family="chatterbox", run="r-00000001", refs=True):
    export = tmp_path / run / "export" / "model"; export.mkdir(parents=True)
    opts = {"dataset": "ds-train", "run": run}
    if refs:
        (export / "refs").mkdir()
        (export / "refs" / "spk1.wav").write_bytes(b"RIFF")
        (export / "refs" / "spk1.txt").write_text("আমি ভাত খাই।", encoding="utf-8")
        opts["refs_dir"] = str(export / "refs")
    return Entry(slug=run, kind="tts", role=None, engine="worker", model=str(export), device="cuda", family=family,
                 label=f"FT {run}", options=opts)


BASE_CB = Entry(slug="chatterbox-bangla", kind="tts", role=None, engine="worker", model="BosonLab/chatterbox-bangla",
                device="cuda", family="chatterbox", label="Base · Chatterbox Bangla (BosonLab)")
SETTINGS = Settings.load(env={})


def play(stream, text, **extra):
    """Speak text through the real TextToAudioStream (muted) with the voice agent's play kwargs."""
    chunks = []
    stream.feed(text)
    stream.play(on_audio_chunk=chunks.append, muted=True, **{**play_kwargs(SETTINGS), **extra})
    return b"".join(chunks)


# ---------- the engine ----------

def test_synthesize_sends_normalized_text():
    client = loaded(); eng = BanglaWorkerEngine(client)
    assert eng.synthesize("৳৫০০ দিন") is True
    sent = client.reqs[0]["text"]
    assert sent == bn_normalize("৳৫০০ দিন", mode="tts").strip() and sent != "৳৫০০ দিন"
    assert eng.queue.get_nowait() == PCM

def test_a_quick_line_is_synthesized_beside_the_reply():
    client = loaded(); eng = BanglaWorkerEngine(client)
    assert eng.speak_aside("৳৫০০ দেখছি।") == PCM and eng.queue.empty() and eng.timings_log == []
    assert client.reqs[0]["text"] == bn_normalize("৳৫০০ দেখছি।", mode="tts").strip()
    assert eng.speak_aside("  ") == b""
    client.script = lambda c, req: iter([("A", PCM), ("J", {"ev": "error", "message": "x"})])
    assert eng.speak_aside("দেখছি।") == b""
    client.die()
    assert eng.speak_aside("দেখছি।") == b"" and len(client.reqs) == 2

def test_a_quick_line_waits_for_the_sentence_being_spoken():
    order, gate = [], threading.Event()
    def script(client, req):
        order.append(("start", req["text"])); gate.wait(2); order.append(("end", req["text"]))
        yield ("A", PCM); yield DONE
    eng = BanglaWorkerEngine(loaded(script=script))
    jobs = [threading.Thread(target=f, args=(t,)) for f, t in ((eng.synthesize, "এক।"), (eng.speak_aside, "দুই।"))]
    jobs[0].start(); time.sleep(0.05); jobs[1].start(); time.sleep(0.05)
    assert len(order) == 1
    gate.set(); [j.join(3) for j in jobs]
    assert [kind for kind, _ in order] == ["start", "end", "start", "end"]

def test_blank_after_normalize_is_skipped():
    client = loaded(); eng = BanglaWorkerEngine(client)
    assert eng.synthesize("  \n ") is True and client.reqs == [] and eng.timings_log == []

def test_failed_sentence_logged_and_reply_continues(caplog):
    def script(client, req):
        if "প্রথম" in req["text"]:
            return iter([("J", {"ev": "error", "message": "CUDA OOM"})])
        return iter([("A", PCM), DONE])
    client = FakeClient(script=script)
    stream = make_worker_stream(BASE_CB, SETTINGS, spawn=lambda family: client)
    audio = play(stream, "প্রথম বাক্যটি এখানে আছে। দ্বিতীয় বাক্যটি এখানে আছে।")
    assert len(client.reqs) == 2 and PCM in audio                   # the second sentence still played
    assert "CUDA OOM" in caplog.text
    timings = take_sentence_timings(stream.engine)
    assert [t["error"] for t in timings] == ["CUDA OOM", None]
    assert stream.engine.take_crash() is None                        # a failed sentence is not a crash

def test_worker_crash_surfaces_tts_error():
    def script(client, req):
        client.die(); raise WorkerError("worker exited during synthesis\nTraceback: boom")
    client = FakeClient(script=script)
    stream = make_worker_stream(BASE_CB, SETTINGS, spawn=lambda family: client)
    play(stream, "প্রথম বাক্যটি এখানে আছে। দ্বিতীয় বাক্যটি এখানে আছে।")
    assert len(client.reqs) == 1                                     # the rest of the reply is skipped
    assert "worker exited during synthesis" in stream.engine.take_crash()
    assert stream.engine.take_crash() is None                        # reported once
    client.script = lambda c, req: iter([("A", PCM), DONE])
    assert PCM in play(stream, "আবার বলছি, শুনতে পাচ্ছেন?")         # the next reply restarts the worker
    assert len(client.loads) == 2

    # the session turns the crash into a tts_error event for the UI
    events, crash = [], ["worker exited during synthesis"]
    fake = FakeStream(engine=NS(take_crash=lambda: crash.pop() if crash else None))
    s = make_session(fake, events)
    s.handle({"type": "send_text", "text": "হ্যালো"})
    wait_for(lambda: any(e["type"] == "assistant_done" for e in events))
    errors = [e for e in events if e["type"] == "error"]
    assert errors and errors[0]["code"] == "tts_error" and "worker exited during synthesis" in errors[0]["message"]

def test_sentence_timings_taken_and_cleared():
    client = loaded(); eng = BanglaWorkerEngine(client)
    eng.synthesize("আমি ভাত খাই।"); eng.synthesize("তুমি কী খাও?")
    timings = take_sentence_timings(eng)
    assert [t["text"] for t in timings] == ["আমি ভাত খাই।", "তুমি কী খাও?"]
    assert set(timings[0]) == {"text", "synth_ms", "audio_s", "first_chunk_ms", "error", "start_perf"}
    assert timings[0]["synth_ms"] == 200 and timings[0]["audio_s"] == 0.5 and timings[0]["first_chunk_ms"] >= 0
    assert take_sentence_timings(eng) == []

def test_play_kwargs_bangla():
    settings = Settings.load(env={"TTS_FAST_SENTENCE_FRAGMENT": "true", "TTS_SENTENCE_SILENCE_MS": "250"})
    assert play_kwargs(settings)["tokenize_sentences"] is textsplit.split and play_kwargs(settings)["sentence_silence_duration"] == 0
    assert play_kwargs(settings) == {"minimum_sentence_length": 10, "fast_sentence_fragment": False,
                                     "force_first_fragment_after_words": 30, "sentence_silence_duration": 0,
                                     "tokenize_sentences": textsplit.split}


# ---------- reference voices ----------

def test_refs_own_clip_first_and_builtin_for_chatterbox(tmp_path):
    run = run_entry(tmp_path)
    refs = list_refs(run, [BASE_CB, run])
    assert refs[0]["id"] == str(tmp_path / run.slug / "export" / "model" / "refs" / "spk1.wav")
    assert refs[0]["text"] == "আমি ভাত খাই।" and "spk1" in refs[0]["label"]
    assert any(r["id"] == "builtin" for r in refs)
    assert {"id", "label", "wav", "text", "seconds", "warning", "kind"} == set(refs[0]) and refs[0]["kind"] == "clip"
    base = list_refs(BASE_CB, [BASE_CB, run])
    assert base[0]["id"] == "builtin" and base[-1]["id"] == refs[0]["id"]   # base: docs voices, then the runs' clips
    f5 = list_refs(run_entry(tmp_path, family="f5", run="r-00000003"), [])
    assert not any(r["id"] == "builtin" for r in f5)

def test_base_model_lists_a_named_runs_clips_by_name(tmp_path):
    run = run_entry(tmp_path)
    named = replace(run, options={**run.options, "run_name": "Farhan · Chatterbox LoRA · Dec 1"})
    labels = [r["label"] for r in list_refs(BASE_CB, [BASE_CB, named])]
    assert labels[-1].startswith("Dataset voice · spk1 (Farhan · Chatterbox LoRA · Dec 1, r-00000001")
    labels = [r["label"] for r in list_refs(BASE_CB, [BASE_CB, run])]
    assert labels[-1].startswith("Dataset voice · spk1 (ds-train, run r-00000001")


def test_refs_of_a_run_without_export_refs_come_from_prepared_refs(tmp_path):
    import json
    ds = tmp_path / "datasets" / "ds-train"; (ds / "refs").mkdir(parents=True)
    (ds / "refs" / "spk9.wav").write_bytes(b"RIFF"); (ds / "refs" / "spk9.txt").write_text("নমস্কার।", encoding="utf-8")
    run = run_entry(tmp_path, run="r-00000002", refs=False)
    (tmp_path / "r-00000002" / "prepared_refs.json").write_text(
        json.dumps([{"role": "train", "path": str(ds)}]), encoding="utf-8")
    assert list_refs(run, [run])[0]["id"] == str(ds / "refs" / "spk9.wav")

def test_default_ref_is_the_runs_own_clip(tmp_path):
    run = run_entry(tmp_path); client = FakeClient()
    stream = make_worker_stream(run, SETTINGS, spawn=lambda family: client)
    assert client.loads[-1] == (run.model, "cuda")
    assert stream.tts_ref == list_refs(run, [])[0]["id"] and stream.nfe_step == DEFAULT_NFE_STEP and stream.seed == 0
    stream.engine.synthesize("আমি ভাত খাই।")
    req = client.reqs[-1]
    assert (req["ref_wav"], req["ref_text"], req["seed"], req["nfe_step"]) == (stream.tts_ref, "আমি ভাত খাই।", 0, DEFAULT_NFE_STEP)


def write_clip(refs, name, seconds, text="আমি ভাত খাই।"):
    """A silent 24 kHz WAV of the given length, with its transcript, in an export refs dir."""
    import wave
    with wave.open(str(refs / f"{name}.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(b"\x00\x00" * int(24000 * seconds))
    (refs / f"{name}.txt").write_text(text, encoding="utf-8")
    return str(refs / f"{name}.wav")


def f5_run_with_clips(tmp_path, clips):
    run = run_entry(tmp_path, family="f5", refs=False)
    refs = tmp_path / run.slug / "export" / "model" / "refs"; refs.mkdir()
    paths = {name: write_clip(refs, name, secs) for name, secs in clips.items()}
    return Entry(**{**run.__dict__, "options": {**run.options, "refs_dir": str(refs)}}), paths


def test_f5_default_ref_skips_clips_over_12_s(tmp_path):
    # r-8561459d shipped an 18 s reference: F5 cuts it to 12 s but keeps the whole transcript (garbled speech)
    run, paths = f5_run_with_clips(tmp_path, {"Alpha": 18.0, "Beta": 9.0})
    client = FakeClient(family="f5")
    stream = make_worker_stream(run, SETTINGS, spawn=lambda family: client)
    assert stream.tts_ref == paths["Beta"]


def test_f5_long_clip_still_used_when_it_is_the_only_one(tmp_path, caplog):
    run, paths = f5_run_with_clips(tmp_path, {"Alpha": 18.0})
    stream = make_worker_stream(run, SETTINGS, spawn=lambda family: FakeClient(family="f5"))
    assert stream.tts_ref == paths["Alpha"]          # the run's own voice over a docs voice; the UI shows the warning
    assert "12" in caplog.text
    refs = list_refs(run, [])
    assert refs[0]["id"] == paths["Alpha"] and refs[0]["warning"] and refs[0]["seconds"] == pytest.approx(18.0)


def test_tts_ref_setting_picks_the_clip_by_name(tmp_path):
    run, paths = f5_run_with_clips(tmp_path, {"Alpha": 7.0, "Farhan(premium)": 9.0})
    settings = Settings.load(env={"TTS_REF": "Farhan(premium)"})
    stream = make_worker_stream(run, settings, spawn=lambda family: FakeClient(family="f5"))
    assert stream.tts_ref == paths["Farhan(premium)"]


def test_tts_ref_setting_without_a_match_falls_back_to_the_default(tmp_path, caplog):
    run, paths = f5_run_with_clips(tmp_path, {"Alpha": 7.0})
    settings = Settings.load(env={"TTS_REF": "Nobody"})
    stream = make_worker_stream(run, settings, spawn=lambda family: FakeClient(family="f5"))
    assert stream.tts_ref == paths["Alpha"]
    assert "TTS_REF" in caplog.text


def test_sh_respelling_for_a_listed_voice_only(tmp_path):
    # Farhan and Lina say a lone স as "ch" (training-26, 2026-12-11); শ is said right. Sonya is left alone.
    for name, sent in (("Lina(take2)", "শাহায্য শেটির স্কুল।"), ("Sonya(support)", "সাহায্য সেটির স্কুল।")):
        run, _ = f5_run_with_clips(tmp_path / name, {name: 9.0})
        client = FakeClient(family="f5")
        stream = make_worker_stream(run, SETTINGS, spawn=lambda family: client)
        stream.engine.synthesize("সাহায্য সেটির স্কুল।")
        assert client.reqs[-1]["text"] == sent, name


def test_sh_respelling_follows_a_ref_switch(tmp_path):
    from voicebot.bn.tts_worker import apply_ref, _refs
    run, paths = f5_run_with_clips(tmp_path, {"Sonya": 8.0, "Farhan": 9.0})
    client = FakeClient(family="f5")
    stream = make_worker_stream(run, Settings.load(env={"TTS_REF": "Sonya"}), spawn=lambda family: client)
    stream.engine.synthesize("সাহায্য।")
    assert client.reqs[-1]["text"] == "সাহায্য।"
    farhan = next(r for r in _refs(run, []) if str(r.wav) == paths["Farhan"])
    apply_ref(stream, farhan, paths["Farhan"])
    stream.engine.synthesize("সাহায্য।")
    assert client.reqs[-1]["text"] == "শাহায্য।"


def test_the_f5_respellings_are_not_sent_to_the_other_models(tmp_path):
    # The same voice name and text on each family: only F5 gets the শ and the word spellings made for it.
    text = "সাহায্য লাগলে বর্গফুট নিশ্চিত করুন।"
    for family, sent in (("f5", "শাহায্য লাগলে বর্গোফুট নিশ্চিত্ করুন।"), ("chatterbox", text), ("cosyvoice", text)):
        client = FakeClient(family=family)
        eng = BanglaWorkerEngine(loaded(client), sh_voices=("Lina",), family=family)
        eng.set_voice("Lina(salam)")
        eng.synthesize(text)
        eng.speak_aside(text)
        assert [r["text"] for r in client.reqs] == [sent, sent], family


def test_a_stream_knows_its_model_family(tmp_path):
    for family in ("f5", "chatterbox", "cosyvoice"):
        run = run_entry(tmp_path / family, family=family)
        stream = make_worker_stream(run, SETTINGS, spawn=lambda f: FakeClient(family=f))
        assert stream.engine.f5 is (family == "f5")


def test_sh_respelling_off_when_no_voices_are_set(tmp_path):
    run, _ = f5_run_with_clips(tmp_path, {"Lina": 9.0})
    client = FakeClient(family="f5")
    stream = make_worker_stream(run, Settings.load(env={"TTS_SH_VOICES": "off"}), spawn=lambda family: client)
    stream.engine.synthesize("সাহায্য।")
    assert client.reqs[-1]["text"] == "সাহায্য।"


def test_ref_list_gives_length_and_no_warning_for_a_short_clip(tmp_path):
    run, paths = f5_run_with_clips(tmp_path, {"Beta": 9.0})
    ref = list_refs(run, [])[0]
    assert ref["seconds"] == pytest.approx(9.0) and ref["warning"] is None


# ---------- session settings ----------

class FakeStream:
    def __init__(self, engine=None):
        self.it, self.engine = None, engine or NS()
    def feed(self, x): self.it = iter([x]) if isinstance(x, str) else x
    def stop(self): pass

class FakeAudio:
    output_format = {"sample_rate": 24000}
    recorder = None
    def mute_input(self, muted): pass
    def cut(self): pass
    def set_sink(self, s): pass
    def set_output_format(self, fmt): pass
    def play(self, stream, on_first_audio, on_sentence=None, on_words=None):
        for _chunk in stream.it: on_first_audio()
        return None

class FakeBackend:
    model_label = "fake"
    def stream(self, messages, params, stop_event): yield "ঠিক আছে।"
    def close(self): pass

def make_session(stream, events, **extra):
    s = VoiceSession(backend=FakeBackend(), audio=FakeAudio(), stream=stream, conversation=Conversation("SYS", 10),
                     params=GenerationParams(0.7, 0.8, 256), voice="default", voices=["default"], info={},
                     ack_timeout=0.05, **extra)
    s.attach(events.append, lambda b: None)
    return s

def wait_for(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred(): return
        time.sleep(0.01)
    pytest.fail("condition not met in time")

def test_greeting_is_the_current_reference_clip(tmp_path):
    from voicebot.bn.tts_worker import select_ref
    run = run_entry(tmp_path)
    stream = make_worker_stream(run, SETTINGS, spawn=lambda family: FakeClient())
    text, wav = stream.greeting()
    assert text == "আমি ভাত খাই।" and wav.name == "spk1.wav"
    select_ref(stream, "builtin", [BASE_CB, run])      # Chatterbox's built-in voice has no clip: no greeting
    assert stream.greeting() is None

def test_tts_ref_and_nfe_step_settings_reach_engine(tmp_path):
    run = run_entry(tmp_path); client = FakeClient()
    stream = make_worker_stream(run, SETTINGS, spawn=lambda family: client)
    models = ModelManager([BASE_CB, run], SETTINGS, recorder_factory=None, tts_factory=None)
    models.current = {"tts": run.slug}
    events = []; s = make_session(stream, events, models=models)
    assert [r["id"] for r in s.tts_refs()] == [r["id"] for r in list_refs(run, [BASE_CB, run])]
    s.handle({"type": "update_settings", "tts_ref": "builtin", "nfe_step": 24})
    wait_for(lambda: stream.tts_ref == "builtin")     # the ref is applied off the caller's thread
    assert not [e for e in events if e["type"] == "error"]
    stream.engine.synthesize("আমি ভাত খাই।")
    req = client.reqs[-1]
    assert (req["ref_wav"], req["ref_text"], req["nfe_step"]) == ("", "", 24)
    assert (s.config()["defaults"]["tts_ref"], s.config()["defaults"]["nfe_step"]) == ("builtin", 24)
    for bad in ({"tts_ref": "nope"}, {"tts_ref": ["x"]}, {"nfe_step": 100}, {"nfe_step": True}):
        events.clear(); s.handle({"type": "update_settings", **bad})
        assert [e["code"] for e in events if e["type"] == "error"] == ["bad_settings"], bad
    assert stream.nfe_step == 24 and stream.tts_ref == "builtin"
    s.close()

def test_tts_ref_download_does_not_block_handle(tmp_path, monkeypatch):
    from voicebot.bn import tts_worker
    run = run_entry(tmp_path); client = FakeClient()
    stream = make_worker_stream(run, SETTINGS, spawn=lambda family: client)
    models = ModelManager([BASE_CB, run], SETTINGS, recorder_factory=None, tts_factory=None)
    models.current = {"tts": run.slug}
    gate = threading.Event(); fetching = threading.Event()
    def slow_fetch(ref):
        fetching.set(); gate.wait(5); raise tts_worker.RefUnavailable("download failed")
    monkeypatch.setattr(tts_worker, "fetch_ref", slow_fetch)
    events = []; s = make_session(stream, events, models=models)
    rid = next(r["id"] for r in s.tts_refs() if r["id"] != "builtin")
    t0 = time.monotonic()
    s.handle({"type": "update_settings", "tts_ref": rid})
    assert time.monotonic() - t0 < 1.0            # the event loop is not held by the download
    assert fetching.wait(2) and not events
    gate.set()
    wait_for(lambda: [e for e in events if e["type"] == "error"])
    assert [e["code"] for e in events if e["type"] == "error"] == ["bad_settings"]
    s.close()

def ref_session(tmp_path):
    run = run_entry(tmp_path); client = FakeClient()
    stream = make_worker_stream(run, SETTINGS, spawn=lambda family: client)
    models = ModelManager([BASE_CB, run], SETTINGS, recorder_factory=None, tts_factory=None)
    models.current = {"tts": run.slug}
    events = []; s = make_session(stream, events, models=models)
    return s, stream, events

def test_superseded_tts_ref_download_is_dropped(tmp_path, monkeypatch):
    """A slow download for voice A finishing after a later pick B must not overwrite B."""
    from voicebot.bn import tts_worker
    s, stream, events = ref_session(tmp_path)
    ids = [r["id"] for r in s.tts_refs()]
    a, b = ids[0], "builtin"
    gate, fetching = threading.Event(), threading.Event()
    real = tts_worker.fetch_ref
    def fetch(ref):
        if tts_worker.ref_id(ref) == a:
            fetching.set(); gate.wait(5)
        return real(ref)
    monkeypatch.setattr(tts_worker, "fetch_ref", fetch)
    s.handle({"type": "update_settings", "tts_ref": a})
    assert fetching.wait(2)
    s.handle({"type": "update_settings", "tts_ref": b})
    wait_for(lambda: stream.tts_ref == b)
    gate.set()
    time.sleep(0.2)
    assert stream.tts_ref == b and s.config()["defaults"]["tts_ref"] == b
    assert not [e for e in events if e["type"] == "error"]
    s.close()

def test_set_nfe_step_waits_for_a_ref_being_applied(tmp_path):
    from voicebot.bn import tts_worker
    s, stream, events = ref_session(tmp_path)
    ref = tts_worker.resolve_ref(stream, "builtin", list(s.models.entries.values()))
    calls, inside, gate = [], threading.Event(), threading.Event()
    real = stream.engine.configure
    def configure(wav, text, seed, nfe, fast=True):
        calls.append((wav, nfe))
        if len(calls) == 1:
            inside.set(); gate.wait(5)
        return real(wav, text, seed, nfe, fast=fast)
    stream.engine.configure = configure
    t1 = threading.Thread(target=tts_worker.apply_ref, args=(stream, ref, "builtin")); t1.start()
    assert inside.wait(2)
    t2 = threading.Thread(target=tts_worker.set_nfe_step, args=(stream, 24)); t2.start()
    time.sleep(0.1)
    assert t2.is_alive() and len(calls) == 1     # waits for the ref lock
    gate.set(); t1.join(2); t2.join(2)
    assert calls[-1] == ("", 24) and (stream.tts_ref, stream.nfe_step) == ("builtin", 24)
    s.close()

def test_fetches_of_the_same_clip_are_serialized(monkeypatch):
    from voicebot.bn import tts_worker
    same = NS(builtin=False, remote=NS(repo="r", path="voices/a.wav"), wav=None)
    other = NS(builtin=False, remote=NS(repo="r", path="voices/b.wav"), wav=None)
    # Same clip: the second fetch must not start while the first one is inside fetch_ref.
    inside, release, entered = threading.Event(), threading.Event(), []
    def blocking(ref):
        entered.append(ref); inside.set(); release.wait(5); return ref
    monkeypatch.setattr(tts_worker, "fetch_ref", blocking)
    t1 = threading.Thread(target=tts_worker._fetch, args=(same,)); t1.start()
    assert inside.wait(5)
    t2 = threading.Thread(target=tts_worker._fetch, args=(same,)); t2.start()
    t2.join(0.2)
    assert t2.is_alive() and len(entered) == 1     # blocked on the clip's lock, not in fetch_ref
    release.set(); t1.join(5); t2.join(5)
    assert len(entered) == 2
    # Different clips: both must be inside fetch_ref at once (a shared lock would break the barrier).
    both = threading.Barrier(2, timeout=5)
    errors = []
    def meet(ref):
        try: both.wait()
        except threading.BrokenBarrierError as e: errors.append(e)
        return ref
    monkeypatch.setattr(tts_worker, "fetch_ref", meet)
    ts = [threading.Thread(target=tts_worker._fetch, args=(r,)) for r in (same, other)]
    for t in ts: t.start()
    for t in ts: t.join(10)
    assert not errors

def test_queued_nfe_step_after_a_switch_to_a_non_worker_tts(tmp_path, monkeypatch):
    """A command validated against a worker stream, queued behind a tts_ref download, meets a TTS switch to a model
    without a worker: nfe_step is refused with bad_settings and the rest of the command still applies."""
    from voicebot.bn import tts_worker
    s, stream, events = ref_session(tmp_path)
    gate = threading.Event(); real = tts_worker.fetch_ref
    monkeypatch.setattr(tts_worker, "fetch_ref", lambda ref: (gate.wait(5), real(ref))[1])
    s.handle({"type": "update_settings", "tts_ref": "builtin"})
    s.handle({"type": "update_settings", "nfe_step": 24, "temperature": 0.2})   # queued behind the download
    s.stream = FakeStream()                                                      # a TTS switch meanwhile
    gate.set()
    wait_for(lambda: s.params.temperature == 0.2)
    errors = [e for e in events if e["type"] == "error"]
    assert [e["code"] for e in errors] == ["bad_settings"] and "nfe_step was not applied" in errors[0]["message"]
    assert stream.nfe_step == DEFAULT_NFE_STEP
    s.close()

def test_a_failing_queued_command_reports_bad_settings(tmp_path, monkeypatch):
    from voicebot.bn import tts_worker
    s, stream, events = ref_session(tmp_path)
    gate = threading.Event(); real = tts_worker.fetch_ref
    monkeypatch.setattr(tts_worker, "fetch_ref", lambda ref: (gate.wait(5), real(ref))[1])
    s.handle({"type": "update_settings", "tts_ref": "builtin"})
    s.handle({"type": "update_settings", "diar_mode": "low_latency"})
    def broken(mode): raise RuntimeError("diarizer gone")
    monkeypatch.setattr(s, "_set_diar_mode", broken)
    gate.set()
    wait_for(lambda: [e for e in events if e["type"] == "error"])
    err = [e for e in events if e["type"] == "error"][0]
    assert err["code"] == "bad_settings" and "diar_mode" in err["message"] and "diarizer gone" in err["message"]
    s.close()

def test_close_drops_queued_settings(tmp_path, monkeypatch):
    from voicebot.bn import tts_worker
    s, stream, events = ref_session(tmp_path)
    gate = threading.Event(); real = tts_worker.fetch_ref
    monkeypatch.setattr(tts_worker, "fetch_ref", lambda ref: (gate.wait(1), real(ref))[1])
    s.handle({"type": "update_settings", "tts_ref": "builtin", "temperature": 0.2})
    s.handle({"type": "update_settings", "temperature": 0.9})
    s.close()
    gate.set()
    time.sleep(0.2)
    assert s.params.temperature == 0.7 and not s._settings_queue and not s._settings_draining

def test_failed_tts_ref_applies_nothing_else_in_the_command(tmp_path, monkeypatch):
    from voicebot.bn import tts_worker
    s, stream, events = ref_session(tmp_path)
    before = stream.tts_ref
    rid = next(r["id"] for r in s.tts_refs() if r["id"] != "builtin")
    def broken(ref): raise tts_worker.RefUnavailable("download failed")
    monkeypatch.setattr(tts_worker, "fetch_ref", broken)
    s.handle({"type": "update_settings", "tts_ref": rid, "temperature": 0.1, "nfe_step": 24})
    s.handle({"type": "update_settings", "top_p": 0.5})   # queued behind it, applied in order
    wait_for(lambda: [e for e in events if e["type"] == "error"])
    wait_for(lambda: s.params.top_p == 0.5)
    assert [e["code"] for e in events if e["type"] == "error"] == ["bad_settings"]
    assert s.params.temperature == 0.7 and stream.nfe_step == DEFAULT_NFE_STEP and stream.tts_ref == before
    assert [e for e in events if e["type"] == "config"][-1]["defaults"]["tts_ref"] == before   # the UI is told
    s.close()

def test_settings_after_a_tts_ref_keep_their_order(tmp_path, monkeypatch):
    from voicebot.bn import tts_worker
    s, stream, events = ref_session(tmp_path)
    gate = threading.Event(); real = tts_worker.fetch_ref
    monkeypatch.setattr(tts_worker, "fetch_ref", lambda ref: (gate.wait(5), real(ref))[1])
    s.handle({"type": "update_settings", "tts_ref": "builtin", "temperature": 0.3})
    s.handle({"type": "update_settings", "temperature": 0.9})
    assert s.params.temperature == 0.7      # both wait for the download
    gate.set()
    wait_for(lambda: s.params.temperature == 0.9)
    assert stream.tts_ref == "builtin"
    s.close()

def test_tts_settings_refused_without_a_worker_stream():
    events = []; s = make_session(FakeStream(), events)
    s.handle({"type": "update_settings", "nfe_step": 24})
    assert [e["code"] for e in events if e["type"] == "error"] == ["bad_settings"]
    assert s.tts_refs() == [] and s.config()["defaults"]["tts_ref"] is None
    s.close()

def test_word_align_refused_for_bangla():
    class Aligner:
        ready, loads = False, 0
        def load(self): self.loads += 1
    events, aligner = [], Aligner()
    s = make_session(FakeStream(), events, unsupported=UNSUPPORTED, word_aligner=aligner, word_align=True)
    s.handle({"type": "update_settings", "word_align": True})
    errors = [e for e in events if e["type"] == "error"]
    assert errors[-1]["code"] == "bad_settings" and errors[-1]["message"] == "word alignment does not support Bangla script"
    assert s.word_align is False and aligner.loads == 0
    s.handle({"type": "update_settings", "barge_in_mode": "words"})
    assert events[-1]["message"] == "words barge-in needs realtime STT, which is off for Bangla"
    assert s.config()["unsupported"] == {"word_align": "word alignment does not support Bangla script",
                                         "barge_in_words": "words barge-in needs realtime STT, which is off for Bangla"}
    events.clear(); s.handle({"type": "update_settings", "word_align": False, "barge_in_mode": "onset"})
    assert not [e for e in events if e["type"] == "error"] and s.barge_in_mode == "onset"
    s.close()

def test_tts_refs_endpoint():
    from fastapi.testclient import TestClient
    from voicebot.web import create_app
    refs = [{"id": "builtin", "label": "Model voice", "wav": None, "text": ""}]
    fake = NS(tts_refs=lambda: refs, close=lambda: None, config=lambda: {"unsupported": UNSUPPORTED})
    with TestClient(create_app(SETTINGS, session_factory=lambda s: fake)) as client:
        assert client.get("/api/tts/refs").json() == refs
        assert client.get("/api/config").json()["unsupported"] == UNSUPPORTED


# ---------- model switch (Review Focus 3) ----------

@pytest.mark.filterwarnings("ignore:The 'warn' function is deprecated:DeprecationWarning")  # RealtimeTTS stop()
def test_switch_stops_old_worker_and_drops_its_audio(tmp_path):
    """Switching TTS while a reply is speaking: the old worker is closed, the new one loads, and the audio the old
    worker still sends after the switch never reaches the browser."""
    gate = threading.Event()
    def old_script(client, req):
        yield ("A", PCM)
        gate.wait(5)                     # the worker is mid-sentence until it is told to quit
        yield ("A", LATE)                # a frame it had already written
        raise WorkerError("worker exited during synthesis")
    old_client = FakeClient(script=old_script)
    # like WorkerClient.close(): send quit, then wait while the worker finishes writing its sentence
    old_client.close = lambda: (FakeClient.close(old_client), gate.set(), time.sleep(0.3))
    new_client = FakeClient(family="f5")
    clients = {"chatterbox": old_client, "f5": new_client}
    run = run_entry(tmp_path, family="f5")
    models = ModelManager([BASE_CB, run], SETTINGS, recorder_factory=None,
                          tts_factory=lambda e: make_worker_stream(e, SETTINGS, spawn=clients.get))
    old = make_worker_stream(BASE_CB, SETTINGS, spawn=clients.get); models.current = {"tts": BASE_CB.slug}

    sent = []
    audio = BrowserAudio(NS(), output_format(old), play_kwargs=play_kwargs(SETTINGS)); audio.set_sink(sent.append)
    old.feed("প্রথম বাক্যটি এখানে আছে, এটি অনেক লম্বা একটি বাক্য।")
    player = threading.Thread(target=audio.play, args=(old, lambda: None), daemon=True); player.start()
    wait_for(lambda: sent)                                            # the reply is speaking

    new = models.switch_tts(run.slug, old)
    player.join(5)
    assert not player.is_alive()
    assert old_client.closed and new_client.loads == [(run.model, "cuda")] and models.current["tts"] == run.slug
    heard = b"".join(sent)
    assert PCM[:2] in heard and LATE[:2] not in heard                # nothing from the old worker after the switch
    assert old.engine.take_crash() is None                           # closing it is not a crash
    assert new.engine is not old.engine and new.tts_ref == list_refs(run, [])[0]["id"]


# ---- built-in voices (Chatterbox voices/<speaker>.pt) ---------------------------------------------------------------

def _with_voices(tmp_path, *names):
    run = run_entry(tmp_path, family="chatterbox", run="r-00000009")
    (Path(run.model) / "voices").mkdir()
    for n in names:
        (Path(run.model) / "voices" / f"{n}.pt").write_bytes(b"c")
    return run


def test_model_voices_come_first_with_kind(tmp_path):
    run = _with_voices(tmp_path, "Sonya", "spk1")
    refs = list_refs(run, [BASE_CB, run])
    assert [(r["label"], r["kind"]) for r in refs[:3]] == [
        ("Model voice · Sonya", "model"), ("Model voice · spk1", "model"), (refs[2]["label"], "clip")]
    assert refs[0]["id"].endswith("voices/Sonya.pt") or refs[0]["id"].endswith("voices\Sonya.pt")
    assert all(r["kind"] == "clip" for r in list_refs(run_entry(tmp_path, family="f5", run="r-0000000a"), []))


def test_tts_ref_names_the_model_voice_over_the_clip(tmp_path):
    from voicebot.bn.tts_worker import startup_refs
    run = _with_voices(tmp_path, "spk1")
    assert Path(startup_refs(run, "spk1")[0].wav).suffix == ".pt"


def test_f5_fast_defaults_on_and_reaches_the_worker_request(tmp_path):
    s, stream, events = ref_session(tmp_path)
    assert DEFAULT_F5_FAST is True and DEFAULT_NFE_STEP == 16
    assert stream.f5_fast is True and stream.engine._ref["fast"] is True
    assert s.config()["defaults"]["f5_fast"] is True
    s.handle({"type": "update_settings", "f5_fast": False, "nfe_step": 32})
    wait_for(lambda: stream.f5_fast is False)
    assert stream.engine._ref["fast"] is False and stream.engine._ref["nfe_step"] == 32
    assert s.config()["defaults"]["f5_fast"] is False
    assert not [e for e in events if e["type"] == "error"]
    s.close()


def test_f5_fast_must_be_a_bool(tmp_path):
    s, stream, events = ref_session(tmp_path)
    s.handle({"type": "update_settings", "f5_fast": "yes"})
    err = [e for e in events if e["type"] == "error"]
    assert err and err[0]["code"] == "bad_settings" and "f5_fast must be true or false" in err[0]["message"]
    assert stream.f5_fast is True
    s.close()


def test_queued_f5_fast_after_a_switch_to_a_non_worker_tts(tmp_path, monkeypatch):
    from voicebot.bn import tts_worker
    s, stream, events = ref_session(tmp_path)
    gate = threading.Event(); real = tts_worker.fetch_ref
    monkeypatch.setattr(tts_worker, "fetch_ref", lambda ref: (gate.wait(5), real(ref))[1])
    s.handle({"type": "update_settings", "tts_ref": "builtin"})
    s.handle({"type": "update_settings", "f5_fast": False, "temperature": 0.2})
    s.stream = FakeStream()
    gate.set()
    wait_for(lambda: s.params.temperature == 0.2)
    errors = [e for e in events if e["type"] == "error"]
    assert [e["code"] for e in errors] == ["bad_settings"] and "f5_fast was not applied" in errors[0]["message"]
    assert stream.f5_fast is True
    s.close()


def test_tts_seed_comes_from_the_environment(monkeypatch):
    from voicebot.bn.tts_worker import default_seed
    monkeypatch.delenv("TTS_SEED", raising=False)
    assert default_seed() == 0
    monkeypatch.setenv("TTS_SEED", "1")
    assert default_seed() == 1
    monkeypatch.setenv("TTS_SEED", "abc")
    assert default_seed() == 0
