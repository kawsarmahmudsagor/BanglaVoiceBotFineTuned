"""P7 streaming decode (voicebot.bn.stream). No models: a fake VAD and a fake recorder whose "decoder" reads words
back from the audio. Each word is WORD_S of a constant level that names it, followed by a short gap."""
import threading
import time
import wave

import numpy as np
import pytest

from voicebot.bn import stream as stream_mod
from voicebot.bn.stream import StreamingTranscriber

# Session fixtures and fakes for the hook tests (pytest's rootdir import mode puts tests/ on sys.path).
from test_session import (FakeDiarizer, audio, backend, conv, diar, diar_session, events, make,  # noqa: F401
                          recorder, sink, stream, timer, turn_on, voice_turn, wait_for)

SR = 16000
WORD_S, GAP_S = 0.4, 0.04


def level(k: int) -> float:
    return 0.05 + 0.01 * k


def words(ks) -> np.ndarray:
    out = []
    for k in ks:
        w = np.full(int(WORD_S * SR), level(k), dtype=np.float32)
        w[::2] *= -1
        out += [w, np.zeros(int(GAP_S * SR), dtype=np.float32)]
    return np.concatenate(out)


def silence(s: float) -> np.ndarray:
    return np.zeros(int(s * SR), dtype=np.float32)


def pcm_roundtrip(a: np.ndarray) -> np.ndarray:
    return (a * 32768).astype(np.int16).astype(np.float32) / 32768.0


def decode(clip: np.ndarray) -> str:
    """Words whose run in the clip is at least half a word long (a word cut at a chunk edge may come out or not)."""
    a = np.abs(np.asarray(clip, dtype=np.float32))
    ks = np.where(a > 0.01, np.round((a - 0.05) / 0.01), -1).astype(int)
    if not len(ks):
        return ""
    edges = np.flatnonzero(np.diff(ks)) + 1
    starts, ends = np.r_[0, edges], np.r_[edges, len(ks)]
    return " ".join(f"w{ks[s]}" for s, e in zip(starts, ends) if ks[s] >= 0 and e - s >= WORD_S * SR / 2)


def fake_vad(audio: np.ndarray, pause_s: float) -> list[tuple[int, int]]:
    """Silero-like: speech regions padded by 100 ms; gaps shorter than pause_s do not end a region, and a region
    whose trailing silence is shorter than pause_s runs to the end of the audio."""
    f = SR // 100
    n = len(audio) // f
    if n == 0:
        return []
    voiced = np.r_[False, np.abs(audio[: n * f]).reshape(n, f).max(axis=1) > 0.01, False].astype(int)
    d = np.diff(voiced)
    runs = [[s * f, e * f] for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]
    merged = []
    for s, e in runs:
        if merged and s - merged[-1][1] < pause_s * SR:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    pad = SR // 10
    out = [(max(0, s - pad), min(len(audio), e + pad)) for s, e in merged]
    if merged and len(audio) - merged[-1][1] < pause_s * SR:
        out[-1] = (out[-1][0], len(audio))
    return out


class Rec:
    """The RealtimeSTT recorder surface StreamingTranscriber uses. pos is how much of the turn is recorded."""

    def __init__(self, audio: np.ndarray):
        self.set_turn(audio)
        self.is_recording = False
        self.is_shut_down = False
        self.interrupt_stop_event = threading.Event()
        self.was_interrupted = threading.Event()
        self.cond = threading.Condition()
        self.calls = 0
        self.decoded: list[int] = []      # clip length of every perform_final_transcription call
        self.transcribed = 0              # whole-turn transcribe() calls
        self.canned: list[str] = []       # texts returned instead of decoding, in order
        self.fail_while_recording = False
        self.failed = threading.Event()
        self.block: threading.Event | None = None   # a chunk decode waits on it
        self.blocked = threading.Event()
        self.on_transcription_start = None

    def set_turn(self, audio):
        self.full, self.pos, self.audio = pcm_roundtrip(audio), 0, None

    @property
    def whole_turn_text(self) -> str:
        return decode(self.full)

    def frames(self):
        with self.cond:
            self.calls += 1
            self.cond.notify_all()
            return ((self.full[: self.pos] * 32768).astype(np.int16).tobytes(),)

    def record(self, until_s: float, sync: bool = True):
        """Record up to until_s in 200 ms steps; with sync, each step waits until the streamer has looked at it."""
        self.is_recording = True
        end = min(len(self.full), int(until_s * SR))
        while self.pos < end:
            with self.cond:
                self.pos = min(end, self.pos + SR // 5)
                c0 = self.calls
                if sync:
                    assert self.cond.wait_for(lambda: self.calls >= c0 + 2, timeout=5), "streamer stalled"

    def stop(self):
        self.record(len(self.full) / SR)
        self.is_recording = False

    def wait_audio(self):
        self.audio = self.full[: self.pos].copy()

    def perform_final_transcription(self, audio_bytes=None, use_prompt=True):
        clip = self.audio if audio_bytes is None else audio_bytes
        if self.fail_while_recording and self.is_recording:
            self.failed.set()
            raise RuntimeError("decoder busy")
        if self.block is not None:
            self.blocked.set()
            self.block.wait(5)
        self.decoded.append(len(clip))
        return self.canned.pop(0) if self.canned else decode(clip)

    def transcribe(self):
        self.transcribed += 1
        return self.perform_final_transcription(self.audio)


@pytest.fixture(autouse=True)
def fast_poll(monkeypatch):
    monkeypatch.setattr(stream_mod, "POLL_S", 0.0005)


def streamer(silence_s=0.6, vad=fake_vad):
    return StreamingTranscriber(silence_s, vad=vad, frames=lambda rec: rec.frames())


def run_turn(t, rec, sync=True):
    t.on_recording_start(rec)
    rec.record(len(rec.full) / SR, sync=sync)
    rec.is_recording = False
    return t.text(rec)


def test_chunk_committed_at_pause_after_min_chunk():
    rec = Rec(np.concatenate([words(range(5)), silence(0.4), words(range(5, 8)), silence(0.7)]))
    t = streamer()
    assert run_turn(t, rec) == "w0 w1 w2 w3 w4 w5 w6 w7"
    chunks = t.last_turn()["chunks"]
    assert chunks[0]["reason"] == "pause"
    assert 2.2 <= chunks[0]["end_s"] <= 2.6          # inside the pause after 2.2 s of words
    assert chunks[0]["text"] == "w0 w1 w2 w3 w4"


def test_no_chunk_before_1_5s():
    rec = Rec(np.concatenate([words(range(3)), silence(0.7)]))   # 1.32 s of speech, then the turn-end silence
    t = streamer()
    assert run_turn(t, rec) == "w0 w1 w2"
    assert [c["reason"] for c in t.last_turn()["chunks"]] == ["flush"]


def test_forced_chunk_after_10s_without_pause():
    rec = Rec(np.concatenate([words(range(30)), silence(0.7)]))   # 13.2 s without a pause
    t = streamer()
    assert run_turn(t, rec) == " ".join(f"w{k}" for k in range(30))
    c = t.last_turn()["chunks"]
    assert c[0]["reason"] == "forced" and 8.0 <= c[0]["end_s"] <= 10.0
    assert c[1]["start_s"] == pytest.approx(c[0]["end_s"] - 1.0, abs=0.011)


def test_pause_capped_at_75_percent_of_silence():
    assert StreamingTranscriber(silence_s=0.3).pause_s == pytest.approx(0.225)
    assert StreamingTranscriber(silence_s=0.6).pause_s == pytest.approx(0.3)


def test_text_flushes_only_the_rest():
    rec = Rec(np.concatenate([words(range(5)), silence(0.4), words(range(5, 8)), silence(0.2)]))
    t = streamer()
    assert run_turn(t, rec) == "w0 w1 w2 w3 w4 w5 w6 w7"
    first, rest = t.last_turn()["chunks"]
    assert rest["reason"] == "flush" and rec.transcribed == 0 and len(rec.decoded) == 2
    assert abs(rec.decoded[1] - (len(rec.audio) - first["end_s"] * SR)) <= 100


def test_last_turn_audio_is_the_whole_turn_and_the_wav_holds_it(tmp_path):
    from voicebot.bn.record import turn_extras
    rec = Rec(np.concatenate([words(range(5)), silence(0.4), words(range(5, 8)), silence(0.2)]))
    t = streamer()
    run_turn(t, rec)
    assert len(t.last_turn()["chunks"]) >= 2
    assert len(t.last_turn_audio()) == len(rec.audio)
    rec.last_transcription_bytes = rec.full[-3000:]   # RealtimeSTT keeps only the slice it decoded last
    out = turn_extras(stt_stream=t, recorder=rec, audio_dir=tmp_path)
    with wave.open(out["stt_audio_wav"]) as w:
        assert w.getnframes() == len(rec.audio)
    # taken once: a later record without a new decode (a typed turn) writes no WAV, not this turn's audio
    assert t.last_turn_audio() is None
    assert turn_extras(stt_stream=t, recorder=rec, audio_dir=tmp_path)["stt_audio_wav"] is None


def test_flush_skipped_when_rest_has_no_speech():
    rec = Rec(np.concatenate([words(range(5)), silence(0.8)]))
    t = streamer()
    assert run_turn(t, rec) == "w0 w1 w2 w3 w4"
    lt = t.last_turn()
    assert [c["reason"] for c in lt["chunks"]] == ["pause"] and len(rec.decoded) == 1
    assert lt["fallback"] is False and lt["error"] is None


def test_chunk_periods_stripped_except_last():
    rec = Rec(np.concatenate([words(range(5)), silence(0.5), words(range(5, 8)), silence(0.2)]))
    rec.canned = ["এক.", "দুই."]
    t = streamer()
    assert run_turn(t, rec) == "এক দুই."


def test_chunk_dandas_stripped_except_last_and_a_question_mark_kept():
    rec = Rec(np.concatenate([words(range(5)), silence(0.5), words(range(5, 8)), silence(0.2)]))
    rec.canned = ["এক।", "দুই।"]   # the small CPU model ends every chunk with a mark
    assert run_turn(streamer(), rec) == "এক দুই।"
    rec = Rec(np.concatenate([words(range(5)), silence(0.5), words(range(5, 8)), silence(0.2)]))
    rec.canned = ["এক?", "দুই।"]
    assert run_turn(streamer(), rec) == "এক? দুই।"


def test_failed_chunk_redecoded_in_flush():
    rec = Rec(np.concatenate([words(range(5)), silence(0.5), words(range(5, 8)), silence(0.2)]))
    rec.fail_while_recording = True
    t = streamer()
    t.on_recording_start(rec)
    rec.record(10, sync=False)
    assert rec.failed.wait(5)                      # the pause chunk's decode failed while recording
    rec.is_recording = False
    assert t.text(rec) == "w0 w1 w2 w3 w4 w5 w6 w7"
    lt = t.last_turn()
    assert [(c["reason"], c["start_s"]) for c in lt["chunks"]] == [("flush", 0.0)]
    assert lt["fallback"] is False and "decoder busy" in lt["error"]


def test_streamer_failure_falls_back_to_whole_turn():
    def broken_vad(audio, pause_s):
        raise RuntimeError("vad died")

    rec = Rec(np.concatenate([words(range(5)), silence(0.5), words(range(5, 8)), silence(0.2)]))
    t = streamer(vad=broken_vad)
    assert run_turn(t, rec, sync=False) == rec.whole_turn_text
    assert t.last_turn()["fallback"] is True and "vad died" in t.last_turn()["error"]


def test_no_recording_start_decodes_the_whole_turn():
    rec = Rec(np.concatenate([words(range(5)), silence(0.7)]))
    t = streamer()
    rec.record(10, sync=False)
    rec.is_recording = False
    assert t.text(rec) == "w0 w1 w2 w3 w4" and rec.transcribed == 1 and t.last_turn()["fallback"] is True


def test_long_turn_chunks_join_without_loss_or_duplicates():
    # 22 s: 13 words, pause, 9 words, pause, 25 words without a pause (forced cut), then the turn-end silence.
    a, b, c = range(0, 13), range(13, 22), range(22, 47)
    rec = Rec(np.concatenate([words(a), silence(0.5), words(b), silence(0.5), words(c), silence(0.7)]))
    t = streamer()
    assert run_turn(t, rec) == " ".join(f"w{k}" for k in range(47))
    reasons = [ch["reason"] for ch in t.last_turn()["chunks"]]
    assert reasons.count("pause") >= 2 and reasons.count("forced") == 1, reasons


def test_new_recording_resets_streamer_state():
    rec = Rec(np.concatenate([words(range(5)), silence(0.5), words(range(5, 7))]))
    t = streamer()
    rec.block = threading.Event()
    t.on_recording_start(rec)
    rec.record(2.6, sync=False)
    assert rec.blocked.wait(5)                     # the first chunk's decode is in flight
    rec.set_turn(np.concatenate([words(range(20, 25)), silence(0.7)]))   # barge-in: a new utterance
    t.on_recording_start(rec)
    rec.block.set()                                # the stale decode finishes late
    rec.block = None
    rec.record(10)
    rec.is_recording = False
    assert t.text(rec) == "w20 w21 w22 w23 w24"
    assert t.last_turn()["fallback"] is False      # streamed from the new state, not rescued by a whole decode
    assert all(c["start_s"] >= 0 and "w0" not in c["text"] for c in t.last_turn()["chunks"])


def test_audio_of_another_recording_is_decoded_whole():
    rec = Rec(np.concatenate([words(range(5)), silence(0.5), words(range(5, 7)), silence(0.7)]))
    t = streamer()
    t.on_recording_start(rec)
    rec.stop()
    rec.full = pcm_roundtrip(np.concatenate([words(range(30, 37)), silence(0.7)]))   # e.g. a queued recording
    rec.pos = len(rec.full)
    assert t.text(rec) == " ".join(f"w{k}" for k in range(30, 37))
    assert t.last_turn()["fallback"] is True


def test_interrupt_returns_empty():
    rec = Rec(np.concatenate([words(range(5)), silence(0.7)]))
    t = streamer()
    t.on_recording_start(rec)
    rec.stop()
    rec.wait_audio = lambda: rec.interrupt_stop_event.set()
    assert t.text(rec) == "" and rec.was_interrupted.is_set()


def test_discard_drops_chunks():
    rec = Rec(np.concatenate([words(range(5)), silence(0.5), words(range(5, 8)), silence(0.7)]))
    t = streamer()
    run_turn(t, rec)
    assert t.last_turn()["chunks"]
    t.discard()
    assert t.last_turn()["chunks"] == []


def two_word_turns():
    return np.concatenate([words(range(5)), silence(0.5), words(range(5, 8)), silence(0.7)])


def test_aborted_transcription_leaves_no_stale_record():
    rec = Rec(two_word_turns())
    t = streamer()
    run_turn(t, rec)
    assert t.last_turn()["chunks"]
    rec.set_turn(two_word_turns())
    rec.on_transcription_start = lambda audio: True          # a truthy return aborts the transcription
    assert run_turn(t, rec) == ""
    lt = t.last_turn()
    assert lt["chunks"] == [] and lt["fallback"] is False and lt["error"] == "aborted"


def test_interrupt_after_flush_leaves_no_stale_record():
    rec = Rec(two_word_turns())
    t = streamer()
    run_turn(t, rec)
    rec.set_turn(two_word_turns())
    rec.on_transcription_start = lambda audio: rec.interrupt_stop_event.set()   # abort() lands during the flush
    assert run_turn(t, rec) == "" and rec.was_interrupted.is_set()
    lt = t.last_turn()
    assert lt["chunks"] == [] and lt["error"] == "interrupted"


def test_last_turn_returns_a_copy():
    rec = Rec(two_word_turns())
    t = streamer()
    run_turn(t, rec)
    t.last_turn()["chunks"][0]["text"] = "changed"
    t.last_turn()["chunks"].clear()
    assert t.last_turn()["chunks"][0]["text"] == "w0 w1 w2 w3 w4"


def test_discard_also_drops_the_turn_audio():
    rec = Rec(two_word_turns())
    t = streamer()
    run_turn(t, rec)
    assert t.last_turn_audio() is not None
    t.discard()
    assert t.last_turn_audio() is None and t.take_turn_audio() is None


def test_interrupt_before_a_turn_resets_the_last_turn():
    rec = Rec(two_word_turns())
    t = streamer()
    run_turn(t, rec)
    assert t.last_turn()["chunks"] and t.last_turn_audio() is not None
    rec.set_turn(two_word_turns())
    rec.wait_audio = lambda: rec.interrupt_stop_event.set()   # Mic off / shutdown while waiting for the next turn
    assert t.text(rec) == ""
    lt = t.last_turn()
    assert lt["chunks"] == [] and lt["error"] == "interrupted" and t.last_turn_audio() is None


def test_interrupt_before_a_turn_stops_its_poll_thread():
    rec = Rec(two_word_turns())
    t = streamer()
    t.on_recording_start(rec)   # a recording that is then aborted (Mic off)
    poll = t._turn._thread
    rec.wait_audio = lambda: rec.interrupt_stop_event.set()
    assert t.text(rec) == ""
    poll.join(2)
    assert not poll.is_alive() and t._turn is None and t._prev is None


def test_typed_turn_record_has_no_stt_fields_of_the_previous_voice_turn(tmp_path):
    from voicebot.bn.record import turn_extras
    rec = Rec(two_word_turns())
    t = streamer()
    run_turn(t, rec)
    voice = turn_extras(stt_stream=t, recorder=rec, audio_dir=tmp_path)
    assert voice["stt_chunks"] and voice["stt_fallback"] is False and voice["stt_audio_wav"]
    typed = turn_extras(stt_stream=t, recorder=rec, audio_dir=tmp_path)   # no decode since
    assert typed["stt_chunks"] == [] and typed["stt_fallback"] is None and typed["stt_error"] is None
    assert typed["stt_flush_decode_ms"] is None and typed["stt_audio_wav"] is None


def test_a_voice_turn_without_a_record_leaves_nothing_for_the_next_one(tmp_path):
    from types import SimpleNamespace
    from voicebot.bn.record import make_record_extras, turn_extras
    rec = Rec(two_word_turns())
    t = streamer()
    run_turn(t, rec)   # e.g. the LLM failed: the session calls record_extras.discard()
    extras = make_record_extras(models=None, get_stream=lambda: SimpleNamespace(), get_recorder=lambda: rec,
                                stt_stream=t, gpu=None, audio_dir=tmp_path)
    extras.discard()
    out = turn_extras(stt_stream=t, recorder=rec, audio_dir=tmp_path)
    assert out["stt_chunks"] == [] and out["stt_audio_wav"] is None
    run_turn(t, rec)   # the next voice turn records normally
    assert turn_extras(stt_stream=t, recorder=rec, audio_dir=tmp_path)["stt_audio_wav"]


def test_typed_turn_makes_the_session_forget_the_voice_turn(make, events):
    class Forgetful(FakeStt):
        forgets = 0
        def forget(self):
            self.forgets += 1
    fs = Forgetful()
    s = make(stt_stream=fs)
    s.handle({"type": "send_text", "text": "hello"})
    assert fs.forgets == 1
    s.close()


def test_fallback_turn_audio_is_the_whole_turn():
    rec = Rec(np.concatenate([words(range(5)), silence(0.7)]))
    t = streamer()
    rec.record(10, sync=False)
    rec.is_recording = False
    t.text(rec)   # no on_recording_start: decoded whole
    assert len(t.last_turn_audio()) == len(rec.audio)


def test_next_recording_starting_before_text_keeps_the_streamed_turn():
    """on_recording_start of the next utterance fires between wait_audio() returning and text() taking its turn:
    the previous turn (whose chunks match the audio) is still used, and the new recording keeps streaming."""
    first = two_word_turns()
    rec = Rec(first)
    t = streamer()
    t.on_recording_start(rec)
    rec.record(len(rec.full) / SR)
    rec.is_recording = False
    real_wait = rec.wait_audio

    def wait_then_next_recording_starts():
        real_wait()
        t.on_recording_start(rec)   # RealtimeSTT's thread: the next utterance begins
    rec.wait_audio = wait_then_next_recording_starts
    assert t.text(rec) == "w0 w1 w2 w3 w4 w5 w6 w7"
    lt = t.last_turn()
    assert lt["fallback"] is False and lt["chunks"][0]["reason"] == "pause"
    assert len(rec.decoded) == 2   # the first chunk and the flush, no whole re-decode
    rec.wait_audio = real_wait
    rec.set_turn(np.concatenate([words(range(20, 25)), silence(0.4), words(range(25, 28)), silence(0.7)]))
    rec.record(len(rec.full) / SR)   # the new recording, streamed by the turn started above
    rec.is_recording = False
    assert t.text(rec) == "w20 w21 w22 w23 w24 w25 w26 w27"
    lt = t.last_turn()
    assert lt["fallback"] is False and lt["chunks"][0]["reason"] == "pause"


def test_close_stops_the_idle_poll_thread():
    rec = Rec(two_word_turns())
    t = streamer()
    t.on_recording_start(rec)   # Mic on: the poll thread runs even while nothing is recorded
    poll = t._turn._thread
    time.sleep(0.05)
    assert poll.is_alive()
    t.close()
    assert not poll.is_alive()
    t.close()   # idempotent


def test_session_close_and_mic_off_close_the_transcriber(make, events, recorder):
    class Closable(FakeStt):
        def __init__(self):
            super().__init__()
            self.closes = []

        def close(self, join_timeout=2.0):
            self.closes.append(join_timeout)
    fs = Closable()
    s = make(stt_stream=fs)
    s.handle({"type": "start_listening"})
    wait_for(lambda: recorder.waiting)
    s.handle({"type": "stop_listening"})
    assert fs.closes == [0]          # Mic off: no wait on the event loop
    s.close()
    assert fs.closes[-1] == 2.0


# ---------- session hooks ----------

class FakeStt:
    def __init__(self):
        self.starts, self.texts, self.discards = [], 0, 0

    def on_recording_start(self, recorder):
        self.starts.append(recorder)

    def text(self, recorder):
        self.texts += 1
        return recorder.text()

    def discard(self):
        self.discards += 1


def test_session_uses_the_streaming_transcriber(make, events, recorder):
    fs = FakeStt()
    s = make(stt_stream=fs)
    s.handle({"type": "start_listening"})
    wait_for(lambda: recorder.waiting)
    ev = voice_turn(s, recorder, events, "Hello there")
    assert ev["text"] == "Hello there" and fs.starts == [recorder] and fs.texts >= 1 and fs.discards == 0


def test_session_discards_a_rejected_speakers_turn(make, diar, events, recorder):
    diar.pos = diar.cov = 16000
    diar.speaker = 1
    fs = FakeStt()
    s = diar_session(make, diar, stt_stream=fs)
    turn_on(s, events)
    s.handle({"type": "start_listening"})
    wait_for(lambda: recorder.waiting)
    voice_turn(s, recorder, events, "Not you")
    wait_for(lambda: fs.discards == 1)
