import json
import threading
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from voicebot.bn import record, whisper_fixes
from voicebot.bn.record import GpuSampler, make_record_extras, turn_extras
from voicebot.latency_report import main, summarize
from voicebot.timing import SPANS

from test_session import (audio, backend, conv, events, INFO, make, recorder, sink, stream, timer,  # noqa: F401
                          wait_for)


# The shape whisper_fixes._log writes: retries is a list of dicts (one per retried window, with a kept flag).
REAL_WINDOWS = [
    {"ts": 1.0, "windows": 2, "forced_splits": 0, "retries": [
        {"window": 0, "reason": "cap", "old_tokens": 224, "new_tokens": 300, "sub_windows": 2, "kept": True},
        {"window": 1, "reason": "sparse", "old_tokens": 5, "new_tokens": 4, "sub_windows": 2, "kept": False}]},
    {"ts": 2.0, "windows": 1, "forced_splits": 0, "retries": []},
    {"ts": 3.0, "windows": 1, "forced_splits": 0, "retries": [
        {"window": 0, "reason": "cap", "old_tokens": 224, "new_tokens": 250, "sub_windows": 2, "kept": True}]},
]


class FakeStt:
    def last_turn(self):
        return {"chunks": [{"start_s": 0, "end_s": 1, "reason": "pause", "decode_ms": 90, "text": "a"}],
                "flush_wait_ms": 5, "flush_decode_ms": 40, "fallback": False, "error": None}


def fake_stream():
    t = SimpleNamespace(text="x", synth_s=0.5, audio_s=1.25, first_chunk=1.1, start=1.0, error=None)
    engine = SimpleNamespace(timings_log=[t], errors=[])
    return SimpleNamespace(engine=engine, tts_ref="r1", nfe_step=32)


def test_retries_counted_from_the_log_whisper_fixes_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(whisper_fixes, "WINDOWS_LOG", tmp_path / "stt_windows.jsonl")
    w = whisper_fixes.Window(0, 2 * 16000)
    retries = [{"window": 0, "reason": "cap", "old_tokens": 224, "new_tokens": 300, "sub_windows": 2, "kept": True},
               {"window": 1, "reason": "sparse", "old_tokens": 5, "new_tokens": 4, "sub_windows": 2, "kept": False}]
    whisper_fixes._log(np.zeros(2 * 16000, dtype=np.float32), [w], 0, [SimpleNamespace(tokens=[1])], retries, 440)
    out = turn_extras(audio_dir=tmp_path)
    assert out["stt_retries"] == 2 and len(out["stt_windows"]) == 1


def test_turn_record_has_all_bn_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(whisper_fixes, "read_windows_since", lambda ts: REAL_WINDOWS)
    gpu = GpuSampler(query=lambda: {"gpu_mem_used_mb": 100, "gpu_util_pct": 7})
    gpu.start(); gpu.stop()
    rec = SimpleNamespace(last_transcription_bytes=np.zeros(1600, dtype=np.float32))
    out = turn_extras(models=SimpleNamespace(current={"stt_final": "whisper-turbo-bn", "tts": "indicf5",
                                                          "llm": "gemma-4-e4b"}),
                      stream=fake_stream(), stt_stream=FakeStt(), recorder=rec, gpu=gpu, audio_dir=tmp_path)
    for k in ("stt_model", "tts_model", "tts_ref", "nfe_step", "stt_chunks", "stt_flush_wait_ms",
              "stt_flush_decode_ms", "stt_fallback", "stt_error", "stt_windows", "stt_retries", "stt_audio_wav",
              "tts_sentences", "whisper_max_length", "window_s", "gpu_mem_used_mb", "gpu_util_pct"):
        assert k in out, k
    assert out["stt_model"] == "whisper-turbo-bn" and out["tts_model"] == "indicf5"
    assert out["llm_model"] == "gemma-4-e4b"
    assert out["tts_ref"] == "r1" and out["nfe_step"] == 32 and out["stt_retries"] == 3   # 2 + 0 + 1 retries
    assert out["whisper_max_length"] == 880 and out["window_s"] == 10
    assert out["tts_sentences"][0]["synth_ms"] == 500 and out["gpu_mem_used_mb"] == 100


def test_turn_audio_written_as_16k_wav(tmp_path):
    path = record.write_turn_audio(np.full(16000, 0.5, dtype=np.float32), tmp_path)
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getnframes() == 16000
    assert path.startswith(str(tmp_path)) and path.endswith(".wav")
    assert record.write_turn_audio(None, tmp_path) is None


def test_gpu_sampler_without_nvidia_smi_returns_empty(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(record.subprocess, "run", missing)
    g = GpuSampler(); g.start(); g.stop()
    assert g.latest() == {}


def test_gpu_sampler_start_does_not_wait_for_nvidia_smi():
    hung, released = threading.Event(), threading.Event()
    def slow():
        hung.set(); released.wait(5); return {"gpu_mem_used_mb": 1, "gpu_util_pct": 2}
    g = GpuSampler(interval_s=0.01, query=slow)
    t0 = time.monotonic(); g.start()
    assert time.monotonic() - t0 < 0.5 and g.latest() == {}
    assert hung.wait(2)
    released.set()
    deadline = time.monotonic() + 2
    while not g.latest() and time.monotonic() < deadline:
        time.sleep(0.01)
    g.stop()
    assert g.latest() == {"gpu_mem_used_mb": 1, "gpu_util_pct": 2}


def test_failed_session_build_stops_the_sampler_and_cleans_up():
    from voicebot.web import start_with_sampler
    g = GpuSampler(interval_s=0.01, query=lambda: {})
    cleaned = []
    def build(): raise RuntimeError("VoiceSession failed")
    with pytest.raises(RuntimeError, match="VoiceSession failed"):
        start_with_sampler(g, build, lambda: cleaned.append(True))
    assert g._thread is None and cleaned == [True]
    ok = GpuSampler(interval_s=0.01, query=lambda: {})
    assert start_with_sampler(ok, lambda: "session", lambda: cleaned.append(False)) == "session"
    assert ok._thread is not None and cleaned == [True]
    ok.stop()


def test_session_close_stops_everything_including_the_live_tts_stream():
    from voicebot.web import make_close
    calls = []
    class Closer:
        def __init__(self, name): self.name = name
        def shutdown(self): calls.append(self.name)
        close = shutdown
    session = SimpleNamespace(close=lambda: calls.append("session"), audio=SimpleNamespace(recorder=Closer("old-rec")),
                              stream=Closer("old-tts"))
    gpu = SimpleNamespace(stop=lambda: calls.append("gpu"))
    close = make_close(session, gpu, Closer("backend"), rag=Closer("rag"), stt_stream=Closer("stt_stream"))
    session.audio.recorder, session.stream = Closer("recorder"), Closer("tts")   # a model switch replaced both
    close()
    assert calls == ["gpu", "session", "stt_stream", "rag", "tts", "recorder", "backend"]


def test_hanging_tts_shutdown_does_not_block_the_rest():
    from voicebot.web import shutdown_resources
    calls = []
    class Hang:
        def shutdown(self): calls.append("tts"); threading.Event().wait()
    rec = SimpleNamespace(shutdown=lambda: calls.append("recorder"))
    t0 = time.monotonic()
    shutdown_resources(lambda: None, rec, SimpleNamespace(close=lambda: calls.append("backend")), stream=Hang(),
                       recorder_timeout=0.2)
    assert calls == ["tts", "recorder", "backend"] and time.monotonic() - t0 < 2


def test_latency_report_groups_by_stt_model_and_tts_model(tmp_path, capsys):
    mk = lambda stt, tts, p: {"stt_model": stt, "tts_model": tts, "source": "voice", "interrupted": False,
                              "stt_chunks": [], "spans": {"perceived_ms": p}}
    rows = summarize([mk("w", "f5", 1000), mk("w", "f5", 1200), mk("w", "cb", 900)], ("stt_model", "tts_model"))
    assert {(r["group"]["tts_model"], r["n"]) for r in rows} == {("f5", 2), ("cb", 1)}
    p = tmp_path / "t.jsonl"; p.write_text(json.dumps(mk("w", "f5", 1000)) + "\n")
    main([str(p), "--by", "stt_model,tts_model"])
    assert "f5" in capsys.readouterr().out


# ---------- the session merge (drives VoiceSession._finish_metrics through a typed turn) ----------

def timing(start, text="t"):
    return SimpleNamespace(text=text, start=start, first_chunk=start + 0.1, end=start + 1, synth_s=0.5, audio_s=1.0, error=None)


@pytest.fixture
def bn(stream):
    stream.engine.timings_log, stream.engine.errors = [], []
    stream.tts_ref, stream.nfe_step = "r1", 32
    return make_record_extras(models=SimpleNamespace(current={"stt_final": "whisper-turbo-bn", "tts": "indicf5"}),
                              get_stream=lambda: stream, get_recorder=lambda: None, stt_stream=FakeStt(), gpu=None)


def run_typed(session, events, text="hi"):
    n = sum(1 for e in events if e["type"] == "status" and e["state"] == "idle")
    session.handle({"type": "send_text", "text": text})
    wait_for(lambda: sum(1 for e in events if e["type"] == "status" and e["state"] == "idle") > n)


def test_session_record_has_reference_spans_and_bn_fields(make, bn, sink, events):
    s = make(record_extras=bn)
    run_typed(s, events)
    rec = sink[0]
    assert set(rec["spans"]) >= set(SPANS) and rec["spans"]["total_ms"] >= 0   # the reference's span names intact
    assert rec["stt_model"] == "whisper-turbo-bn" and rec["tts_model"] == "indicf5"
    assert rec["tts_ref"] == "r1" and rec["nfe_step"] == 32 and rec["stt_chunks"][0]["decode_ms"] == 90
    assert rec["transcript"] == "hi" and rec["voice"] == "af_heart"


def test_session_record_survives_failing_extras(make, sink, events):
    def boom(*a):
        raise RuntimeError("extras")
    s = make(record_extras=boom)
    run_typed(s, events)
    assert len(sink) == 1 and sink[0]["transcript"] == "hi" and "total_ms" in sink[0]["spans"]


def test_extras_cannot_overwrite_session_fields(make, sink, events):
    s = make(record_extras=lambda *a: {"spans": {}, "reply": "X", "voice": "X", "transcript": "X", "stt_model": "live",
                                       "new_field": 1})
    run_typed(s, events)
    rec = sink[0]
    assert rec["reply"] != "X" and rec["voice"] == "af_heart" and rec["transcript"] == "hi" and rec["spans"] != {}
    assert rec["stt_model"] == "live" and rec["new_field"] == 1   # the one intended override, and new keys


def test_llm_error_turn_timings_do_not_reach_next_record(make, bn, backend, stream, sink, events):
    from voicebot.llm.base import LLMError
    s = make(record_extras=bn)
    backend.error = LLMError("down")
    stream.engine.timings_log.append(timing(time.perf_counter(), "failed turn"))
    run_typed(s, events)
    assert sink == [] and stream.engine.timings_log == []        # drained though no record was written
    backend.error = None
    stream.engine.timings_log.append(timing(time.perf_counter() + 5, "good turn"))
    run_typed(s, events)
    assert [x["text"] for x in sink[0]["tts_sentences"]] == ["good turn"]


def test_late_sentence_of_barged_in_turn_is_dropped(make, bn, stream, sink, events):
    s = make(record_extras=bn)
    # Turn 1 was cut: its in-flight synthesis finished after its drain and logged a sentence that started before
    # turn 2 began. It must not appear in turn 2's record.
    stream.engine.timings_log.append(timing(time.perf_counter() - 5, "late from previous turn"))
    stream.engine.timings_log.append(timing(time.perf_counter() + 5, "this turn"))
    run_typed(s, events)
    assert [x["text"] for x in sink[0]["tts_sentences"]] == ["this turn"]


def test_windows_bounded_by_utterance_start_for_voice_turns(make, monkeypatch, sink, events):
    seen = []
    s = make(record_extras=lambda stt, turn: seen.append((stt, turn)) or {})
    run_typed(s, events)
    assert seen[0][0] == seen[0][1]                       # typed turn: no earlier utterance
    s.on_recording_start()
    rec_wall = s._rec_wall
    time.sleep(0.05)
    s._run_turn("spoken", source="voice")
    assert seen[1][0] == rec_wall and seen[1][1] > rec_wall
