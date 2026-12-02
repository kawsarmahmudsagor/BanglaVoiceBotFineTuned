import json
import wave
from types import SimpleNamespace

import numpy as np

from voicebot.bn import record, whisper_fixes
from voicebot.bn.record import GpuSampler, turn_extras
from voicebot.latency_report import main, summarize
from voicebot.timing import SPANS


class FakeStt:
    def last_turn(self):
        return {"chunks": [{"start_s": 0, "end_s": 1, "reason": "pause", "decode_ms": 90, "text": "a"}],
                "flush_wait_ms": 5, "flush_decode_ms": 40, "fallback": False, "error": None}


def fake_stream():
    t = SimpleNamespace(text="x", synth_s=0.5, audio_s=1.25, first_chunk=1.1, start=1.0, error=None)
    engine = SimpleNamespace(timings_log=[t], errors=[])
    return SimpleNamespace(engine=engine, tts_ref="r1", nfe_step=32)


def test_turn_record_has_all_bn_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(whisper_fixes, "read_windows_since", lambda ts: [{"retries": 1}, {"retries": 2}])
    gpu = GpuSampler(query=lambda: {"gpu_mem_used_mb": 100, "gpu_util_pct": 7})
    gpu.start(); gpu.stop()
    rec = SimpleNamespace(last_transcription_bytes=np.zeros(1600, dtype=np.float32))
    out = turn_extras(models=SimpleNamespace(current={"stt_final": "whisper-turbo-bn", "tts": "indicf5"}),
                      stream=fake_stream(), stt_stream=FakeStt(), recorder=rec, gpu=gpu, audio_dir=tmp_path)
    for k in ("stt_model", "tts_model", "tts_ref", "nfe_step", "stt_chunks", "stt_flush_wait_ms",
              "stt_flush_decode_ms", "stt_fallback", "stt_error", "stt_windows", "stt_retries", "stt_audio_wav",
              "tts_sentences", "whisper_max_length", "window_s", "gpu_mem_used_mb", "gpu_util_pct"):
        assert k in out, k
    assert out["stt_model"] == "whisper-turbo-bn" and out["tts_model"] == "indicf5"
    assert out["tts_ref"] == "r1" and out["nfe_step"] == 32 and out["stt_retries"] == 3
    assert out["whisper_max_length"] == 880 and out["window_s"] == 10
    assert out["tts_sentences"][0]["synth_ms"] == 500 and out["gpu_mem_used_mb"] == 100


def test_stt_ms_spans_unchanged_names():
    # The reference's span names are untouched by this module: extras never carry a "spans" key.
    out = turn_extras(audio_dir=None)
    assert "spans" not in out and not set(out) & set(SPANS)
    assert "stt_ms" in SPANS and "perceived_ms" in SPANS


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


def test_latency_report_groups_by_stt_model_and_tts_model(tmp_path, capsys):
    mk = lambda stt, tts, p: {"stt_model": stt, "tts_model": tts, "source": "voice", "interrupted": False,
                              "stt_chunks": [], "spans": {"perceived_ms": p}}
    rows = summarize([mk("w", "f5", 1000), mk("w", "f5", 1200), mk("w", "cb", 900)], ("stt_model", "tts_model"))
    assert {(r["group"]["tts_model"], r["n"]) for r in rows} == {("f5", 2), ("cb", 1)}
    p = tmp_path / "t.jsonl"; p.write_text(json.dumps(mk("w", "f5", 1000)) + "\n")
    main([str(p), "--by", "stt_model,tts_model"])
    assert "f5" in capsys.readouterr().out
