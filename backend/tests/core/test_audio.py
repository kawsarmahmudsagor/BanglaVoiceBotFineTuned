import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("soxr")

from app.core.backend_kit.audio import duration_s, load_audio, write_wav  # noqa: E402


def test_load_audio_resamples_and_downmixes(tmp_path):
    p = tmp_path / "a.wav"
    sr = 44100
    t = np.arange(sr) / sr
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 220 * t)], axis=1).astype("float32")
    sf.write(p, stereo, sr)
    a = load_audio(p, 16000)
    assert a.dtype == np.float32 and a.ndim == 1
    assert abs(len(a) - 16000) <= 2
    assert duration_s(p) == pytest.approx(1.0, abs=0.01)


def test_unreadable_without_ffmpeg_raises_soundfile_error(tmp_path, monkeypatch):
    from app.core.backend_kit import audio

    p = tmp_path / "x.m4a"
    p.write_bytes(b"not audio")
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    with pytest.raises(sf.LibsndfileError):
        load_audio(p, 16000)


def test_unreadable_falls_back_to_ffmpeg(tmp_path, monkeypatch):
    from app.core.backend_kit import audio

    p = tmp_path / "x.m4a"
    p.write_bytes(b"not audio")
    pcm = np.linspace(-0.5, 0.5, 800, dtype=np.float32)
    seen = {}

    class Proc:
        returncode, stdout, stderr = 0, pcm.tobytes(), b""

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return Proc()

    monkeypatch.setattr(audio.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(audio.subprocess, "run", fake_run)
    y = load_audio(p, 16000)
    assert np.allclose(y, pcm) and y.dtype == np.float32
    assert seen["cmd"][seen["cmd"].index("-ar") + 1] == "16000" and "-ac" in seen["cmd"]


def test_ffmpeg_failure_raises_decode_error(tmp_path, monkeypatch):
    from app.core.backend_kit import audio

    p = tmp_path / "x.m4a"
    p.write_bytes(b"not audio")

    class Proc:
        returncode, stdout, stderr = 1, b"", b"x.m4a: Invalid data found when processing input\n"

    monkeypatch.setattr(audio.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(audio.subprocess, "run", lambda cmd, **kw: Proc())
    with pytest.raises(audio.FfmpegDecodeError, match="Invalid data"):
        load_audio(p, 16000)


def test_write_wav_roundtrip(tmp_path):
    p = tmp_path / "sub" / "b.wav"
    x = (0.5 * np.sin(np.linspace(0, 100, 16000))).astype("float32")
    write_wav(p, x, 16000)
    assert sf.info(p).subtype == "PCM_16"
    y = load_audio(p, 16000)
    assert len(y) == 16000 and np.allclose(x, y, atol=1e-3)


def test_trailing_silence_s():
    from app.core.backend_kit.audio import trailing_silence_s

    sr = 24000
    tone = (0.5 * np.sin(np.arange(sr) * 2 * np.pi * 220 / sr)).astype(np.float32)
    quiet = np.full(int(0.4 * sr), 1e-4, dtype=np.float32)  # -80 dBFS: silence next to a -9 dB tone
    assert abs(trailing_silence_s(np.concatenate([tone, quiet]), sr) - 0.4) < 0.011
    assert trailing_silence_s(tone, sr) == 0.0
    assert trailing_silence_s(np.zeros(10, dtype=np.float32), sr) == 0.0


def test_voiced_seconds_drops_edge_silence_but_keeps_inner_pauses():
    import numpy as np
    from app.core.backend_kit.audio import voiced_seconds

    sr = 1000
    tone = np.sin(np.arange(sr) * 0.5).astype("float32")
    z = np.zeros(sr // 2, dtype="float32")
    assert voiced_seconds(np.concatenate([z, tone, z, tone, z]), sr) == 2.5
    assert voiced_seconds(np.zeros(0, dtype="float32"), sr) == 0.0
