import io

import numpy as np
import pytest
import soundfile as sf

from ytds.pipeline.ttsprep import END_PAUSE_S, MIN_CLIP_S, OUT_SR, decode, prepare_take


def _tone(sr, secs, amp=0.5):
    t = np.arange(int(sr * secs)) / sr
    return amp * np.sin(2 * np.pi * 220 * t)


def _clip(sr):
    return np.concatenate(
        [np.zeros(int(sr * 0.8)), _tone(sr, 1.5), np.zeros(int(sr * 0.9))]
    ).astype(np.float32)


def _pcm_bytes(x):
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def test_constants_pinned():
    assert (OUT_SR, END_PAUSE_S, MIN_CLIP_S) == (24000, 0.3, 1.0)


def test_pcm_decode():
    x = _tone(24000, 0.5)
    y, sr = decode(_pcm_bytes(x), "pcm_24000")
    assert sr == 24000 and y.ndim == 1 and len(y) == len(x)
    assert np.allclose(y, x, atol=1e-3)


def test_prepare_trims_lead_and_sets_exact_tail(tmp_path):
    out = tmp_path / "a.wav"
    secs = prepare_take(_pcm_bytes(_clip(24000)), "pcm_24000", out)
    data, sr = sf.read(out, dtype="float32")
    info = sf.info(out)
    assert sr == 24000 and info.channels == 1 and info.subtype == "PCM_16"
    assert secs == pytest.approx(1.85, abs=0.011)
    assert len(data) / sr == pytest.approx(secs, abs=1e-6)
    assert not np.any(data[-int(sr * 0.3):])
    onset = np.argmax(np.abs(data) > 0.05) / sr
    assert onset == pytest.approx(0.05, abs=0.06)


def test_prepare_resamples_mp3_path(tmp_path):
    if "MP3" not in sf.available_formats():
        pytest.skip("libsndfile in this environment cannot write MP3")
    buf = io.BytesIO()
    sf.write(buf, _clip(44100), 44100, format="MP3")
    out = tmp_path / "b.wav"
    secs = prepare_take(buf.getvalue(), "mp3_44100_128", out)
    assert sf.info(out).samplerate == 24000
    assert secs == pytest.approx(1.85, abs=0.15)


def test_prepare_silence_raises(tmp_path):
    raw = _pcm_bytes(np.zeros(24000, dtype=np.float32))
    with pytest.raises(ValueError, match="no speech"):
        prepare_take(raw, "pcm_24000", tmp_path / "c.wav")
