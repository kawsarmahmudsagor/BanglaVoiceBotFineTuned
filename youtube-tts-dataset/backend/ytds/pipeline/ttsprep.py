"""Turn a raw ElevenLabs take into the dataset wav: trimmed lead-in, exact end pause."""

import io
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

OUT_SR = 24000
LEAD_S = 0.05
END_PAUSE_S = 0.3
MIN_CLIP_S = 1.0

_FRAME_S = 0.01
_FLOOR = 10 ** (-50 / 20)
_REL = 10 ** (-35 / 20)
_FADE_S = 0.01


def decode(raw: bytes, fmt: str) -> tuple[np.ndarray, int]:
    """Decode a take to mono float32 and its sample rate."""
    if fmt == "pcm_24000":
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0, 24000
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception:
        import librosa

        y, sr = librosa.load(io.BytesIO(raw), sr=None, mono=True)
        return y.astype(np.float32), int(sr)
    return data.mean(axis=1), int(sr)


def _speech_span(y: np.ndarray, sr: int) -> tuple[int, int]:
    n = int(sr * _FRAME_S)
    frames = len(y) // n
    if frames == 0:
        raise ValueError("no speech")
    rms = np.sqrt((y[: frames * n].reshape(frames, n) ** 2).mean(axis=1))
    voiced = np.flatnonzero(rms >= max(_FLOOR, rms.max() * _REL))
    if voiced.size == 0:
        raise ValueError("no speech")
    return int(voiced[0]) * n, (int(voiced[-1]) + 1) * n


def prepare_take(raw: bytes, fmt: str, out_wav: Path) -> float:
    """Write the prepared take to out_wav (24 kHz mono PCM_16); return its seconds."""
    y, sr = decode(raw, fmt)
    if sr != OUT_SR:
        y = soxr.resample(y, sr, OUT_SR)
    first, last = _speech_span(y, OUT_SR)
    y = y[max(0, first - int(LEAD_S * OUT_SR)) : last].copy()
    fade = min(int(_FADE_S * OUT_SR), len(y))
    y[:fade] *= np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)
    y = np.concatenate([y, np.zeros(int(round(END_PAUSE_S * OUT_SR)), dtype=np.float32)])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, y, OUT_SR, subtype="PCM_16")
    return len(y) / OUT_SR
