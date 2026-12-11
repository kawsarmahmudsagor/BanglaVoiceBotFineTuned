"""Start call greeting: the selected voice's reference clip, played as the bot's first message. The clip itself is sent
(no synthesis), so the greeting sounds exactly like the reference the user picked."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def clip_pcm(path: Path | str, sample_rate: int, channels: int = 1) -> bytes:
    """The clip as s16le PCM at sample_rate with channels (mixed to mono first, linear resampling)."""
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if rate != sample_rate and len(mono):
        n = max(1, round(len(mono) * sample_rate / rate))
        mono = np.interp(np.arange(n) * (rate / sample_rate), np.arange(len(mono)), mono).astype(np.float32)
    pcm = (np.clip(mono, -1.0, 1.0) * 32767).round().astype("<i2")
    if channels > 1:
        pcm = np.repeat(pcm, channels)
    return pcm.tobytes()
