"""Fish text normalisation (light module: no torch). Same normalisation as the voice agent's inference path."""
from __future__ import annotations

import re

from app.core.text import bn_normalize

TEXT_FN_VERSION: int = 1


def fish_text(text: str) -> str:
    """TTS-normalise Bangla text (numbers, symbols spelled out), whitespace collapsed."""
    return re.sub(r"\s+", " ", bn_normalize(text, mode="tts")).strip()
