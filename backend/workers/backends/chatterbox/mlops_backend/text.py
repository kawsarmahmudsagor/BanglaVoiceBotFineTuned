"""Chatterbox text normalisation and tokenizer vocab check (light module: no torch)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from app.core.text import bn_normalize

TEXT_FN_VERSION: int = 1


def chatterbox_text(text: str) -> str:
    """TTS-normalise Bangla text; the taka sign is not in the vocab, so spell it out."""
    out = bn_normalize(text, mode="tts").replace("৳", " টাকা")
    return re.sub(r"\s+", " ", out).strip()


def vocab_chars(tokenizer_json: Path) -> frozenset[str]:
    data = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    return frozenset(data["model"]["vocab"])


def oov_chars(text: str, vocab: frozenset[str]) -> list[str]:
    """Sorted unique characters absent from the vocab (space is encoded as [SPACE], never OOV)."""
    return sorted({c for c in text if c != " " and c not in vocab})
