"""Score a generated TTS clip: how far is what Scribe heard from the line we sent (spec 4.4)."""
from __future__ import annotations

MISMATCH_CER = 0.15

_STRIP = dict.fromkeys(map(ord, '।?!,.;:"\'()—–-'))
_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def _norm(text: str) -> str:
    text = text.translate(_STRIP).translate(_DIGITS).casefold()
    return "".join(text.split())


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def tts_cer(src: str, heard: str) -> float:
    s, h = _norm(src), _norm(heard)
    return _edit_distance(s, h) / max(1, len(s))
