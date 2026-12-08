"""Score a generated TTS clip: how far is what Scribe heard from the line we sent (spec 4.4)."""
from __future__ import annotations

import unicodedata

MISMATCH_CER = 0.15

_STRIP = dict.fromkeys(map(ord, '।?!,.;:"\'()—–-'))
_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
_JOINERS = dict.fromkeys((0x200C, 0x200D))  # ZWNJ, ZWJ: change how a conjunct looks, not what is said


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_JOINERS)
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


def best_cer(heard: str, *texts: str | None) -> float:
    """The lowest CER of `heard` against the given texts (the sheet line, and its Bangla-script text_auto when
    known: Scribe may write an English word in either script). Empty texts are ignored."""
    return min(tts_cer(t, heard) for t in texts if t)
