"""Pauses for F5 speech: split a sentence at its commas and put a fixed silence after each part.

F5 has no pause control: given one length for a whole sentence it speaks ~20 % faster than the speaker and drops or
misplaces comma pauses (measured 2026-12-07 on r-86c911af against kobra-sonya@v1, the female voice). Synthesizing
each clause on its own and joining them with silence makes the pauses the speaker's, not the model's guess.
Stdlib only, so it imports in the UI venv.
"""
from __future__ import annotations

import re

# Sonya's real clips: pause median 0.30 s, p90 0.64 s (225 clips of kobra-sonya@v1, 2026-12-07)
COMMA_PAUSE_S = 0.30     # after a comma, or after a fragment that does not end the sentence
END_PAUSE_S = 0.45       # after a sentence end (। ? ! .)
MIN_CLAUSE_BYTES = 20    # UTF-8 bytes (~7 Bangla letters): shorter clauses join a neighbour, F5 drags tiny texts out

_BREAK = re.compile(r"[,;](?![0-9০-৯])|(?<![0-9০-৯])[,;]")
_END = re.compile(r"[।?!.][\"'”’)\]}»]*$")
_PUNCT = re.compile(r"[\s,;।?!.\"'”’)\]}»]")


def _short(text: str) -> bool:
    return len(_PUNCT.sub("", text).encode("utf-8")) < MIN_CLAUSE_BYTES


def clauses(text: str) -> list[tuple[str, float]]:
    """(clause, pause after it in seconds) for one sentence. A comma between digits ("১,২০০") is not a break."""
    text = text.strip()
    if not text:
        return []
    parts, start = [], 0
    for m in _BREAK.finditer(text):
        parts.append(text[start:m.end()].strip())
        start = m.end()
    parts.append(text[start:].strip())
    parts = [p for p in parts if p]

    out: list[str] = []
    pending = ""
    for p in parts:
        cur = f"{pending} {p}" if pending else p
        if _short(cur):
            pending = cur
            continue
        out.append(cur)
        pending = ""
    if pending:
        if out:
            out[-1] = f"{out[-1]} {pending}"
        else:
            out.append(pending)
    return [(c, COMMA_PAUSE_S) for c in out[:-1]] + [(out[-1], END_PAUSE_S if _END.search(out[-1]) else COMMA_PAUSE_S)]
