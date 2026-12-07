"""Pauses for F5 speech: one fixed silence after each piece of text the voice agent sends (one sentence or fragment).

History (2026-12-07, r-86c911af, kobra-sonya@v1): at speed 1.0 F5 spoke ~20 % faster than the speaker and dropped
comma pauses, so a28bd33 synthesized clause by clause. A listening A/B on 8 agent turns then preferred one call per
sentence at speed 0.83 (worker_f5.PACE_SPEED): F5 keeps its comma pauses and its intonation across the sentence, while
clause-by-clause speech restarted the intonation at every comma (lists sounded word by word). Only the pause after
the sentence is ours. Stdlib only, so it imports in the UI venv.
"""
from __future__ import annotations

import re

# Sonya's real clips: pause median 0.30 s, p90 0.64 s (225 clips of kobra-sonya@v1, 2026-12-07)
COMMA_PAUSE_S = 0.30     # after a fragment that does not end the sentence
END_PAUSE_S = 0.45       # after a sentence end (। ? ! .)

_END = re.compile(r"[।?!.][\"'”’)\]}»]*$")


def pause_after(text: str) -> float:
    """Silence (seconds) to put after `text`: a sentence end gets END_PAUSE_S, a fragment COMMA_PAUSE_S."""
    return END_PAUSE_S if _END.search(text.strip()) else COMMA_PAUSE_S
