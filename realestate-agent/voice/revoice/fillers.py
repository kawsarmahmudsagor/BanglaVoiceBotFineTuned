"""Short "one moment" clips played while a reply's tools run (VOICE_FILLERS), so the caller is not left in silence for the
second LLM round. Synthesized once per slot in the slot's voice; they are not part of the reply text or the history."""

from __future__ import annotations

import io
import itertools
import logging
import wave
from typing import Callable

log = logging.getLogger(__name__)

SEARCH, BOOKING = "search", "booking"
TEXTS = {SEARCH: ("জি, একটু দেখছি।", "আচ্ছা, একটু দেখে বলছি।"), BOOKING: ("জি, এক মুহূর্ত।",)}
KIND = {"search_apartments": SEARCH, "search_offers": SEARCH, "search_knowledge_base": SEARCH,
        "book_appointment": BOOKING, "reschedule_viewing": BOOKING, "schedule_followup": BOOKING,
        "update_booking_form": BOOKING}


class Fillers:
    """tool_filler for a session: the next clip for the tools a reply is about to run; None for a tool that needs none
    (end_call, confirm_interest)."""

    def __init__(self, clips: dict[str, list[bytes]]) -> None:
        self._next = {kind: itertools.cycle(pcm) for kind, pcm in clips.items() if pcm}

    @classmethod
    def synthesize(cls, speak: Callable[[str], bytes]) -> "Fillers":
        """speak(text) -> WAV bytes. A clip that cannot be made is left out."""
        clips: dict[str, list[bytes]] = {}
        for kind, texts in TEXTS.items():
            for text in texts:
                try:
                    with wave.open(io.BytesIO(speak(text))) as w:
                        clips.setdefault(kind, []).append(w.readframes(w.getnframes()))
                except Exception:
                    log.warning("the filler %r could not be synthesized", text, exc_info=True)
        return cls(clips)

    def __call__(self, names: list[str]) -> bytes | None:
        for name in names:
            clips = self._next.get(KIND.get(name, ""))
            if clips is not None:
                return next(clips)
        return None
