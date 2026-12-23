"""The real-estate part of the Jev pipeline (voicebot.jev), and what gives each call its helper while the dashboard's
switch is on."""

from __future__ import annotations

import dataclasses
import threading
from typing import Callable

from reapp.log_files import mask
from voicebot.jev.intent import Profile
from voicebot.jev.small_models import SmallModels
from voicebot.jev.turn_assist import CallAssist

REAL_ESTATE = Profile(
    role="real-estate agent",
    lookups={
        "search_apartments": "They want homes found or a search changed: an area, budget, size, rent or buy, more options, "
                             "cheaper ones, or whether some kind of home is available. Also when they only add a wish to the "
                             "homes they look for, such as three bedrooms or parking. Only for places in or near "
                             "Dhaka, the only ones the agency has: other cities are 'other'. Not a question about a listing "
                             "already found, whose details are in last_lookup.",
        "search_offers": "They ask about offers, discounts, deals, installments, or whether a price can come down.",
        "search_knowledge_base": "They ask about the agency itself: its policies, fees, documents, process or areas covered.",
    },
    steps={"booking": (("update_booking_form", "book_appointment", "reschedule_viewing", "schedule_followup"),
                       "They want to book or change a viewing, or they are giving or confirming its details: which home, day, "
                       "time, name or phone number, or yes to the details read back to them.")},
    small_talk="Greeting, thanks, goodbye, a pause, asking to repeat, or anything answered from what was already said "
               "or from last_lookup, such as a detail of a listing already found.",
    several="Two or more requests that need separate steps, such as a search and a booking.",
    argument_rules="""You write the arguments of a property search for a real-estate agent in Bangladesh.
Reply with JSON only: {"<tool name>": {arguments}} for the ONE tool that fits latest_message. Use only what the customer \
said in this conversation and leave everything else out. A short follow-up changes the last search in last_tools: keep \
its other arguments that still hold. "এক কোটি" is 10000000, "পঞ্চাশ লাখ" is 5000000, "বিশ হাজার" is 20000.

Tools:
""",
    line_rules="""- Make it fit latest_message and the conversation: the area, kind of home or wish they just gave, in their own words.
- For a search or offers say you are looking: "দেখছি", "খুঁজে দেখছি", "মিলিয়ে দেখছি". For booking details they gave say \
you are noting them, naming the detail latest_message really gives: "সময়টা লিখে নিচ্ছি" only for a time, \
"নম্বরটা নিচ্ছি" only for a phone number. When latest_message only agrees or confirms: "জি, এক মুহূর্ত", "জি, একটু সময় দিন".""",
    mask=mask)


class Assistant:
    """Makes each call's CallAssist on the settings saved now, over one connection per API key."""

    def __init__(self, settings: Callable, spell: Callable[[str], str] | None = None, *, transport=None) -> None:
        self._settings, self._transport = settings, transport
        self._profile = dataclasses.replace(REAL_ESTATE, names=_areas(spell))
        self._lock = threading.Lock()
        self._models: SmallModels | None = None
        self._key = ""

    def for_call(self, schemas: list[dict]) -> CallAssist | None:
        """None while the pipeline is off, or without an OpenRouter key: the call runs on the main LLM alone."""
        s = self._settings()
        if not s.jev_enabled or not s.api_key:
            return None
        with self._lock:
            if self._models is None or s.api_key != self._key:
                # A replaced client is left to the calls still using it.
                self._models, self._key = SmallModels(s.api_key, transport=self._transport), s.api_key
            models = self._models
        return CallAssist(models, self._profile, schemas, model=s.quick_line_model)

    def close(self) -> None:
        if self._models is not None:
            self._models.close()


def _areas(spell: Callable[[str], str] | None) -> dict[str, tuple[str, ...]]:
    """Every area we know -> its English and Bangla spelling (numbers are checked apart)."""
    from reapp.data.localities import SUBAREAS

    names = {a.parent for a in SUBAREAS.values()} | {n for n in SUBAREAS if not any(c.isdigit() for c in n)}
    return {n: (n, spell(n)) if spell is not None else (n,) for n in sorted(names)}
