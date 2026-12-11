"""স respelled as শ before the TTS, for the voices that need it.

Two of the fine-tuned IndicF5 voices (Farhan, Lina; training-25/26, 2026-12-11) say a lone স as "ch": সাহায্য comes
out as "chahajjo", সেটির as "cheṭir". The same words spelled with শ are said right, and standard Bangla says a lone
স as "sh" anyway. স in a cluster keeps its "s" and is left alone: before the hasant (স্কুল, স্টক, বিস্তারিত) or after it
(ক্স in ইলেকট্রনিক্স, বক্স; respelled as ক্শ, Lina said "electronik-sho").

Only the text sent to the TTS changes; the chat text and the history keep the original spelling. Which voices get it:
TTS_SH_VOICES (comma-separated reference names, matched on the part before any bracket: "Lina" covers "Lina(take2)").
"""
from __future__ import annotations

import re

_LONE_SA = re.compile("(?<!্)স(?!্)")


def respell_sh(text: str) -> str:
    """Every স with no hasant (্) on either side as শ."""
    return _LONE_SA.sub("শ", text)


def voice_name(ref_name: str) -> str:
    """A reference clip's speaker: its name before any bracket ("Lina(take2)" -> "Lina")."""
    return ref_name.split("(", 1)[0].strip()


def wants_sh(ref_name: str, voices) -> bool:
    """Whether the reference clip named ref_name (file stem) belongs to one of voices (case-insensitive)."""
    name = voice_name(ref_name or "").casefold()
    return bool(name) and name in {v.strip().casefold() for v in voices if v.strip()}
