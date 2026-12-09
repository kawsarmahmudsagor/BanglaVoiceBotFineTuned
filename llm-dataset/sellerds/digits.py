"""Bangla/ASCII digit handling and number extraction."""
from __future__ import annotations

import re

BN = "০১২৩৪৫৬৭৮৯"
TO_ASCII = str.maketrans(BN, "0123456789")
TO_BN = str.maketrans("0123456789", BN)
# A run of digits (either script), allowing thousands commas and one decimal point.
NUM_RE = re.compile(r"[0-9০-৯]+(?:,[0-9০-৯]{2,3})*(?:\.[0-9০-৯]+)?")


def to_ascii(s: str) -> str:
    return s.translate(TO_ASCII)


def is_bangla(token: str) -> bool:
    return any(c in BN for c in token)


def parse(token: str) -> float:
    return float(to_ascii(token).replace(",", ""))


def numbers(text: str) -> list[float]:
    """Every number in a text, e.g. "১–২ দিন, ২,৫০০ টাকা" -> [1, 2, 2500]."""
    return [parse(m.group()) for m in NUM_RE.finditer(text or "")]


def fmt(value: float, like: str) -> str:
    """Format value in the digit script of the token it replaces (commas dropped)."""
    s = str(int(value)) if float(value).is_integer() else str(value)
    return s.translate(TO_BN) if is_bangla(like) else s


def walk_numbers(obj) -> list[float]:
    """Numbers anywhere in a JSON-like value: numeric leaves and digits inside strings."""
    out: list[float] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        out.extend(numbers(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(walk_numbers(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(walk_numbers(v))
    return out
