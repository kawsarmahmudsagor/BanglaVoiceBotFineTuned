"""In-memory conversation model shared by every stage."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Call:
    name: str
    arguments: dict
    result: object


@dataclass
class Turn:
    buyer: str
    seller: str
    calls: list[Call] = field(default_factory=list)


@dataclass
class Conversation:
    id: str  # file stem, e.g. "011_Backpack"
    product: str  # e.g. "Backpack"
    turns: list[Turn]
