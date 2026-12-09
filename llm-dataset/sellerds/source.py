"""Read the xlsx conversations (header ক্রেতা | বিক্রেতা, one exchange per row)."""
from __future__ import annotations

from pathlib import Path

from .model import Conversation, Turn

HEADER = ("ক্রেতা", "বিক্রেতা")


def _cell(v) -> str:
    return str(v).strip() if v is not None else ""


def read_conversation(path: Path) -> Conversation:
    import openpyxl

    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    if not rows or tuple(_cell(c) for c in rows[0][:2]) != HEADER:
        raise ValueError(f"{path.name}: first row is not the header {HEADER}")
    turns = []
    for r in rows[1:]:
        b, s = (_cell(c) for c in (list(r) + [None, None])[:2])
        if b and s:
            turns.append(Turn(buyer=b, seller=s))
    stem = path.stem
    product = stem.split("_", 1)[1].replace("_", " ") if "_" in stem else stem
    return Conversation(id=stem, product=product, turns=turns)


def read_all(src: Path) -> list[Conversation]:
    return [read_conversation(p) for p in sorted(Path(src).glob("*.xlsx"))]
