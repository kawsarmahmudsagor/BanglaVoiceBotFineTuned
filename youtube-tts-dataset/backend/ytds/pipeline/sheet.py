"""Conversation sheets (.xlsx) to TTS lines: one sheet per conversation, one column per speaker."""
from __future__ import annotations

import re
from pathlib import Path

import openpyxl

HEADERS = {"customer": "ক্রেতা", "seller": "বিক্রেতা"}
_CUT = chr(0xFFFD)


class SheetError(ValueError):
    pass


def normalize_line(text: str) -> str:
    text = " ".join(str(text).split())
    text = re.sub(r"\.(?=\s|$)", "।", text)
    if text and text[-1] not in "।?!":
        text += "।"
    return text


def is_cut(text: str) -> bool:
    return _CUT in text


def dedupe_key(text: str) -> str:
    return " ".join(normalize_line(text).casefold().split())


def _cell(value) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def parse_sheet(path: Path, side: str) -> list[dict]:
    if side not in HEADERS:
        raise ValueError(f"side must be 'customer' or 'seller', got {side!r}")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out: list[dict] = []
    try:
        for ws in wb.worksheets:
            rows = ws.iter_rows(values_only=True)
            head = next(rows, None)
            if head is None:
                continue
            names = [_cell(c) for c in head]
            if HEADERS["customer"] not in names or HEADERS["seller"] not in names:
                raise SheetError(
                    f"sheet {ws.title!r}: first row needs the headers "
                    f"{HEADERS['customer']!r} and {HEADERS['seller']!r}"
                )
            ci, si = names.index(HEADERS["customer"]), names.index(HEADERS["seller"])
            prev_seller: str | None = None
            for turn, row in enumerate(rows, 1):
                cust = _cell(row[ci]) if ci < len(row) else None
                sell = _cell(row[si]) if si < len(row) else None
                own, context = (sell, cust) if side == "seller" else (cust, prev_seller)
                prev_seller = sell
                if own is None:
                    continue
                out.append({
                    "conv": ws.title,
                    "turn": turn,
                    "text_src": normalize_line(own),
                    "context_prev": context,
                    "gen_state": "skipped_cut" if is_cut(own) else "pending",
                })
    finally:
        wb.close()
    return out
