"""Plain-text transcripts (.txt) to TTS lines: one non-empty line = one clip, no context (spec 2026-12-09)."""
from __future__ import annotations

from pathlib import Path

from .sheet import SheetError, is_cut, normalize_line

_NOT_UTF8 = "the transcript must be UTF-8 text"


def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\x00" in data:  # UTF-16 (e.g. Notepad "Unicode")
        raise SheetError(_NOT_UTF8)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise SheetError(_NOT_UTF8) from e


def parse_transcript(path: Path, conv: str | None = None) -> list[dict]:
    """Rows shaped like parse_sheet's; `turn` is the 1-based line number in the file (blank lines count)."""
    path = Path(path)
    conv = conv or path.name
    out: list[dict] = []
    for turn, line in enumerate(_decode(path.read_bytes()).splitlines(), 1):
        if not line.strip():
            continue
        text = normalize_line(line)
        out.append({"text_src": text, "context_prev": None, "conv": conv, "turn": turn,
                    "gen_state": "skipped_cut" if is_cut(text) else "pending"})
    if not out:
        raise SheetError("the transcript has no lines")
    return out
