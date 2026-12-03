"""Split an ElevenLabs piece where a sentence really ends: a word ending in । ? ! followed by at least min_pause_s
of silence before the next word (spec 2026-12-03 sentence split). Scribe's word times make the cut exact; a short
pause is never cut, because the speaker's voice carries on (the lesson of the rejected forced-alignment resplit)."""
from __future__ import annotations

SENTENCE_END = ("।", "?", "!")


def split_piece(piece: dict, words: list[dict], min_pause_s: float) -> list[dict]:
    """The piece's parts in time order, without `idx` (the caller renumbers). The first part keeps the piece's
    start and the last its end; an inner cut ends on the sentence's last word and starts on the next word, so the
    silence between them is the gap the pause rule measures. Without words: the piece as it is."""
    base = {k: v for k, v in piece.items() if k != "idx"}
    if not words:
        return [base]
    cuts = [k for k in range(len(words) - 1)
            if words[k]["text"].endswith(SENTENCE_END) and words[k + 1]["start"] - words[k]["end"] >= min_pause_s]
    bounds = [-1, *cuts, len(words) - 1]
    parts = []
    for a, b in zip(bounds, bounds[1:]):
        ws = words[a + 1:b + 1]
        parts.append({**base,
                      "start_s": piece["start_s"] if a == -1 else ws[0]["start"],
                      "end_s": piece["end_s"] if b == len(words) - 1 else ws[-1]["end"],
                      "text": " ".join(w["text"] for w in ws), "words": ws})
    return parts
