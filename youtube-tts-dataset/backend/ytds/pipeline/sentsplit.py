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
    lo, hi = piece["start_s"], piece["end_s"]
    # a cut needs both words inside the piece: Scribe hears speech VAD missed, and such words are attached to the
    # nearest piece; cutting at them would make a part leave the piece
    cuts = [k for k in range(len(words) - 1)
            if words[k]["text"].endswith(SENTENCE_END) and words[k + 1]["start"] - words[k]["end"] >= min_pause_s
            and lo < words[k]["end"] and words[k + 1]["start"] < hi]
    bounds = [-1, *cuts, len(words) - 1]
    parts = []
    for a, b in zip(bounds, bounds[1:]):
        ws = words[a + 1:b + 1]
        start = lo if a == -1 else words[a + 1]["start"] - _pads(words[a], words[a + 1], min_pause_s)[1]
        end = hi if b == len(words) - 1 else words[b]["end"] + _pads(words[b], words[b + 1], min_pause_s)[0]
        start = min(max(start, lo), hi)
        parts.append({**base, "start_s": round(start, 3), "end_s": round(min(max(end, start), hi), 3),
                      "text": " ".join(w["text"] for w in ws), "words": ws})
    return parts


END_PAD_S = 0.2  # Scribe word ends are often early on trailing sounds: the sentence's end gets this much more audio
START_PAD_S = 0.05


def _pads(last: dict, nxt: dict, min_pause_s: float) -> tuple[float, float]:
    """(end pad, start pad) taken from the pause beyond min_pause_s, so the gap the pause rule sees stays >= it."""
    # 2 ms margin: edges are rounded to ms, and the gap must still pass `gap_after >= end_pause_s`
    spare = max(nxt["start"] - last["end"] - min_pause_s - 0.002, 0.0)
    end = min(END_PAD_S, spare)
    return end, min(START_PAD_S, spare - end)
