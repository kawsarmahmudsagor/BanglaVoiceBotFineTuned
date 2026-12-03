"""Scoring of the two transcripts (model A: Whisper, model B: Qwen) of a clip and choice of the one to keep (spec 4.6)."""
from __future__ import annotations

from typing import Literal

from app.core.text import bn_normalize

from ..config import Thresholds
from .punct import _PUNCT
from .routing import _chars, longest_repeat, route


def _outside(x: float, lo: float, hi: float) -> float:
    return max(0.0, lo - x, x - hi)


def score(text: str, duration_s: float, th: Thresholds, whisper_stats: dict | None = None) -> float:
    """Plausibility of one transcript; `whisper_stats` (model A only) adds Whisper's compression / retry penalties."""
    if route(text, duration_s, th) == "broken":
        return 0.0
    from .routing import bn_ratio
    cps = len(_chars(text)) / max(duration_s, 0.1)
    s = (1.0 - (1 - bn_ratio(text)) - 0.1 * max(0, longest_repeat(text) - 2)
         - min(0.3, 0.02 * _outside(cps, 8, 20)))
    if whisper_stats:
        if (whisper_stats.get("max_compression") or 0) > 2.4:
            s -= 0.3
        if whisper_stats.get("retry_failed"):
            s -= 0.2
    return min(1.0, max(0.0, s))


def pick(score_a: float, score_b: float, th: Thresholds) -> Literal["a", "b"]:
    return "b" if score_b > score_a + th.tie_margin else "a"


def _norm(text: str) -> str:
    return bn_normalize(_PUNCT.sub("", text or ""), mode="asr")


def ab_cer(text_a: str, text_b: str) -> float:
    a, b = _norm(text_a), _norm(text_b)
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    from torchmetrics.functional import char_error_rate
    return float(char_error_rate(preds=a, target=b))


def a_side(p: dict) -> str | None:
    """A piece's text on the A side: model A's, or for an ElevenLabs piece its Scribe text after the English words
    were written in Bangla script (`text`; the raw Scribe text stays in text_a)."""
    if p.get("stt_source") == "elevenlabs":
        return p.get("text") or p.get("text_a")
    return p.get("text_a")


def b_side(p: dict) -> str | None:
    """A piece's text on the B side: model B's, or for an ElevenLabs piece (no model B) its A-side text."""
    return a_side(p) if p.get("stt_source") == "elevenlabs" else p.get("text_b")


def select_clip(piece_rows: list[dict], duration_s: float, th: Thresholds) -> dict:
    """Nothing is auto-accepted: every clip that is not dropped goes to review (`needs_review`), and only a
    reviewer's approval exports it. A CER above `disagree_cer` sets `flag=disagree`."""
    text_a = " ".join(t for t in ((a_side(p) or "").strip() for p in piece_rows) if t)
    if piece_rows and all(p.get("stt_source") == "elevenlabs" for p in piece_rows):
        # one transcript (ElevenLabs Scribe): nothing to compare, so no CER, no B score and no disagree flag
        sa = score(text_a, duration_s, th)
        out = {"text_a": text_a, "text_b": None, "score_a": sa, "score_b": None, "text_pick": "a", "cer": None,
               "flag": None, "status": "needs_review", "drop_reason": None}
        if sa == 0.0:
            out.update(status="dropped", drop_reason="bad_stt")
        return out
    # A mixed clip (credits ran out inside it): the Scribe pieces have no B text, so B carries their A text and
    # picking B never drops speech; the comparison then covers only the local pieces
    text_b = " ".join(t for t in ((b_side(p) or "").strip() for p in piece_rows) if t)
    comps = [p["a_compression"] for p in piece_rows if p.get("a_compression") is not None]
    a_stats = {"max_compression": max(comps) if comps else 0.0,
               "retry_failed": any(p.get("a_retry_failed") for p in piece_rows)}
    sa = score(text_a, duration_s, th, a_stats)
    sb = score(text_b, duration_s, th)
    cer = ab_cer(text_a, text_b)
    out = {"text_a": text_a, "text_b": text_b, "score_a": sa, "score_b": sb,
           "text_pick": pick(sa, sb, th), "cer": cer, "flag": None, "status": "needs_review", "drop_reason": None}
    if sa == 0.0 and sb == 0.0:
        out.update(status="dropped", drop_reason="bad_stt")
    elif cer > th.disagree_cer:
        out["flag"] = "disagree"
    return out
