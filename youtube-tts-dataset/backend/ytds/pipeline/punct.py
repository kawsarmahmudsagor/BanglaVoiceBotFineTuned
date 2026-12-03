"""LLM punctuation with a guard: the model may only change punctuation, never the words."""
from __future__ import annotations

import re

from app.core.text import bn_normalize

from ..llm import PUNCT_SYSTEM, LlmUnavailable

PAUSE_MARK = "‖"  # put where the speaker paused (spec 2026-12-03); never stored
_PUNCT = re.compile(r"[।?!,;:\"'“”‘’()\-—.‖]")
_SPACE_BEFORE_MARK = re.compile(r"\s+([।?!,;:])")


def strip_pauses(text: str) -> str:
    """The text without pause marks, spaces collapsed and none left before a punctuation mark."""
    t = " ".join(text.replace(PAUSE_MARK, " ").split())
    return _SPACE_BEFORE_MARK.sub(r"\1", t)


def _words(text: str) -> list[str]:
    return bn_normalize(_PUNCT.sub("", text.replace(PAUSE_MARK, " ")), mode="asr").split()  # a glued mark splits words


def words_unchanged(original: str, punctuated: str) -> bool:
    return _words(original) == _words(punctuated)


def punctuate(text: str, llm) -> tuple[str, bool]:
    """Returns (text, no_punct). no_punct is True when the original is kept because the LLM was down or its
    output was rejected; empty text has nothing to punctuate and is not a failure."""
    if not text.strip():
        return text, False
    try:
        out = llm.chat(PUNCT_SYSTEM, text)
    except LlmUnavailable:
        return text, True
    if not out or not words_unchanged(text, out):
        return text, True
    return strip_pauses(out), False


CONTEXT_WINDOW = 5  # pieces punctuated together, so the LLM sees whether a sentence goes on into the next piece
CONTEXT_EDGE = 1  # pieces at each inner edge of a window that only give context; their text comes from a neighbour


def _split_back(punctuated: str, counts: list[int]) -> list[str] | None:
    """Split the punctuated text of joined pieces back into pieces of counts[i] words each. A token with no word
    (a lone mark) stays with the word before it. None when the tokens do not line up."""
    parts: list[list[str]] = [[] for _ in counts]
    pending: list[str] = []  # marks before the first word
    i, have = 0, 0
    for tok in punctuated.split():
        n = len(_words(tok))
        if n == 0:
            (parts[i] if have else pending).append(tok)
            continue
        while i < len(counts) and have == counts[i]:
            i, have = i + 1, 0
        if i == len(counts) or have + n > counts[i]:
            return None
        parts[i].extend(pending)
        pending = []
        parts[i].append(tok)
        have += n
    if have != (counts[i] if i < len(counts) else 0) or any(counts[i + 1:]):
        return None
    return [" ".join(p) for p in parts]


def _windows(n: int, size: int, edge: int) -> list[tuple[int, int, int, int]]:
    """(start, end, own_start, own_end) over n pieces: each piece is owned by exactly one window and, except at
    the ends of the list, has `edge` context pieces on each side inside that window."""
    if n <= size:
        return [(0, n, 0, n)]
    out, own = [], 0
    while own < n:
        s = max(0, own - edge)
        e = min(n, s + size)
        own_e = e if e == n else e - edge
        out.append((s, e, own, own_e))
        own = own_e
    return out


def punctuate_in_context(texts: list[str], punct, on_progress=None,
                         size: int = CONTEXT_WINDOW, edge: int = CONTEXT_EDGE,
                         pauses: list[bool] | None = None) -> list[tuple[str, bool]]:
    """Punctuate the consecutive pieces of one recording. `punct(text) -> (text, no_punct)` runs on windows of
    joined pieces, not on each piece alone: a piece is a VAD fragment, and punctuated alone the LLM ends nearly
    every one with a full stop, so mid-sentence piece ends looked like sentence ends to the grouping.
    A rejected window is retried piece by piece, with one context piece on either side, then with only the next
    piece (what decides whether the piece ends a sentence); a piece that still fails keeps its unpunctuated text
    with no_punct=True, so it never ends a sentence. `pauses[k]` True puts a pause mark after piece k in the text
    the LLM sees; returned texts never contain one. Returns (text, no_punct) per piece."""
    out: list[tuple[str, bool] | None] = [None] * len(texts)
    counts = [len(_words(t)) for t in texts]

    def attempt(s: int, e: int, own: range) -> bool:
        toks: list[str] = []
        for k in range(s, e):
            if texts[k].strip():
                toks.append(texts[k].strip())
            if pauses and pauses[k] and toks:
                toks.append(PAUSE_MARK)
        if not any(counts[s:e]):
            parts = list(texts[s:e])
        else:
            text, no_punct = punct(" ".join(toks))
            parts = None if no_punct else _split_back(text.replace(PAUSE_MARK, f" {PAUSE_MARK} "), counts[s:e])
            if parts is None:
                return False
            parts = [strip_pauses(p) for p in parts]
        for k in own:
            out[k] = (parts[k - s] if counts[k] else texts[k], False)
        return True

    def progress():
        if on_progress:
            on_progress(sum(o is not None for o in out), len(texts))

    for s, e, os_, oe in _windows(len(texts), size, edge):
        if not attempt(s, e, range(os_, oe)):
            for k in range(os_, oe):
                nxt = min(len(texts), k + 2)
                if not (attempt(max(0, k - 1), nxt, range(k, k + 1)) or (k > 0 and attempt(k, nxt, range(k, k + 1)))):
                    out[k] = (texts[k], bool(counts[k]))
        progress()
    return out  # type: ignore[return-value]
