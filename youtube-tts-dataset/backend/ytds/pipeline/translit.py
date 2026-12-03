"""English words in Latin letters written in Bangla script (ElevenLabs Scribe writes "Facebook"; the dataset, like
the local models, wants "ফেসবুক"). The LLM converts; a guard keeps every Bangla word and sentence mark as it was.
A piece whose output is rejected, or that meets a down LLM, keeps its Scribe text."""
from __future__ import annotations

import re
from typing import Callable

from ..llm import TRANSLIT_SYSTEM, LlmUnavailable
from .punct import _words

LATIN = re.compile(r"[A-Za-z]")
SENTENCE_MARKS = re.compile(r"[।?!]")
BATCH = 8  # pieces per LLM call, one per line


def has_latin(text: str) -> bool:
    return bool(LATIN.search(text or ""))


def _ok(original: str, converted: str) -> bool:
    """No Latin left; the Bangla words in order and the sentence marks unchanged; at most the English words added."""
    if not converted.strip() or has_latin(converted):
        return False
    if SENTENCE_MARKS.findall(original) != SENTENCE_MARKS.findall(converted):
        return False
    words = _words(original)
    bangla = [w for w in words if not has_latin(w)]
    out = _words(converted)
    if not len(bangla) <= len(out) <= len(words) + (len(words) - len(bangla)):
        return False
    it = iter(out)
    return all(any(w == o for o in it) for w in bangla)  # the Bangla words are kept, in order


def _one(text: str, llm) -> tuple[str, bool]:
    try:
        out = llm.chat(TRANSLIT_SYSTEM, text).strip()
    except LlmUnavailable:
        return text, True
    return (out, False) if _ok(text, out) else (text, True)


def transliterate_texts(texts: list[str], llm,
                        on_progress: Callable[[int, int], None] | None = None) -> list[tuple[str, bool]]:
    """(text, failed) per text. Texts without Latin letters are returned as they are and not sent. The others go
    in batches of BATCH lines; a batch whose lines do not come back one for one is retried piece by piece."""
    out: list[tuple[str, bool]] = [(t, False) for t in texts]
    todo = [i for i, t in enumerate(texts) if has_latin(t)]
    for b in range(0, len(todo), BATCH):
        idxs = todo[b:b + BATCH]
        if len(idxs) == 1:
            out[idxs[0]] = _one(texts[idxs[0]], llm)
        else:
            try:
                lines = [" ".join(texts[i].split()) for i in idxs]  # one piece per line
                got = llm.chat(TRANSLIT_SYSTEM, "\n".join(lines)).strip().split("\n")
            except LlmUnavailable:
                got = None
                for i in idxs:
                    out[i] = (texts[i], True)
            if got is not None:
                aligned = len(got) == len(idxs)
                for k, i in enumerate(idxs):
                    line = got[k].strip() if aligned else ""
                    out[i] = (line, False) if aligned and _ok(texts[i], line) else _one(texts[i], llm)
        if on_progress:
            on_progress(min(b + BATCH, len(todo)), len(todo))
    return out
