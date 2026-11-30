"""Split Bangla text into sentences for RealtimeTTS (tokenize_sentences)."""
import re

# Split after danda/?/!, after "." only when whitespace or end follows (so "৩.৫" is kept).
# Zero-width matches make re.split cut at those points.
_BOUNDARY = re.compile(r"(?<=[।?!])|(?<=\.)(?=\s|\Z)")


def split(text: str) -> list[str]:
    out: list[str] = []
    for line in text.split("\n"):
        for piece in _BOUNDARY.split(line):
            sentence = piece.strip()
            if sentence:
                out.append(sentence)
    return out
