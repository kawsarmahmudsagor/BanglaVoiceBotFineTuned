"""Split Bangla text into sentences for RealtimeTTS (tokenize_sentences)."""
import re

# A sentence is text up to a terminator run (danda/?/!, stacked like "?!" or "।।") or a "." that is followed by
# whitespace/end (so "৩.৫" is kept), plus any closing quote/bracket right after it.
_CLOSE = "\"'”’)\\]}»"
_SENTENCE = re.compile(
    rf"(?:[^।?!.]|\.(?![{_CLOSE}]*(?:\s|\Z)))*(?:[।?!]+|\.+)?[{_CLOSE}]*")


def split(text: str) -> list[str]:
    out: list[str] = []
    for line in text.split("\n"):
        for m in _SENTENCE.finditer(line):
            sentence = m.group().strip()
            if sentence:
                out.append(sentence)
    return out
