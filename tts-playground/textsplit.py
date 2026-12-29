"""Split Bangla text into sentences for RealtimeTTS (tokenize_sentences)."""
import re

# A sentence is text up to a terminator run (danda/?/!, stacked like "?!" or "।।") or a "." that is followed by
# whitespace/end (so "৩.৫" is kept), plus any closing quote/bracket right after it.
_CLOSE = "\"'”’)\\]}»"
_SENTENCE = re.compile(
    rf"(?:[^।?!.]|\.(?![{_CLOSE}]*(?:\s|\Z)))*(?:[।?!]+|\.+)?[{_CLOSE}]*")

# A closing check ("…সকাল দশটায়, সব ঠিক আছে তো?") is spoken on its own, so the comma before it is always a real pause.
_CHECK = re.compile(r"(?<=,)\s*(?=(?:সব(?:কিছু)?\s*)?ঠিক আছে\s*(?:তো|কি)[^,]*\Z)")


def split(text: str) -> list[str]:
    out: list[str] = []
    for line in text.split("\n"):
        for m in _SENTENCE.finditer(line):
            sentence = m.group().strip()
            if sentence:
                m = _CHECK.search(sentence)
                if m and m.start() >= 20:   # F5 says a very short piece ("জি,") badly
                    out += [sentence[:m.start()], sentence[m.end():]]
                else:
                    out.append(sentence)
    return out
