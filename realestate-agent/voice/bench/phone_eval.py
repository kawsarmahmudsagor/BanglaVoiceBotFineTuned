"""phone_reader on the saved transcripts (phone_stt decode): correct, wrong and missing readings per cost limit, and
how often a number with one digit left out is still accepted.
    python -m bench.phone_eval DIR tag tag"""
import json
import re
import sys
from pathlib import Path

from revoice import phone_reader as p

rows: dict = {}
for tag in sys.argv[2:]:
    for r in json.loads(Path(sys.argv[1], f"decode-{tag}.json").read_text(encoding="utf-8"))["beam5"]:
        rows.setdefault(r["f"], []).append(r["text"])


def drop_one(text: str) -> str | None:
    """text without its 5th-from-last clear digit word."""
    words = text.split()
    at = [i for i, w in enumerate(words) if p.digit_words(w) == 1]
    if len(at) < 9:
        m = re.search(r"[0-9০-৯]{8,}", text)
        return text[:m.end() - 3] + text[m.end() - 2:] if m else None
    return " ".join(w for i, w in enumerate(words) if i != at[-5])


for limit in (0.1, 0.15, 0.2):
    ok = wrong = 0
    fake = tried = 0
    miss = []
    for f, texts in rows.items():
        num = f.rsplit("-", 1)[1]
        got = p.vote([p.read_number(t, limit) for t in texts])
        ok += got == num
        wrong += got is not None and got != num
        if got != num:
            miss.append((num, got, texts))
        short = [drop_one(t) for t in texts]
        if all(short):
            tried += 1
            fake += p.vote([p.read_number(t, limit) for t in short]) is not None
    print(f"limit {limit}: ok {ok} wrong {wrong} none {len(rows) - ok - wrong} of {len(rows)}; 10-digit accepted {fake}/{tried}")
for m in miss[:8]:
    print("  ", m)
