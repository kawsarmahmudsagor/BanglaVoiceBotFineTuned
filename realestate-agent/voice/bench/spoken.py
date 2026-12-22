"""Digits in a transcript: ASCII or Bangla digits, and spoken digit words in Bangla or English (ডাবল/ট্রিপল too)."""
import re
import unicodedata

WORDS = {}
for i, ws in enumerate(["শূন্য শুন্য জিরো", "এক ওয়ান ওয়ান", "দুই টু", "তিন থ্রি", "চার ফোর", "পাঁচ ফাইভ", "ছয় ছয় সিক্স", "সাত সেভেন", "আট এইট", "নয় নয় নাইন"]):
    for w in ws.split():
        WORDS[w] = str(i)
TR = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def digits_of(text: str) -> str:
    out, rep = "", 1
    for tok in re.findall(r"[0-9]+|[^\s0-9,।.\-]+", text.translate(TR)):
        if tok in ("ডাবল", "ট্রিপল"):
            rep = 2 if tok == "ডাবল" else 3
            continue
        d = tok if tok.isdigit() else WORDS.get(tok)
        if d:
            out += d[0] * (rep - 1) + d
        rep = 1
    return out


# --- phonetic alignment: the most likely digit string for a noisy transcript --------------------------------------
SOUNDS = {"0": ["শুনন", "জিরো", "যিরো"], "1": ["এক", "ওআন"], "2": ["দুই", "টু"], "3": ["তিন", "থরি"], "4": ["চার", "ফোর"],
          "5": ["পাচ", "ফাইব"], "6": ["ছয", "সিকস"], "7": ["সাত", "সেবেন"], "8": ["আট", "এইট", "আর"], "9": ["নয", "নাইন"]}
FOLD = str.maketrans({"শ": "স", "ষ": "স", "ণ": "ন", "ূ": "ু", "ী": "ি", "ঠ": "ট", "ভ": "ব", "ছ": "স", "ঁ": None, "্": None,
                      "়": None, "ঃ": None, "ং": "ন", "থ": "ত", "ধ": "দ", "আ": "া", "অ": None, "ড": "ট", "ঢ": "ট"})


def fold(s: str) -> str:
    kept = "".join(c for c in unicodedata.normalize("NFD", s) if c in "0123456789" or "BENGALI" in unicodedata.name(c, ""))
    return kept.translate(FOLD)


def _ed(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def phonetic_mobile(text: str, max_cost: float = 0.45):
    """(number, cost per digit) of the best 01[3-9]XXXXXXXX reading of text, or (None, cost). Each digit consumes a
    stretch of text at its edit distance to one of the digit's sounds, or a written digit at no cost."""
    t = fold(text.translate(TR))
    lex = [(d, fold(w)) for d, ws in SOUNDS.items() for w in ws]
    n = len(t)
    best = [{0: (0.0, "")}] + [{} for _ in range(11)]
    for k in range(11):
        for i, (c, s) in best[k].items():
            opts = []
            if i < n and t[i].isdigit():
                opts.append((i + 1, t[i], 0.0))
            for d, w in lex:
                for ln in range(max(1, len(w) - 2), len(w) + 3):
                    if i + ln > n or any(ch.isdigit() for ch in t[i:i + ln]):
                        continue
                    opts.append((i + ln, d, _ed(t[i:i + ln], w) / len(w)))
            for j, d, cost in opts:
                if (k == 0 and d != "0") or (k == 1 and d != "1") or (k == 2 and d in "012") or cost > 0.75:
                    continue
                if c + cost < best[k + 1].get(j, (1e9, ""))[0]:
                    best[k + 1][j] = (c + cost, s + d)
    end = best[11].get(n)
    if end is None:
        return None, 1e9
    return (end[1] if end[0] / 11 <= max_cost else None), end[0] / 11
