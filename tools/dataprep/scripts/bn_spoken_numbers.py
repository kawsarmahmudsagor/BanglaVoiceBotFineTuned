"""Bangla numbers as spoken words, for STT labels: every plausible way to say a written number, and one spelling per word."""
import itertools, os, re, sys, unicodedata
sys.path.insert(0, os.environ.get("BN_BACKEND") or os.path.expanduser("~/Projects/BanglaVoiceBotFineTuned/backend"))
from app.core.text import _WORDS_0_99, bn_normalize
nfc = lambda s: unicodedata.normalize("NFC", s)
N = {k: nfc(v) for k, v in _WORDS_0_99.items()}
L = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
E = "(?![ঀ-৿])"; S = "(?<![ঀ-৿])"
ORD = {k: nfc(v) for k, v in {1: "প্রথম", 2: "দ্বিতীয়", 3: "তৃতীয়", 4: "চতুর্থ", 5: "পঞ্চম", 6: "ষষ্ঠ", 7: "সপ্তম", 8: "অষ্টম", 9: "নবম", 10: "দশম"}.items()}
DAY = {(1, "লা"): "পহেলা", (2, "রা"): "দোসরা", (3, "রা"): "তেসরা", (4, "ঠা"): "চৌঠা"}
ATTACH = [nfc(x) for x in ("টি", "টা", "টে", "তে", "তম", "র", "রা", "ই", "এর", "খানা", "জন", "ও")]


def words(n):
    if n < 100: return N[n]
    for u, name in ((10**7, "কোটি"), (10**5, "লাখ"), (1000, "হাজার")):
        if n >= u:
            h, r = divmod(n, u); return words(h) + " " + name + (" " + words(r) if r else "")
    h, r = divmod(n, 100); return N[h] + "শো" + (" " + N[r] if r else "")


def hundreds(n):  # 1971 -> উনিশশো একাত্তর, 1500 -> পনেরোশো
    h, r = divmod(n, 100); return N[h] + "শো" + (" " + N[r] if r else "")


def int_forms(s):
    n = int(s); one = " ".join(N[int(c)] for c in s)
    if len(s) > 1 and s[0] == "0" or len(s) > 7: return [one]
    out = [words(n)]
    if 1100 <= n <= 9999 and n % 1000 >= 100: out.insert(0, hundreds(n)) if n < 2000 else out.append(hundreds(n))
    if n == 150: out.append(nfc("দেড়শো"))
    if n == 250: out.append(nfc("আড়াইশো"))
    if n // 100 == 2 and n < 300: out.append("দুশো" + (" " + N[n % 100] if n % 100 else ""))
    if len(s) in (3, 4): out.append(one)
    return out


def with_suffix(s, suf):
    n = int(s); forms = int_forms(s); w = forms[0]
    if not suf: return forms
    if (n, suf) in DAY: return [DAY[(n, suf)], N[n] + suf]
    if suf in (nfc("ম"), nfc("য়"), nfc("র্থ"), nfc("ষ্ঠ")): return [ORD[n]] if n in ORD else [w + suf]
    if suf in ("শ", "শত", "শো") and n < 100: return [N[n] + "শো"]
    if suf in ("শরও",) and n < 100: return [N[n] + "শোরও"]
    if suf == "শে": return [w + "ে" if w.endswith("শ") else w + "শে"]
    if suf == "এ": return [f + x for f in forms for x in ("ে", " এ", "তে")]
    if suf == "র": return [f + x for f in forms for x in ("র", "ের", " এর")]
    if any(suf.startswith(a) for a in ATTACH) and not suf.startswith("জন") and not suf.startswith("রং"): return [f + suf for f in forms]
    return [f + " " + suf for f in forms]


NUM = re.compile("([0-9]+(?:,[0-9]{2,3})*,[0-9]{3}(?![0-9])|[0-9]+)(?:[.]([0-9]+))?(?:[’'‘-]?([ঀ-৿]+))?([ ]?[%％])?")


def variants(text, cap=400):
    """All ways to say the text's numbers (first = most usual); None when it has Latin letters."""
    t = nfc(text).translate(L)
    if re.search("[A-Za-z]", t): return None
    parts, at = [], 0
    for m in NUM.finditer(t):
        gap = t[at:m.start()]
        parts.append([" ", " থেকে "] if re.fullmatch(" ?[-–] ?", gap) and parts else [re.sub("[-–/:]$", " ", gap)])
        whole, frac, suf, pc = m[1].replace(",", ""), m[2], m[3] or "", m[4]
        if frac is not None:
            f = [words(int(whole)) + " দশমিক " + " ".join(N[int(c)] for c in frac)]
            if len(frac) == 2 and frac[0] != "0": f.append(words(int(whole)) + " দশমিক " + N[int(frac)])
            f = [x + ((" " + suf) if suf else "") for x in f]
        else: f = with_suffix(whole, suf)
        if pc: f = [x + p for x in f for p in (" শতাংশ", " পার্সেন্ট", " ভাগ")]
        parts.append(f); at = m.end()
    parts.append([t[at:]])
    return [canon(" ".join("".join(c).split())) for c in itertools.islice(itertools.product(*parts), cap)]


UNIT = "|".join(sorted({N[i] for i in range(1, 100)} | {"এগার", "পনের", "ষোল", "সতের", "আঠার", nfc("ছ"), "দু"}, key=len, reverse=True))
_SHO = re.compile(S + "(" + UNIT + ") ?(?:শো|শত|শ)" + E)
_TEEN = {"এগার": "এগারো", "তের": "তেরো", "পনের": "পনেরো", "ষোল": "ষোলো", "সতের": "সতেরো", "আঠার": "আঠারো"}
_TEENS = re.compile(S + "(" + "|".join(_TEEN) + ")(?=" + E + "|টা|টি|তম|শো)")


def canon(t):
    """One spelling per number word: একশ, এক শত -> একশো; ষোল -> ষোলো."""
    t = nfc(t)
    t = _SHO.sub(lambda m: m[1] + "শো", t)
    return _TEENS.sub(lambda m: _TEEN[m[1]], t)


AMOUNT = re.compile(S + "(?:" + UNIT + "|" + nfc("দেড়|আড়াই|সাড়ে") + ")(?: ?(?:শো|শত|শ)" + E + "| (?:হাজার|লাখ|লক্ষ|কোটি)" + E + ")")
norm = lambda s: bn_normalize(s, mode="asr")


def fold(s):
    s = canon(nfc(norm(s))).replace(" ", "")
    for a, b in (("উনিশশো", "উনিশো"), ("ঊ", "উ"), ("ঁ", ""), ("লক্ষ", "লাখ"), ("ী", "ি"), ("ূ", "ু"), ("ণ", "ন"), ("ও", "ো")): s = s.replace(a, b)
    return s


def ed(a, b):
    q = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        z = [i]
        for j, y in enumerate(b, 1): z.append(min(q[j] + 1, z[-1] + 1, q[j - 1] + (x != y)))
        q = z
    return q[-1]


def cer(ref, hyp): r = fold(ref); return ed(r, fold(hyp)) / max(1, len(r))


def cer_any(ref, hyp):
    """CER with the model's own digits said in any way."""
    return min(cer(ref, v) for v in ((variants(hyp, 24) or [hyp]) if re.search("[0-9০-৯]", hyp) else [hyp]))
