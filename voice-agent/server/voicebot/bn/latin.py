"""Latin words in a reply, written in Bangla script before the TTS speaks them.

The Bangla TTS models were trained on Bangla script only (English loanwords in the training text were respelled:
"Facebook" -> "ফেসবুক"), so a Latin word in a reply is mispronounced. Every reply going to the TTS passes through a
Transliterator; the text shown in the chat and kept in the history is not changed.

A Latin word is looked up in this order, and Latin never reaches the TTS:
1. the table: latin_bn.tsv next to this file (spellings from the TTS dataset's own corrections, then gemma4:26b for
   the words in the LLM datasets and the mock shop) plus the learned table (TRANSLIT_LEARNED);
2. an acronym (all capitals, up to 5 letters, e.g. COD, XL) is spelled letter by letter: সিওডি, এক্সএল;
3. otherwise rough letter-to-sound rules (phonetic), and the word is a miss: logged to TRANSLIT_MISSES and, with
   TRANSLIT_LEARN=live, converted by the LLM (TRANSLIT_MODEL) in the background and added to the learned table, so it is
   exact from the next time on. With TRANSLIT_LEARN=batch (default) "python -m voicebot.bn.latin learn" converts
   the logged misses later, when the GPU is free.

Lookups are dictionary reads (microseconds); nothing here waits for the LLM.
"""
from __future__ import annotations

import json
import logging
import queue
import re
import threading
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Iterator

log = logging.getLogger(__name__)

TABLE = Path(__file__).with_name("latin_bn.tsv")
OPENROUTER_CHAT = "https://openrouter.ai/api/v1/chat/completions"
LATIN_WORD = re.compile(r"[A-Za-z]+")
_HELD_TAIL = re.compile(r"[A-Za-z]+-?$")
BANGLA = re.compile(r"^[ঀ-৿‌‍ ]+$")
#: Independent vowels that begin a Bangla suffix, and their vowel signs: "Course-এ" -> "কোর্সে".
_VOWEL_SIGN = {"এ": "ে", "ই": "ি", "আ": "া", "ও": "ো", "উ": "ু"}
#: The endings -এ and -এর, not a word such as একটি.
_E_ENDING = re.compile(r"এর?(?![ঀ-৿])")
_CONSONANT = re.compile(r"[ক-হড়-য়]$")

LETTERS = {
    "a": "এ", "b": "বি", "c": "সি", "d": "ডি", "e": "ই", "f": "এফ", "g": "জি", "h": "এইচ", "i": "আই", "j": "জে",
    "k": "কে", "l": "এল", "m": "এম", "n": "এন", "o": "ও", "p": "পি", "q": "কিউ", "r": "আর", "s": "এস", "t": "টি",
    "u": "ইউ", "v": "ভি", "w": "ডাবলিউ", "x": "এক্স", "y": "ওয়াই", "z": "জেড",
}


def load_table(path: Path) -> dict[str, str]:
    """word<TAB>bangla per line ('#' starts a comment); keys lower-cased. A missing file is an empty table."""
    table: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return table
    for line in lines:
        if not line.strip() or line.startswith("#") or "\t" not in line:
            continue
        word, bn = line.split("\t", 1)
        if word.strip() and BANGLA.match(bn.strip()):
            table[word.strip().lower()] = bn.strip()
    return table


def append_table(path: Path, items: dict[str, str]) -> None:
    if not items:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for word, bn in items.items():
            f.write(f"{word}\t{bn}\n")


def spell_letters(word: str) -> str:
    return "".join(LETTERS[c] for c in word.lower())


# ---------- last resort: letter-to-sound rules ----------

_DIGRAPHS = [("tch", "চ"), ("sch", "স্ক"), ("tion", "শন"), ("sion", "শন"), ("ch", "চ"), ("sh", "শ"), ("th", "থ"),
             ("ph", "ফ"), ("gh", "গ"), ("ck", "ক"), ("kh", "খ"), ("bh", "ভ"), ("dh", "ধ"), ("qu", "কোয়")]
_CONS = {"b": "ব", "c": "ক", "d": "ড", "f": "ফ", "g": "গ", "h": "হ", "j": "জ", "k": "ক", "l": "ল", "m": "ম",
         "n": "ন", "p": "প", "q": "ক", "r": "র", "s": "স", "t": "ট", "v": "ভ", "x": "ক্স", "z": "জ"}
_VOWELS = [("ee", "ি"), ("ea", "ি"), ("oo", "ু"), ("oa", "ো"), ("ai", "েই"), ("ay", "েই"), ("ou", "াউ"), ("ow", "াউ"),
           ("oi", "য়"), ("a", "া"), ("e", "ে"), ("i", "ি"), ("o", "ো"), ("u", "া")]
_INDEPENDENT = {"া": "আ", "ে": "এ", "ি": "ই", "ো": "ও", "ু": "উ", "েই": "এই", "াউ": "আউ", "য়": "অয়"}


def phonetic(word: str) -> str:
    """A rough Bangla spelling from English letters ("zara" -> "জারা"); only for words no table knows."""
    w = re.sub(r"(.)\1+", r"\1", word.lower())          # doubled letters are said once
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiou":
        # silent final e; it softens a c or g before it ("reference" -> ...স, "change" -> ...জ)
        w = w[:-2] + {"c": "s", "g": "j"}.get(w[-2], w[-2])
    out: list[str] = []
    prev = "start"                                    # start | vowel | cons
    i = 0
    while i < len(w):
        rest = w[i:]
        vowel = next(((k, v) for k, v in _VOWELS if rest.startswith(k)), None)
        if rest[0] == "y" and i > 0 and prev == "cons" and len(rest) == 1:
            vowel = ("y", "ি")
        if vowel:
            k, sign = vowel
            out.append(_INDEPENDENT.get(sign, sign) if prev != "cons" else sign)
            prev, i = "vowel", i + len(k)
            continue
        if rest[0] in "wy" and len(rest) > 1 and rest[1] in "aeiou":
            out.append("ও" if rest[0] == "w" else "ই")
            out.append("য়")
            prev, i = "cons", i + 1
            continue
        cons = next(((k, v) for k, v in _DIGRAPHS if rest.startswith(k)), None)
        if cons is None:
            ch = rest[0]
            if ch == "c" and len(rest) > 1 and rest[1] in "eiy":
                cons = ("c", "স")
            elif ch in _CONS:
                cons = (ch, _CONS[ch])
            else:                                     # w or y in a cluster
                i += 1
                continue
        k, bn = cons
        if prev == "cons" and k not in ("tion", "sion"):
            out.append("্")
        out.append(bn)
        prev = "vowel" if k in ("tion", "sion") or bn.endswith("য়") else "cons"
        i += len(k)
    return "".join(out).replace("্্", "্").strip("্") or spell_letters(word)


# ---------- the converter ----------

class Transliterator:
    def __init__(self, table: dict[str, str] | None = None, *, learned_path: Path | None = None,
                 misses_path: Path | None = None, learner: Callable[[list[str]], dict[str, str]] | None = None,
                 live: bool = False) -> None:
        self.table: dict[str, str] = dict(load_table(TABLE) if table is None else table)
        self.learned_path = learned_path
        if learned_path is not None:
            self.table.update(load_table(learned_path))
        self.misses_path = misses_path
        self.learner = learner
        self.live = bool(live and learner is not None)
        self._missed: set[str] = set()
        self._lock = threading.Lock()
        self._queue: queue.Queue[str] = queue.Queue()
        self._worker: threading.Thread | None = None

    # -- words --
    def word(self, w: str) -> str:
        bn = self.table.get(w.lower())
        if bn is not None:
            return bn
        if w.isupper() and len(w) <= 5:
            return spell_letters(w)
        if len(w) == 1:
            return LETTERS[w.lower()]
        self._miss(w)
        return phonetic(w)

    def _miss(self, w: str) -> None:
        key = w.lower()
        with self._lock:
            if key in self._missed:
                return
            self._missed.add(key)
        if self.misses_path is not None:
            try:
                self.misses_path.parent.mkdir(parents=True, exist_ok=True)
                with self.misses_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"word": key, "guess": phonetic(w)}, ensure_ascii=False) + "\n")
            except OSError as e:
                log.warning("translit: cannot log miss %r: %s", key, e)
        if self.live:
            self._queue.put(key)
            self._ensure_worker()

    def warm(self, words: Iterable[str]) -> int:
        """Queue words no table knows (e.g. the shop's product names at startup); returns how many were new."""
        n = 0
        if self.learned_path is not None:
            self.table.update(load_table(self.learned_path))   # lines corrected by hand since the last time
        for w in words:
            for part in LATIN_WORD.findall(w):
                if part.lower() not in self.table and not (part.isupper() and len(part) <= 5) and len(part) > 1:
                    before = len(self._missed)
                    self._miss(part)
                    n += len(self._missed) > before
        return n

    # -- background learning (TRANSLIT_LEARN=live) --
    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._learn_loop, name="translit-learn", daemon=True)
                self._worker.start()

    def _learn_loop(self) -> None:
        while True:
            batch = [self._queue.get()]
            while len(batch) < 20:
                try:
                    batch.append(self._queue.get(timeout=0.5))
                except queue.Empty:
                    break
            self.learn(batch)

    def learn(self, words: list[str]) -> dict[str, str]:
        """Convert words with the learner, keep the valid answers in the table and the learned file."""
        todo = sorted({w.lower() for w in words if w.lower() not in self.table})
        if not todo or self.learner is None:
            return {}
        try:
            got = self.learner(todo)
        except Exception as e:  # the LLM is down or slow: the rules keep speaking, the words stay misses
            log.warning("translit: learner failed for %d words: %s", len(todo), e)
            with self._lock:
                self._missed.difference_update(todo)   # asked again the next time one comes up
            return {}
        ok = {w: bn for w, bn in got.items() if w in todo and isinstance(bn, str) and BANGLA.match(bn.strip())
              and len(bn) <= 4 * len(w) + 10}          # a spelling, not an explanation
        ok = {w: bn.strip() for w, bn in ok.items()}
        self.table.update(ok)
        if self.learned_path is not None:
            append_table(self.learned_path, ok)
        return ok

    # -- text --
    def convert(self, text: str) -> str:
        out: list[str] = []
        pos = 0
        for m in LATIN_WORD.finditer(text):
            out.append(text[pos:m.start()])
            bn = self.word(m.group())
            pos = m.end()
            if text.startswith("-", pos) and pos + 1 < len(text) and "ঀ" <= text[pos + 1] <= "৿":
                suffix = text[pos + 1]
                pos += 1                              # "bike-টা" -> "বাইকটা"
                if suffix in _VOWEL_SIGN and _CONSONANT.search(bn):
                    bn += _VOWEL_SIGN[suffix]          # "Course-এ" -> "কোর্সে", "bike-এর" -> "বাইকের"
                    pos += 1
                elif suffix == "এ" and _E_ENDING.match(text, pos):
                    bn += "য়ে"                          # after a vowel: "Agargaon-এ" -> "আগারগাঁওয়ে", "Avenue-এর" -> "এভিনিউয়ের"
                    pos += 1
            if text.startswith(".", pos) and (pos + 1 == len(text) or text[pos + 1].isspace()):
                bn += "।"                              # the TTS was trained on "।" sentence ends
                pos += 1
            out.append(bn)
        out.append(text[pos:])
        return "".join(out)

    def streamer(self) -> "_Streamer":
        return _Streamer(self)

    def stream(self, chunks: Iterable[str]) -> Iterator[str]:
        s = self.streamer()
        for chunk in chunks:
            out = s.feed(chunk)
            if out:
                yield out
        out = s.finish()
        if out:
            yield out


class _Streamer:
    """Converts a reply arriving in chunks: a Latin word (and a hyphen after it) at the end of a chunk is held until
    the next chunk shows where it ends."""

    def __init__(self, tr: Transliterator) -> None:
        self.tr = tr
        self.pending = ""

    def feed(self, chunk: str) -> str:
        text = self.pending + chunk
        m = _HELD_TAIL.search(text)
        cut = m.start() if m else len(text)
        self.pending = text[cut:]
        return self.tr.convert(text[:cut]) if cut else ""

    def finish(self) -> str:
        text, self.pending = self.pending, ""
        return self.tr.convert(text) if text else ""


# ---------- Ollama learner ----------

LEARN_SYSTEM = (
    "You write English words in Bangla script, the way a Bangla speaker says them in everyday speech. Do not "
    "translate. Keep the pronunciation of the English word. Acronyms and single letters are spoken letter by letter "
    "and written joined (COD -> সিওডি, USB -> ইউএসবি, XL -> এক্সএল). Place and brand names are written as they are "
    "pronounced. Examples:\n{examples}\nAnswer with one JSON object mapping each given word to its Bangla spelling, "
    "nothing else."
)
EXAMPLE_WORDS = ("payment", "delivery", "confirm", "size", "exchange", "color", "quality", "product", "order",
                 "discount", "original", "brand", "showroom", "pickup", "blue")


def ollama_learner(url: str, model: str, table: dict[str, str], timeout: float = 120.0
                   ) -> Callable[[list[str]], dict[str, str]]:
    examples = "\n".join(f"{w} -> {table[w]}" for w in EXAMPLE_WORDS if w in table)
    system = LEARN_SYSTEM.format(examples=examples)

    def learn(words: list[str]) -> dict[str, str]:
        body = {"model": model, "stream": False, "format": "json", "think": False, "keep_alive": "2m",
                "options": {"temperature": 0, "num_ctx": 4096},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": json.dumps({"words": words}, ensure_ascii=False)}]}
        req = urllib.request.Request(url.rstrip("/") + "/api/chat", json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(json.loads(r.read())["message"]["content"])
        if isinstance(data.get("words"), dict):
            data = data["words"]
        return {str(k).lower(): v for k, v in data.items()}

    return learn


# ---------- OpenRouter learner ----------

CLOUD_NOTE = (" Names of places and people in Bangladesh get their usual Bangla spelling (Gulshan -> গুলশান, Chowdhury "
              "-> চৌধুরী). The words come from property listings and customer calls.")
#: One run of the service never spends more than this on spellings. A word costs about $0.00001.
MAX_SPEND_USD = 0.05


def openrouter_learner(api_key: str, model: str, table: dict[str, str], timeout: float = 30.0,
                       max_spend: float = MAX_SPEND_USD) -> Callable[[list[str]], dict[str, str]]:
    """The learner on an OpenRouter model (TRANSLIT_MODEL such as openai/gpt-6-luna). Stops at max_spend."""
    examples = "\n".join(f"{w} -> {table[w]}" for w in EXAMPLE_WORDS if w in table)
    system = LEARN_SYSTEM.format(examples=examples) + CLOUD_NOTE
    spent = 0.0

    def learn(words: list[str]) -> dict[str, str]:
        nonlocal spent
        if spent >= max_spend:
            raise RuntimeError(f"the spelling budget of ${max_spend} is used up until the next restart")
        body = {"model": model, "max_tokens": 3000, "response_format": {"type": "json_object"},
                "reasoning": {"effort": "low"}, "usage": {"include": True},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": json.dumps({"words": words}, ensure_ascii=False)}]}
        req = urllib.request.Request(OPENROUTER_CHAT, json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            answer = json.loads(r.read())
        cost = float((answer.get("usage") or {}).get("cost") or 0.001)   # no price given: count it high
        spent += cost
        data = json.loads(answer["choices"][0]["message"]["content"])
        if isinstance(data.get("words"), dict):
            data = data["words"]
        got = {str(k).lower(): v for k, v in data.items()}
        log.info("translit: %s spelled %d words for $%.6f: %s", model, len(words), cost, got)
        return got

    return learn


def _learner(s, table: dict[str, str]) -> Callable[[list[str]], dict[str, str]]:
    """TRANSLIT_MODEL with a "/" is an OpenRouter model (needs OPENROUTER_API_KEY), else an Ollama one."""
    key = getattr(s, "openrouter_api_key", "")
    if "/" in s.translit_model and key:
        return openrouter_learner(key, s.translit_model, table)
    return ollama_learner(s.ollama_url, s.translit_model, table)


def from_settings(s) -> Transliterator | None:
    """The session's converter (None with TRANSLIT=false)."""
    if not getattr(s, "translit", True):
        return None
    table = load_table(TABLE)
    learner = _learner(s, table) if s.translit_learn != "off" else None
    return Transliterator(table, learned_path=s.translit_learned, misses_path=s.translit_misses,
                          learner=learner, live=s.translit_learn == "live")


def main(argv: list[str] | None = None) -> int:
    """python -m voicebot.bn.latin learn   -- convert the logged misses with the LLM (TRANSLIT_MODEL)
       python -m voicebot.bn.latin say TEXT -- show what the TTS would get"""
    import argparse

    from voicebot.config import Settings

    p = argparse.ArgumentParser(prog="python -m voicebot.bn.latin")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("learn")
    say = sub.add_parser("say")
    say.add_argument("text")
    a = p.parse_args(argv)
    s = Settings.load()
    table = load_table(TABLE)
    tr = Transliterator(table, learned_path=s.translit_learned, misses_path=None,
                        learner=_learner(s, table))
    if a.cmd == "say":
        print(tr.convert(a.text))
        return 0
    words = []
    if s.translit_misses.exists():
        for line in s.translit_misses.read_text(encoding="utf-8").splitlines():
            try:
                words.append(json.loads(line)["word"])
            except (ValueError, KeyError):
                pass
    words = sorted({w for w in words if w not in tr.table})
    learned: dict[str, str] = {}
    for i in range(0, len(words), 20):
        learned.update(tr.learn(words[i:i + 20]))
    left = [w for w in words if w not in tr.table]
    s.translit_misses.write_text("".join(json.dumps({"word": w}) + "\n" for w in left), encoding="utf-8")
    print(f"learned {len(learned)} of {len(words)} words; {len(left)} left in {s.translit_misses}")
    for w, bn in learned.items():
        print(f"  {w}\t{bn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
