"""Reads a spoken Bangladeshi mobile number from a turn's audio (VOICE_PHONE_STT).

The fine-tuned Bangla Whisper garbles digit strings: 1 of 144 synthesized spoken numbers came out right
(bench/phone_stt.py). When a turn sounds like a phone number, two untuned Whisper models transcribe it too: the
multilingual one is best at English digits ("জিরো ওয়ান"), the Bengali one at Bangla digits ("শূন্য এক"). Each
transcript is aligned with the sounds of the ten digits, allowing only a complete 01[3-9]XXXXXXXX, and the reading both
agree on, else the closest one, replaces the digits in the transcript. The agent still reads the number back before
booking, and a turn with no plausible number keeps its transcript, so the agent asks again.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Callable

log = logging.getLogger(__name__)

DEFAULT_MODELS = ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "mozilla-ai/whisper-large-v3-turbo-bn")
MAX_COST = 0.15       # mean edit cost per digit a reading may have
MAX_AUDIO_S = 25.0
READ_TIMEOUT_S = 1.5   # the untuned multilingual model sometimes loops on Bangla: do not make the caller wait for it
SR = 16000
UNCLEAR = "(নম্বরটি স্পষ্ট শোনা যায়নি)"   # in place of digits no model could read as a mobile number

SOUNDS = {
    "0": ["শূন্য", "শুনন", "জিরো", "যিরো"], "1": ["এক", "ওয়ান", "ওআন"], "2": ["দুই", "টু"], "3": ["তিন", "থরি"], "4": ["চার", "ফোর"],
    "5": ["পাচ", "ফাইব"], "6": ["ছয", "সিকস"], "7": ["সাত", "সেবেন"], "8": ["আট", "এইট", "আর"], "9": ["নয", "নাইন"],
}  # fmt: skip
_REPEATS = {"ডাবল": 2, "ডবল": 2, "ট্রিপল": 3}
_FOLD = str.maketrans({"শ": "স", "ষ": "স", "ণ": "ন", "ূ": "ু", "ী": "ি", "ঠ": "ট", "ভ": "ব", "ছ": "স", "ং": "ন", "থ": "ত",
                       "ধ": "ত", "দ": "ত", "ৎ": "ট", "এ": "ে", "ই": "ি", "উ": "ু", "ও": "ো", "আ": "া", "ড": "ট", "ঢ": "ট", "অ": None, "ঁ": None, "্": None, "়": None, "ঃ": None})
_ASCII = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_PHONE_WORD = re.compile(r"নম্বর|নাম্বার|নম্বার|ফোন|মোবাইল")
_WRITTEN = re.compile(r"(?<!\d)01[3-9]\d{8}(?!\d)")
_INF = 1e9


def _fold(text: str) -> str:
    kept = "".join(c for c in unicodedata.normalize("NFD", text)
                   if c in "0123456789" or "BENGALI" in unicodedata.name(c, ""))
    return kept.translate(_FOLD)


_LEXICON = [(digit, _fold(sound)) for digit, sounds in SOUNDS.items() for sound in sounds]


@lru_cache(maxsize=65536)
def _edits(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


@lru_cache(maxsize=4096)
def _digits_in(word: str) -> int:
    """How many digits a folded word clearly holds: written ones, one said, or up to four said run together
    ("সাতাট"); 0 for any other word."""
    written = sum(c.isdigit() for c in word)
    if written or not word:
        return written
    best = {0: (0.0, 0)}   # position -> (cost, digits so far)
    for i in range(len(word)):
        if i not in best or best[i][1] >= 4:
            continue
        cost, count = best[i]
        for _, sound in _LEXICON:
            for size in range(max(1, len(sound) - 1), len(sound) + 2):
                if i + size <= len(word):
                    step = cost + _edits(word[i:i + size], sound) / len(sound)
                    if step < best.get(i + size, (_INF, 0))[0]:
                        best[i + size] = (step, count + 1)
    cost, count = best.get(len(word), (_INF, 0))
    return count if count and cost / count <= 0.2 else 0


def digit_words(text: str) -> int:
    """How many digits text writes or says, counting only words that clearly are digits."""
    words = re.findall(r"[^\s,।.\-]+", text.translate(_ASCII))
    return sum(_digits_in(_fold(w)) for w in words if w != "আর")   # "আর": "and", only a misheard আট in a number


def _expand_repeats(words: list[str]) -> list[str]:
    out: list[str] = []
    times = 1
    for word in words:
        if word in _REPEATS:
            times = _REPEATS[word]
            continue
        out.extend([word] * times)
        times = 1
    return out


def read_number(text: str, max_cost: float = MAX_COST) -> tuple[str | None, float]:
    """(the best 01[3-9]XXXXXXXX reading of a transcript, its mean cost per digit), or (None, cost). The number starts
    at a word and runs to the end, or to words that are not digits."""
    if written := _WRITTEN.search(text.translate(_ASCII)):
        return written.group(), 0.0
    words = _expand_repeats(re.findall(r"[^\s,।.\-]+", text.translate(_ASCII)))
    folded = [w for w in map(_fold, words) if w]
    joined, starts = "", []
    for w in folded:
        starts.append(len(joined))
        joined += w
    ends = {}
    for k, at in enumerate([*starts[1:], len(joined)]):
        rest = folded[k + 1:]
        if not any(_digits_in(w) for w in rest):
            ends[at] = True
    best: tuple[str | None, float] = (None, _INF)
    for start in starts:
        number, cost = _align(joined, start, ends)
        if cost < best[1]:
            best = number, cost
    return best if best[1] <= max_cost else (None, best[1])


def _align(text: str, start: int, ends: dict) -> tuple[str | None, float]:
    """The 11-digit reading of text[start:], or None when 9, 10 or 12 digits fit the sounds better: a number said with
    a digit missing must be asked again, not completed."""
    n = len(text)
    layers: list[dict[int, tuple[float, str]]] = [{start: (0.0, "")}] + [{} for _ in range(12)]
    for k in range(12):
        for i, (cost, number) in layers[k].items():
            steps = []
            if i < n and text[i].isdigit():
                steps.append((i + 1, text[i], 0.0))
            else:
                for digit, sound in _LEXICON:
                    for size in range(max(1, len(sound) - 2), len(sound) + 3):
                        piece = text[i:i + size]
                        if len(piece) == size and not any(c.isdigit() for c in piece):
                            steps.append((i + size, digit, _edits(piece, sound) / len(sound)))
            for j, digit, step in steps:
                if step > 0.75 or (k == 0 and digit != "0") or (k == 1 and digit != "1") or (k == 2 and digit in "012"):
                    continue
                if k == 0 and step > 0.5:
                    continue
                if cost + step < layers[k + 1].get(j, (_INF, ""))[0]:
                    layers[k + 1][j] = (cost + step, number + digit)
    fits = {k: min(((cost, number) for j, (cost, number) in layers[k].items() if j in ends), default=(_INF, ""))
            for k in (9, 10, 11, 12)}
    cost, number = fits[11]
    if cost >= _INF or any(fits[k][0] <= cost for k in (9, 10, 12)):
        return None, _INF
    return number, cost / 11


def vote(readings: list[tuple[str | None, float]]) -> str | None:
    """The number most readings agree on, else the one with the lowest cost; None without a reading."""
    found = [(n, c) for n, c in readings if n]
    if not found:
        return None
    votes = Counter(n for n, _ in found)
    return max(found, key=lambda x: (votes[x[0]], -x[1]))[0]


def may_be_phone(text: str, awaiting: bool) -> bool:
    """Whether a transcript is worth reading as a phone number: many digits, a phone word, or, once the agent has
    asked for the number, any two digits."""
    digits = digit_words(text)
    return digits >= 6 or (bool(_PHONE_WORD.search(text)) and digits >= 1) or (awaiting and digits >= 2)


def with_number(text: str, number: str) -> str:
    """The transcript with its garbled digits replaced by number: what was said before them is kept."""
    words = text.split()
    head: list[str] = []
    for word in words:
        if not _PHONE_WORD.search(word) and digit_words(word):
            break
        head.append(word)
    return " ".join([*head, number])


class PhoneReader:
    """The untuned models, shared by the call slots. transcribers: callables audio -> text (tests pass fakes)."""

    def __init__(self, transcribers: list[Callable]) -> None:
        self._transcribers = transcribers
        self._pool = ThreadPoolExecutor(max_workers=max(1, 3 * len(transcribers)), thread_name_prefix="phone-stt")

    @classmethod
    def load(cls, models: tuple[str, ...], device: str = "cuda") -> "PhoneReader":
        return cls([_whisper(m, device) for m in models])

    def read(self, audio) -> str | None:
        """The mobile number spoken in audio (float32, 16 kHz), or None."""
        if audio is None or not len(audio) or len(audio) > MAX_AUDIO_S * SR:
            return None
        started = time.perf_counter()
        jobs = [self._pool.submit(t, audio) for t in self._transcribers]
        readings = []
        for job in jobs:
            left = max(0.0, started + READ_TIMEOUT_S - time.perf_counter())
            try:
                readings.append(read_number(job.result(timeout=left)))
            except TimeoutError:
                log.info("a phone-number transcription took too long (a repetition loop?); going on without it")
            except Exception:
                log.warning("a phone-number transcription failed", exc_info=True)
        number = vote(readings)
        log.info("phone number %s in %d ms", "read" if number else "not found", (time.perf_counter() - started) * 1000)
        return number

    def fix(self, text: str, audio, awaiting: bool) -> str:
        """The transcript with the spoken number in place of its garbled digits, or unchanged."""
        if not may_be_phone(text, awaiting):
            return text
        if audio is None or not len(audio):
            return text
        number = self.read(audio)
        if number:
            return with_number(text, number)
        # The call's own STT garbles digits into other plausible numbers: a number nobody could read is asked again.
        return with_number(text, UNCLEAR) if digit_words(text) >= 5 else text

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._transcribers = []


def _whisper(model: str, device: str) -> Callable:
    """One model behind the same decoding as the call's STT (model-specification/STT/whisper-specs.md P1-P4): the 440
    token cap (max_length 880, never max_new_tokens: Bangla needs about 3 tokens per letter) and windows of at most
    10 s split at pauses, so the digit groups after a pause are not dropped."""
    from voicebot.bn import whisper_fixes
    from voicebot.bn.ct2 import ensure_ct2, needs_conversion

    whisper_fixes.install()   # loads torch first, too
    from faster_whisper import BatchedInferencePipeline, WhisperModel
    converted = "faster-whisper" in model   # a repo that already holds CTranslate2 weights
    path = model if converted or not needs_conversion(model) else ensure_ct2(model)
    pipeline = BatchedInferencePipeline(WhisperModel(path, device=device,
                                                     compute_type="int8_float16" if device == "cuda" else "int8"))
    lock = threading.Lock()

    def transcribe(audio) -> str:
        with lock:
            segments, _ = pipeline.transcribe(audio, language="bn", beam_size=5, batch_size=16, vad_filter=True)
            return " ".join(s.text.strip() for s in segments)
    return transcribe
