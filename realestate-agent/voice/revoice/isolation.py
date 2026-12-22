"""Speaker isolation: the customer is the voice nearest the mic (the original RealEstateAgent's voice_level and turn gate).

The customer sits closest to the mic, so their voice arrives louder than other people talking, a TV, or what is left of
the agent's own voice after echo cancellation. Mic levels differ by 20 dB between a headset and a laptop, so the bar is
set per call: the customer's level is learned from the turns that were answered. Much quieter sound is silenced before
the speech recognizer hears it, a quieter utterance gets no reply, and only speech near the customer's own level
interrupts the agent.

NearVoice takes voicebot.diarizer.Diarizer's place in a session, with three methods of its own that the session looks
for: gate, judge_turn and interrupts. No model, no GPU, no wait. It compares loudness and does not recognize voices:
somebody as loud as the customer counts as the customer. The browser must record without automatic gain control, which
would even the levels out (the ticket tells it, reapp.api.routes_voice).

The original asked an LLM judge before dropping a quiet turn; without one, a customer who moved away from the mic is
let back in by RELEARN_TURNS and REOPEN_S.
"""

import statistics
import threading
from array import array
from collections import deque

import numpy as np

SAMPLE_RATE = 16000
FRAME_SAMPLES = 160   # 10 ms
SILENCE_DBFS = -100.0
SPEECH_FLOOR_DBFS = -70.0   # quieter frames say nothing about a voice's level
TURN_PERCENTILE = 75        # a turn's level: the loud end of its voiced frames
VOICED_DB = 20.0            # frames this far below the turn's loudest 50 ms are gaps, not voice: a short "ok" is mostly gap
KEEP_TURNS = 5              # the customer's level: the median of this many answered turns
MARGIN_DB = 14.0            # a turn this much quieter than the customer is somebody else
SOFT_ANSWER_DB = 8.0        # a short yes or no is often said that much softer
FIRST_TURN_DBFS = -55.0     # the bar for a turn while the customer's level is unknown
GATE_EXTRA_DB = 8.0         # sound this much below the turn's bar never reaches the recognizer
HANGOVER_S = 0.35           # the gate stays open this long after loud sound: word endings, pauses between words
HOLD_S = 0.16               # the silenced audio given back when the gate opens: the soft start of a word
INTERRUPT_MARGIN_DB = 8.0   # interrupting takes speech this near the customer's level
INTERRUPT_DBFS = -35.0      # ... and this loud before the level is known (the greeting)
INTERRUPT_S = 0.3           # ... for this long
RELEARN_TURNS = 3           # after this many ignored turns in a row, that voice is the customer (they moved, or handed over)
REOPEN_S = 5.0              # after this much silenced sound with no turn in between, the gate opens until the next turn

_SOFT_ANSWERS = frozenset("জি জ্বি জ্বী জী হ্যাঁ হ্যা হুম হু না ঠিক আচ্ছা ওকে নিশ্চিত অবশ্যই yes yeah no ok okay".split())


def is_soft_answer(text: str) -> bool:
    words = [w for w in (word.strip(".,!?।\"'") for word in (text or "").lower().split()) if w]
    return 0 < len(words) <= 3 and words[0] in _SOFT_ANSWERS


def dbfs(samples: np.ndarray) -> np.ndarray:
    """RMS level of each row of int16 samples, in dB below full scale."""
    rms = np.sqrt(np.mean(np.square(samples.astype(np.float64)), axis=-1)) / 32768.0
    return np.maximum(SILENCE_DBFS, 20.0 * np.log10(np.maximum(rms, 1e-10)))


def voice_level(levels: np.ndarray) -> float | None:
    """The level somebody spoke at, from the 10 ms levels of their utterance; None when nothing was audible."""
    levels = np.sort(levels[levels >= SPEECH_FLOOR_DBFS])
    if not len(levels):
        return None
    loudest = levels[-min(5, len(levels))]
    return float(np.percentile(levels[levels >= loudest - VOICED_DB], TURN_PERCENTILE))


class NearVoice:
    """One slot's isolator. Speaker 0 is the customer, 1 anybody quieter."""

    mode = "isolation"
    ready = True

    def __init__(self, on_error=None) -> None:
        self._lock = threading.Lock()
        self._reset()

    def _reset(self) -> None:
        self._levels = array("f")   # one level per 10 ms of mic audio since the reset
        self._rest = np.zeros(0, dtype=np.int16)
        self._turns: deque[float] = deque(maxlen=KEEP_TURNS)
        self._ignored = 0
        self._open_for = 0          # samples the gate still lets through
        self._held: deque[bytes] = deque()
        self._silenced = 0          # samples of audible sound silenced since the last turn

    # ---------- the diarizer's life cycle: nothing to load or run ----------

    def load(self) -> None: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def set_mode(self, mode: str) -> None:
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._reset()

    def rtf(self) -> float | None:
        return None

    # ---------- audio ----------

    def feed(self, pcm: bytes) -> None:
        samples = np.frombuffer(pcm, dtype=np.int16, count=len(pcm) // 2)
        with self._lock:
            samples = np.concatenate([self._rest, samples])
            n = len(samples) // FRAME_SAMPLES
            if n:
                self._levels.extend(dbfs(samples[:n * FRAME_SAMPLES].reshape(n, FRAME_SAMPLES)).tolist())
            self._rest = samples[n * FRAME_SAMPLES:]

    def gate(self, pcm: bytes) -> bytes:
        """What the recognizer hears of this mic audio: itself, or silence when it is far quieter than the customer."""
        samples = np.frombuffer(pcm, dtype=np.int16, count=len(pcm) // 2)
        if not len(samples):
            return pcm
        db = float(dbfs(samples))
        with self._lock:
            if db >= self._bar() - GATE_EXTRA_DB or self._silenced >= REOPEN_S * SAMPLE_RATE:
                held = b"".join(self._held)
                self._held.clear()
                self._open_for = int(HANGOVER_S * SAMPLE_RATE)
                return held + pcm
            if self._open_for > 0:
                self._open_for -= len(samples)
                return pcm
            if db >= FIRST_TURN_DBFS - GATE_EXTRA_DB:
                self._silenced += len(samples)
            self._held.append(pcm)
            while sum(map(len, self._held)) > HOLD_S * SAMPLE_RATE * 2:
                self._held.popleft()
            return bytes(len(pcm))

    def position(self) -> int:
        with self._lock:
            return len(self._levels) * FRAME_SAMPLES

    covered = position   # levels are known at once

    # ---------- decisions ----------

    @property
    def customer_level(self) -> float | None:
        with self._lock:
            return self._reference()

    def _reference(self) -> float | None:
        return statistics.median(self._turns) if self._turns else None

    def _bar(self) -> float:
        ref = self._reference()
        return FIRST_TURN_DBFS if ref is None else ref - MARGIN_DB

    def _window(self, start: int, end: int | None) -> np.ndarray:
        stop = None if end is None else -(-end // FRAME_SAMPLES)
        return np.array(self._levels[max(0, start) // FRAME_SAMPLES:stop], dtype=np.float64)

    def judge_turn(self, start: int, end: int, text: str) -> tuple[int | None, str]:
        """Whose utterance the audio [start, end) was (0 the customer, 1 somebody else, None unknown), and why. A
        clear turn teaches the customer's level, so call it once per utterance."""
        with self._lock:
            db, ref = voice_level(self._window(start, end)), self._reference()
            self._silenced = 0
            if db is None:
                return None, "no sound"
            note = f"{db:.0f} dB, " + ("customer not heard yet" if ref is None else f"customer {ref:.0f} dB")
            if db < self._bar():
                if db >= self._bar() - SOFT_ANSWER_DB and is_soft_answer(text):
                    self._ignored = 0
                    return 0, note   # says nothing about the level they talk at
                self._ignored += 1
                if self._ignored < RELEARN_TURNS:
                    return 1, note
                self._turns.clear()
                note += f"; now the customer after {RELEARN_TURNS} turns in a row"
            elif ref is not None and db >= ref + MARGIN_DB:
                self._turns.clear()   # somebody nearer than the voice followed so far: they are the customer
            self._ignored = 0
            self._turns.append(db)
            return 0, note

    def interrupts(self, onset: int) -> bool:
        """Whether the speech since onset has been near the customer's level for INTERRUPT_S. A quiet frame takes back
        half its length, so a dip between words does not start over but a pause does."""
        with self._lock:
            levels, ref = self._window(onset, None), self._reference()
        bar = INTERRUPT_DBFS if ref is None else ref - INTERRUPT_MARGIN_DB
        loud = 0.0
        for db in levels:
            loud = loud + 0.01 if db >= bar else max(0.0, loud - 0.005)
            if loud >= INTERRUPT_S - 1e-6:
                return True
        return False
