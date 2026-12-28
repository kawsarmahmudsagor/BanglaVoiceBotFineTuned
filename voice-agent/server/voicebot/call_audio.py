"""One conversation's sound as a stereo FLAC next to its transcript in logs/conversations/: the customer on the left,
the bot on the right, on the call's own clock (pauses and reply delays are the real ones, up to the network's delay).

BrowserAudio hands over what it receives and sends (its recording attribute). Each hand-over only queues the bytes; a
thread per recording lays them out in time and writes the file, so a slow or full disk never holds up a call. The bot's
audio is sent faster than it plays: it is placed where the browser plays it, and what an interruption cut is removed.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

MIC_RATE = 16000
HOLD_S = 10.0       # audio this recent can still change (an interruption, a late burst), so it is not written yet
LATE_S = 0.3        # the mic this far behind the clock was off: silence is put in; less is network jitter
MAX_IDLE_S = 30.0   # a longer time without any audio (mic off, nothing played) is shortened to this
MAX_HOURS = 3.0     # a tab left open must not fill the disk
_CUT, _STOP, _SAVE = "cut", "stop", "save"


class _Track:
    """One channel: the samples not yet written, and where they start."""

    def __init__(self) -> None:
        self.base, self.buf = 0, bytearray()

    @property
    def end(self) -> int:
        return self.base + len(self.buf) // 2

    def pad(self, at: int) -> None:
        self.buf.extend(bytes(2 * max(0, at - self.end)))

    def truncate(self, at: int) -> None:
        del self.buf[2 * max(0, at - self.base):]

    def take(self, at: int) -> np.ndarray:
        self.pad(at)
        n = 2 * (at - self.base)
        out = np.frombuffer(bytes(self.buf[:n]), dtype="<i2")
        del self.buf[:n]
        self.base = at
        return out


class _Resampler:
    """One stream of int16 chunks from rate a to rate b (windowed sinc; numpy only, soxr is not in every venv)."""

    def __init__(self, a: int, b: int) -> None:
        self._step, self._cut = a / b, min(1.0, b / a)
        self._half = int(np.ceil(16 / self._cut))
        self._x, self._pos = np.zeros(self._half), float(self._half)

    def __call__(self, pcm: bytes) -> bytes:
        x, half = np.concatenate((self._x, np.frombuffer(pcm, dtype="<i2"))), self._half
        n = max(0, int(np.ceil((len(x) - half - self._pos) / self._step)))
        at = self._pos + self._step * np.arange(n)
        i = np.floor(at).astype(int)[:, None] + np.arange(1 - half, half + 1)
        d = at[:, None] - i
        y = (x[i] * self._cut * np.sinc(self._cut * d) * (0.5 + 0.5 * np.cos(np.pi * d / half))).sum(axis=1)
        self._pos += n * self._step
        used = max(0, min(int(self._pos) - half, len(x)))
        self._x, self._pos = x[used:], self._pos - used
        return np.clip(np.rint(y), -32768, 32767).astype("<i2").tobytes()


class Timeline:
    """Places both sides on one clock. t is in seconds on any steady clock; write gets (n, 2) int16 blocks in order."""

    def __init__(self, rate: int, write: Callable[[np.ndarray], None]) -> None:
        self.rate, self._write = rate, write
        self._t0: float | None = None
        self._mic, self._bot = _Track(), _Track()
        self._pad_at = self._pad = 0   # the last silence put into the mic's track
        self._resamplers: dict = {}

    def _now(self, t: float, lead: int = 0) -> int:
        """The sample at t. lead: samples of sound that end at t (they were heard before it)."""
        if self._t0 is None:
            self._t0 = t - lead / self.rate
        idle = int((t - self._t0) * self.rate) - max(self._mic.end, self._bot.end) - int(MAX_IDLE_S * self.rate)
        if idle > 0:
            self._t0 += idle / self.rate
        return max(0, int((t - self._t0) * self.rate))

    def _resample(self, side: str, pcm: bytes, rate: int) -> bytes:
        if rate == self.rate:
            return pcm
        if (side, rate) not in self._resamplers:
            self._resamplers[side, rate] = _Resampler(rate, self.rate)
        return self._resamplers[side, rate](pcm)

    def mic(self, t: float, pcm: bytes, rate: int = MIC_RATE) -> None:
        length = len(pcm) // 2 * self.rate // rate
        pcm = self._resample("mic", pcm[:len(pcm) // 2 * 2], rate)
        late = self._now(t, length) - length - self._mic.end
        if late > LATE_S * self.rate:
            self._pad_at, self._pad = self._mic.end, late
            self._mic.pad(self._mic.end + late)
        elif late < 0 and self._pad and self._pad_at >= self._mic.base:
            # The frames were only held up on the way and now come in a burst: take the silence back out.
            back = min(-late, self._pad)
            i = 2 * (self._pad_at - self._mic.base)
            del self._mic.buf[i:i + 2 * back]
            self._pad -= back
        self._mic.buf.extend(pcm)

    def bot(self, t: float, pcm: bytes, rate: int) -> None:
        pcm = self._resample("bot", pcm[:len(pcm) // 2 * 2], rate)
        self._bot.pad(self._now(t))
        self._bot.buf.extend(pcm)

    def cut(self, t: float) -> None:
        if self._t0 is not None:
            self._bot.truncate(self._now(t))

    def flush(self, t: float) -> None:
        if self._t0 is not None:
            self._out(min(self._now(t) - int(HOLD_S * self.rate), max(self._mic.end, self._bot.end)))

    def finish(self, t: float) -> None:
        if self._t0 is not None:
            self.cut(t)
            self._out(max(self._mic.end, self._bot.end))

    def _out(self, at: int) -> None:
        if at > self._mic.base:
            self._write(np.column_stack((self._mic.take(at), self._bot.take(at))))


class CallRecorder:
    """Records from its first audio until stop(); save() then puts the file beside the transcript, or deletes it when
    there is no transcript (the customer never said anything)."""

    def __init__(self, folder: Path, rate: int = 24000, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._folder, self._rate, self._clock = Path(folder), int(rate), clock
        self._queue: queue.Queue = queue.Queue()
        self._stopped = False
        self.saved = threading.Event()   # set once save() is through
        self.path: Path | None = None
        self._part: Path | None = None
        self._file = None
        threading.Thread(target=self._run, name="call-audio", daemon=True).start()

    # ---------- called from the call's threads: they only queue ----------

    def mic(self, pcm: bytes) -> None:
        if not self._stopped:
            self._queue.put(("mic", self._clock(), bytes(pcm), MIC_RATE))

    def bot(self, pcm: bytes, rate: int) -> None:
        if not self._stopped:
            self._queue.put(("bot", self._clock(), bytes(pcm), int(rate)))

    def cut(self) -> None:
        if not self._stopped:
            self._queue.put((_CUT, self._clock(), None, None))

    def stop(self) -> None:
        """The recording ends here."""
        if not self._stopped:
            self._stopped = True
            self._queue.put((_STOP, self._clock(), None, None))

    disconnected = stop

    def save(self, transcript: Callable[[], Path | None], wait_s: float = 0.0) -> threading.Event:
        """transcript: the text file's path, or None while there is none; asked for up to wait_s."""
        self.stop()
        self._queue.put((_SAVE, transcript, wait_s, None))
        return self.saved

    # ---------- the recording's own thread ----------

    def _open(self):
        import soundfile as sf
        self._folder.mkdir(parents=True, exist_ok=True)
        self._part = self._folder / f".recording-{uuid.uuid4().hex}.flac"
        return sf.SoundFile(str(self._part), "w", samplerate=self._rate, channels=2, format="FLAC", subtype="PCM_16")

    def _write(self, block: np.ndarray) -> None:
        if self._file is None:
            self._file = self._open()
        if self._file.frames < MAX_HOURS * 3600 * self._rate:
            self._file.write(block)

    def _run(self) -> None:
        timeline, failed, flushed = Timeline(self._rate, self._write), False, 0.0
        while True:
            try:
                kind, a, b, c = self._queue.get(timeout=1.0)
            except queue.Empty:
                kind, a, b, c = None, None, None, None
            if kind == _SAVE:
                try:
                    self._save(a, b)
                except Exception:
                    log.exception("saving the conversation's audio failed")
                finally:
                    self.saved.set()
                return
            if failed:
                continue
            try:
                if kind == "mic":
                    timeline.mic(a, b)
                elif kind == "bot":
                    timeline.bot(a, b, c)
                elif kind == _CUT:
                    timeline.cut(a)
                elif kind == _STOP:
                    timeline.finish(a)
                    continue
                if not self._stopped and self._clock() - flushed >= 1.0:
                    flushed = self._clock()
                    timeline.flush(a if a is not None else flushed)
            except Exception:
                failed = True   # what was written so far is still saved
                log.exception("recording the conversation's audio failed; the call goes on without it")

    def _save(self, transcript: Callable[[], Path | None], wait_s: float) -> None:
        if self._file is None:
            return
        self._file.close()
        until = time.monotonic() + wait_s
        while (text := transcript()) is None and time.monotonic() < until:
            time.sleep(0.1)
        if text is None:
            self._part.unlink(missing_ok=True)
            return
        path, n = text.with_suffix(".flac"), 1
        while path.exists():   # the playground's conversation went on after a reconnect
            n += 1
            path = text.with_name(f"{text.stem}_{n}.flac")
        self._part.rename(path)
        self.path = path


class ConversationAudio:
    """The playground's recording: a new file per conversation (Clear, Start call) and per connection. current() is the
    conversation's transcript file (voicebot.conversation_files.ConversationFile)."""

    WAIT_S = 15.0   # the last turn's transcript is written when its reply has ended, which can be after the disconnect

    def __init__(self, folder: Path, current: Callable[[], object]) -> None:
        self._folder, self._current = Path(folder), current
        self._lock = threading.Lock()
        self._recorder: CallRecorder | None = None
        self._transcript = None

    def _get(self, rate: int = 24000) -> CallRecorder:
        with self._lock:
            if self._recorder is None:
                self._recorder, self._transcript = CallRecorder(self._folder, rate), self._current()
            return self._recorder

    def mic(self, pcm: bytes) -> None:
        self._get().mic(pcm)

    def bot(self, pcm: bytes, rate: int) -> None:
        self._get(rate).bot(pcm, rate)

    def cut(self) -> None:
        with self._lock:
            recorder = self._recorder
        if recorder is not None:
            recorder.cut()

    def end(self) -> CallRecorder | None:
        with self._lock:
            recorder, self._recorder = self._recorder, None
            transcript = self._transcript
        if recorder is not None:
            recorder.save(lambda: transcript.path, self.WAIT_S)
        return recorder

    disconnected = end
