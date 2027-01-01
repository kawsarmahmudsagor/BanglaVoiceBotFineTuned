"""P7: decode chunks while the user speaks, so only the rest is decoded at turn end (ported from
stt-playground/live_stream.py TurnStreamer; see model-specification/STT/whisper-specs.md P7).

RealtimeSTT decodes the whole turn after the turn-end silence, so STT latency grows with the turn length. Here the
recorder still owns capture, VAD and turn end (endpointing is unchanged), but while a turn is recorded a side thread
reads the recorder's frame buffer every POLL_S and commits a chunk when:

1. the speaker paused for at least pause_s (CHUNK_PAUSE_S, capped at PAUSE_CAP of the turn-end silence) after at
   least MIN_CHUNK_S of uncommitted audio: the chunk ends in the pause; or
2. WINDOW_S of audio passed without such a pause: the chunk ends at the quietest 20 ms in the last 2 s, the next
   chunk starts OVERLAP_S earlier, and the words both decoded are removed when joining (whisper_fixes, P3/P4,
   including the mid-word check).

Each chunk is decoded by the recorder's own engine (perform_final_transcription(audio_bytes=...): same model, same
model and worker). At turn end text() waits for the turn without decoding it (wait_audio()), waits for a chunk decode
still in flight and decodes only the uncommitted rest, skipping a rest without speech.

Safety: a failed chunk stops chunking for that turn and its audio is decoded in the flush; a failure in the flush,
a turn whose audio is not the audio the chunks came from (a queued recording, a replaced recorder) or a turn with no
on_recording_start is decoded whole, as RealtimeSTT would. Every on_recording_start starts a new per-turn state (the
replaced one is kept until the next text(): the next recording can start before text() takes its turn, and text() picks
the turn whose chunks match the audio), so a
stale chunk decode that finishes late only writes into the abandoned state.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np

from voicebot.bn.whisper_fixes import OVERLAP_S, SR, WINDOW_S, _quietest_split, join_overlap

log = logging.getLogger(__name__)

CHUNK_PAUSE_S = 0.3
PAUSE_CAP = 0.75  # the chunk pause must stay shorter than the turn-end silence
MIN_CHUNK_S = 1.5  # very short clips decode badly
POLL_S = 0.1
VAD_PAD_MS = 100

Vad = Callable[[np.ndarray, float], "list[tuple[int, int]]"]


def silero_regions(audio: np.ndarray, pause_s: float) -> list[tuple[int, int]]:
    """Silero speech regions; a region only ends after pause_s of silence, so trailing speech runs to the end."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    opts = VadOptions(min_silence_duration_ms=int(pause_s * 1000), speech_pad_ms=VAD_PAD_MS)
    return [(t["start"], t["end"]) for t in get_speech_timestamps(audio, opts)]


def recorder_frames(rec):
    from RealtimeSTT.core.recording_buffers import snapshot_frames

    return snapshot_frames(rec)


def _to_float(frames) -> np.ndarray:
    raw = b"".join(frames)
    return np.frombuffer(raw[: len(raw) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0


def _empty_turn(fallback: bool, error: str | None = None) -> dict:
    return {"chunks": [], "flush_wait_ms": 0, "flush_decode_ms": 0, "fallback": fallback, "error": error}


class _Turn:
    """Chunking state of one recording. Only its own thread changes it until finish() has joined that thread."""

    def __init__(self, rec, pause_s: float, vad: Vad, frames):
        self.rec, self.pause_s, self.vad, self.frames = rec, pause_s, vad, frames
        self.committed = 0            # samples already decoded (minus the overlap after a forced cut)
        self.decoded_end = 0          # end of the last decoded chunk
        self.overlap_next = False
        self.seen = np.zeros(0, dtype=np.float32)   # the audio the last chunk was cut from
        self.chunks: list[dict] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="stt-stream", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def cancel(self) -> None:
        self._stop.set()

    def join(self, timeout: float) -> None:
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout)

    def matches(self, audio: np.ndarray) -> bool:
        """The audio this turn's chunks were cut from starts like audio (trivially true without chunks)."""
        n = min(self.decoded_end, len(audio))
        return not n or np.array_equal(audio[:n], self.seen[:n])

    def _run(self) -> None:
        while not self._stop.wait(POLL_S):
            if not self.rec.is_recording:
                continue
            try:
                audio = _to_float(self.frames(self.rec))
                if self._stop.is_set():
                    return
                cut = self._find_cut(audio)
                if cut:
                    self._decode(audio, *cut)
            except Exception as e:  # noqa: BLE001 - the flush decodes the uncommitted audio again
                log.warning("streaming chunk failed, the rest of the turn is decoded at turn end: %s", e)
                self.error = str(e)
                return

    def _find_cut(self, audio: np.ndarray) -> tuple[int, str] | None:
        """(end sample of the next chunk, reason) or None."""
        u = audio[self.committed:]
        if len(u) < MIN_CHUNK_S * SR:
            return None
        regions = self.vad(u, self.pause_s)
        if not regions:
            return None
        cuts = [(a_end + b_start) // 2 for (_, a_end), (b_start, _) in zip(regions, regions[1:])]
        if len(u) - regions[-1][1] > VAD_PAD_MS * SR // 1000:  # the last region ended: the speaker pauses now
            cuts.append(regions[-1][1])
        cuts = [c for c in cuts if c >= MIN_CHUNK_S * SR]
        if cuts:
            return self.committed + cuts[-1], "pause"
        win, search = int(WINDOW_S * SR), 2 * SR
        if len(u) > win:
            return self.committed + _quietest_split(u, win - search, win), "forced"
        return None

    def _decode(self, audio: np.ndarray, end: int, reason: str) -> None:
        """Decode audio[committed:end]; state moves on only when the decode succeeded."""
        start = self.committed
        clip = np.ascontiguousarray(audio[start:end], dtype=np.float32)
        t0 = time.perf_counter()
        text = (self.rec.perform_final_transcription(audio_bytes=clip) or "").strip()
        ms = round((time.perf_counter() - t0) * 1000)
        self.chunks.append({"start_s": round(start / SR, 2), "end_s": round(end / SR, 2), "reason": reason,
                            "decode_ms": ms, "text": text, "overlap_prev": self.overlap_next})
        self.seen, self.decoded_end = audio, end
        if reason == "forced":
            self.committed, self.overlap_next = max(end - int(OVERLAP_S * SR), start + 1), True
        else:
            self.committed, self.overlap_next = end, False

    def finish(self, audio: np.ndarray) -> tuple[str, dict] | None:
        """Stop chunking, decode the rest of the turn audio; None when the chunks came from other audio."""
        t0 = time.perf_counter()
        self._stop.set()
        self._thread.join()  # waits for a chunk decode in flight
        t1 = time.perf_counter()
        if not self.matches(audio):
            return None
        rest = audio[self.committed:]
        if len(rest) and self.vad(rest, self.pause_s):
            self._decode(audio, len(audio), "flush")
        t2 = time.perf_counter()
        return self._join(), {
            "chunks": [{k: c[k] for k in ("start_s", "end_s", "reason", "decode_ms", "text")} for c in self.chunks],
            "flush_wait_ms": round((t1 - t0) * 1000), "flush_decode_ms": round((t2 - t1) * 1000),
            "fallback": False, "error": self.error}

    def _join(self) -> str:
        text = ""
        for i, c in enumerate(self.chunks):
            t = c["text"]
            if i < len(self.chunks) - 1 and t.endswith((".", "।")) and not t.endswith(".."):
                t = t[:-1]  # a sentence period on a chunk that is not the end of the turn
            text = join_overlap(text, t) if c["overlap_prev"] and text else f"{text} {t}".strip()
        return text


class StreamingTranscriber:
    """Drop-in for recorder.text() in the listen loop. on_recording_start(recorder) must be chained from the
    recorder's on_recording_start callback. vad(audio, pause_s) -> [(start, end)] and frames(recorder) -> PCM16
    frames are injectable for tests."""

    def __init__(self, silence_s: float, *, vad: Vad | None = None, frames=None):
        self.pause_s = min(CHUNK_PAUSE_S, PAUSE_CAP * float(silence_s))
        self.vad = vad or silero_regions
        self.frames = frames or recorder_frames
        self._lock = threading.Lock()   # guards _turn, _prev, _last and _last_audio
        self._turn: _Turn | None = None
        # The turn the latest on_recording_start replaced: the next recording can start (RealtimeSTT's thread)
        # between wait_audio() returning and text() taking the lock, and text() then still needs the previous turn.
        self._prev: _Turn | None = None
        self._last = _empty_turn(False)
        self._last_audio: np.ndarray | None = None   # the whole audio of the last transcribed turn, until taken
        self._fresh = False   # _last belongs to a decode no turn record has taken yet (take_turn)

    def on_recording_start(self, recorder) -> None:
        """A new recording: chunking starts over. Called on RealtimeSTT's thread, so it never blocks."""
        turn = _Turn(recorder, self.pause_s, self.vad, self.frames)
        with self._lock:
            old, self._turn = self._turn, turn
            dropped, self._prev = self._prev, old
        for t in (old, dropped):
            if t is not None:
                t.cancel()   # a decode in flight finishes into the abandoned state; the old one can still finish()
        turn.start()

    def _take_turn(self, recorder, audio: np.ndarray) -> _Turn | None:
        """The turn audio was recorded in: the previous turn if its chunks match the audio (the next recording
        already started), else the current one. The turn taken and any older one are removed."""
        with self._lock:
            cands = [t for t in (self._prev, self._turn) if t is not None and t.rec is recorder]
            if not cands:
                return None
            turn = cands[-1]
            if len(cands) == 2 and cands[0].matches(audio) and not (cands[1].decoded_end and cands[1].matches(audio)):
                turn = cands[0]
            if turn is self._turn:
                self._turn = self._prev = None
            else:
                self._prev = None
            return turn

    def text(self, recorder) -> str:
        """Like recorder.text(): wait for the next turn, then decode only what the chunks did not cover."""
        recorder.interrupt_stop_event.clear()
        recorder.was_interrupted.clear()
        recorder.wait_audio()
        if recorder.is_shut_down or recorder.interrupt_stop_event.is_set():
            if recorder.interrupt_stop_event.is_set():
                recorder.was_interrupted.set()
            self._set_last(_empty_turn(False, "interrupted"))   # no turn: never leave the previous one's record
            self.close(join_timeout=0)   # the aborted recording's turn would otherwise poll on (and be taken later)
            return ""
        audio = np.array(recorder.audio if recorder.audio is not None else [], dtype=np.float32)
        turn = self._take_turn(recorder, audio)
        if turn is None:
            self._set_last(_empty_turn(True), audio)
            return recorder.transcribe() or ""
        start_cb = getattr(recorder, "on_transcription_start", None)
        if start_cb and start_cb(audio.copy()):   # what recorder.transcribe() does: a truthy return aborts
            turn.cancel()
            self._set_last(_empty_turn(False, "aborted"))   # never leave the previous turn's record in place
            return ""
        try:
            done = turn.finish(audio)
        except Exception as e:  # noqa: BLE001 - decode the turn whole, as without streaming
            log.exception("streaming decode failed; decoding the whole turn")
            done = None
            self._set_last(_empty_turn(True, str(e) if not turn.error else f"{turn.error}; {e}"), audio)
        else:
            if done is None:
                self._set_last(_empty_turn(True, turn.error), audio)
        if done is None:
            return recorder.perform_final_transcription(audio_bytes=audio) or ""
        text, info = done
        if recorder.interrupt_stop_event.is_set():
            recorder.was_interrupted.set()
            self._set_last(_empty_turn(False, "interrupted"))
            return ""
        self._set_last(info, audio)
        return text

    def last_turn(self) -> dict:
        with self._lock:
            return {**self._last, "chunks": [dict(c) for c in self._last["chunks"]]}

    def last_turn_audio(self) -> np.ndarray | None:
        """The whole audio (float32, 16 kHz) the last turn was transcribed from, or None. recorder.last_transcription_bytes
        only holds the last slice decoded (a chunk or the flush), so the turn record takes the audio from here."""
        with self._lock:
            return self._last_audio

    def take_turn(self) -> tuple[dict | None, np.ndarray | None]:
        """(last_turn(), its audio) once per decode: (None, None) when no decode happened since the last take, so a
        record with no new decode (a typed turn, or after forget()) carries no STT fields or audio."""
        with self._lock:
            if not self._fresh:
                return None, None
            self._fresh = False
            audio, self._last_audio = self._last_audio, None
            return {**self._last, "chunks": [dict(c) for c in self._last["chunks"]]}, audio

    def forget(self) -> None:
        """The last turn will get no record (a typed turn follows, or its record was dropped): take_turn() is empty."""
        with self._lock:
            self._fresh = False
            self._last_audio = None

    def take_turn_audio(self) -> np.ndarray | None:
        """last_turn_audio(), once: a later record with no new decode (a typed turn) gets None, not this turn's audio."""
        with self._lock:
            audio, self._last_audio = self._last_audio, None
            return audio

    def discard(self) -> None:
        """The last turn was rejected (another speaker): its chunks and audio are not part of the conversation."""
        with self._lock:
            self._last = {**self._last, "chunks": []}
            self._last_audio = None
            self._fresh = False

    def close(self, join_timeout: float = 2.0) -> None:
        """Stops the chunking threads (mic off, session close). A later on_recording_start starts over."""
        with self._lock:
            turns = [t for t in (self._turn, self._prev) if t is not None]
            self._turn = self._prev = None
        for t in turns:
            t.cancel()
        if join_timeout > 0:
            for t in turns:
                t.join(join_timeout)

    def _set_last(self, info: dict, audio: np.ndarray | None = None) -> None:
        with self._lock:
            self._last, self._last_audio, self._fresh = info, audio, True
