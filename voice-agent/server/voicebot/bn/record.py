"""Bangla fields of the turn record (spec: latency comparison). The reference's span names stay unchanged; this adds
which models and settings ran, the streaming-STT chunk timings, the Whisper window log, the TTS sentence timings,
the turn's audio and a GPU sample. turn_extras() is called once per turn, after the reply's audio.play returned."""
from __future__ import annotations

import subprocess
import threading
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from voicebot.config import REPO_ROOT
from voicebot.bn import whisper_fixes

AUDIO_DIR = REPO_ROOT / "logs" / "audio"
SAMPLE_RATE = 16000
_QUERY = ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"]


def _nvidia_smi() -> dict:
    """First GPU's used memory (MB) and utilisation (%); {} when nvidia-smi is missing or fails."""
    try:
        out = subprocess.run(_QUERY, capture_output=True, text=True, timeout=5, check=True).stdout
        mem, util = (float(x) for x in out.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}
    return {"gpu_mem_used_mb": int(mem), "gpu_util_pct": int(util)}


class GpuSampler:
    """Polls the GPU every interval_s on a daemon thread; latest() is the last sample ({} when unavailable or before
    the first one). query is injectable (returns the dict above). The first query runs on the thread right away, so
    start() never waits for nvidia-smi (up to 5 s when it hangs)."""

    def __init__(self, interval_s: float = 1.0, *, query: Callable[[], dict] | None = None):
        self.interval_s = interval_s
        self._query = query or _nvidia_smi
        self._latest: dict = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="gpu-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def latest(self) -> dict:
        return dict(self._latest)

    def _sample(self) -> None:
        try:
            self._latest = dict(self._query() or {})
        except Exception:
            self._latest = {}

    def _run(self) -> None:
        self._sample()
        while not self._stop.wait(self.interval_s):
            self._sample()


def write_turn_audio(audio, directory: Path = AUDIO_DIR) -> str | None:
    """The turn's transcribed audio (recorder.last_transcription_bytes: a float array or int16 PCM bytes) as a 16 kHz
    mono WAV named by the UTC timestamp; the path, or None when there is no audio."""
    if audio is None or len(audio) == 0:
        return None
    if isinstance(audio, (bytes, bytearray)):
        pcm = bytes(audio[: len(audio) // 2 * 2])
    else:
        arr = np.asarray(audio)
        pcm = arr.tobytes() if arr.dtype == np.int16 else (np.clip(arr.astype(np.float32), -1, 1) * 32767).astype(np.int16).tobytes()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".wav")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return str(path)


def turn_extras(*, models=None, stream=None, stt_stream=None, recorder=None, gpu: GpuSampler | None = None,
                since: float = 0.0, tts_since: float | None = None, audio_dir: Path | None = AUDIO_DIR) -> dict:
    """The Bangla fields of one turn record. Call it after the reply's audio.play returned: take_sentence_timings
    swaps the engine's log without a lock. since: wall-clock time the turn's utterance started (window-log filter).
    tts_since: wall-clock time the turn began; a sentence that started earlier belongs to the previous turn (a barge-in
    leaves its in-flight synthesis running past play(), so it logs late) and is dropped."""
    import time as _time
    from voicebot.bn.tts_worker import take_sentence_timings

    cur = models.current if models is not None else {}
    # The streaming transcriber's last decode and its whole audio, taken once: a record with no new decode (a typed
    # turn, a turn after a noise transcript) gets empty STT fields and no WAV, never the previous voice turn's.
    # recorder.last_transcription_bytes is only the last slice the engine decoded (a P7 chunk or the flush), so it is
    # used only without a streaming transcriber.
    if stt_stream is not None and hasattr(stt_stream, "take_turn"):
        last, whole = stt_stream.take_turn()
        last = last or {}
    else:
        last = stt_stream.last_turn() if stt_stream is not None else {}
        whole = getattr(recorder, "last_transcription_bytes", None)
    windows = whisper_fixes.read_windows_since(since)
    engine = getattr(stream, "engine", None)
    perf_since = None if tts_since is None else _time.perf_counter() - (_time.time() - tts_since)
    sentences = (take_sentence_timings(engine, perf_since)
                 if engine is not None and hasattr(engine, "timings_log") else [])
    try:
        wav = write_turn_audio(whole, audio_dir) if audio_dir is not None else None
    except Exception:
        wav = None
    out = {
        "stt_model": cur.get("stt_final"), "tts_model": cur.get("tts"), "llm_model": cur.get("llm"),
        "tts_ref": getattr(stream, "tts_ref", None), "nfe_step": getattr(stream, "nfe_step", None),
        "f5_fast": getattr(stream, "f5_fast", None),
        "stt_chunks": last.get("chunks", []),
        "stt_flush_wait_ms": last.get("flush_wait_ms"), "stt_flush_decode_ms": last.get("flush_decode_ms"),
        "stt_fallback": last.get("fallback"), "stt_error": last.get("error"),
        "stt_windows": windows, "stt_retries": sum(len(w.get("retries") or []) for w in windows),  # every retry that fired, kept or not (each dict has "kept")
        "stt_audio_wav": wav, "tts_sentences": sentences,
        "whisper_max_length": whisper_fixes.MAX_LENGTH, "window_s": whisper_fixes.WINDOW_S,
    }
    if gpu is not None:
        out.update(gpu.latest())
    return out


class RecordExtras:
    """The session's record_extras: called with the turn's start times, it returns the turn's extras; discard() drains
    the TTS timing log and forgets the streaming transcriber's turn for a turn that wrote no record. Both use the live stream/recorder (a model switch replaces
    them)."""

    def __init__(self, *, models, get_stream, get_recorder, stt_stream, gpu, audio_dir: Path | None = AUDIO_DIR):
        self._kw = dict(models=models, stt_stream=stt_stream, gpu=gpu, audio_dir=audio_dir)
        self._get_stream, self._get_recorder = get_stream, get_recorder

    def __call__(self, stt_since: float, turn_since: float) -> dict:
        """stt_since: when the turn's utterance started (its decode windows); turn_since: when the turn began."""
        return turn_extras(stream=self._get_stream(), recorder=self._get_recorder(), since=stt_since,
                           tts_since=turn_since, **self._kw)

    def discard(self) -> None:
        from voicebot.bn.tts_worker import take_sentence_timings
        forget = getattr(self._kw["stt_stream"], "forget", None)
        if callable(forget):
            forget()   # a voice turn with no record (LLM error): its audio must not reach the next record
        engine = getattr(self._get_stream(), "engine", None)
        if engine is not None and hasattr(engine, "timings_log"):
            take_sentence_timings(engine)


make_record_extras = RecordExtras
