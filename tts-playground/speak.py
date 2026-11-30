"""One timed run of text through RealtimeTTS (TextToAudioStream) backed by a WorkerEngine."""
from __future__ import annotations

import queue
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf
from RealtimeTTS import TextToAudioStream

import runlog
import textsplit
from app.core.text import bn_normalize
from engine import SentenceTiming, WorkerEngine
from protocol import pcm16_to_array

PLAY_KWARGS = dict(
    minimum_sentence_length=10,
    fast_sentence_fragment=False,
    force_first_fragment_after_words=30,
    sentence_silence_duration=0,
    muted=True,
    tokenize_sentences=textsplit.split,
)


@dataclass
class SpeakResult:
    text: str
    normalized: str
    sentences: list[SentenceTiming] = field(default_factory=list)
    first_audio_ms: float | None = None
    total_ms: float = 0.0
    audio_s: float = 0.0
    rtf: float | None = None
    wav_path: Path | None = None
    errors: list[str] = field(default_factory=list)


def _jsonable(v):
    return str(v) if isinstance(v, Path) else v


def _sentence_record(t, t0: float) -> dict:
    """Per-sentence log entry with times in ms relative to the start of the speak."""
    rel = lambda v: None if v is None else round((v - t0) * 1000, 1)  # noqa: E731
    return {"text": t.text, "start_ms": rel(t.start), "first_chunk_ms": rel(t.first_chunk),
            "end_ms": rel(t.end), "synth_s": t.synth_s, "audio_s": t.audio_s, "error": t.error}


class Speaker:
    def __init__(self, engine: WorkerEngine, audio_dir: Path):
        self._engine = engine
        self._audio_dir = Path(audio_dir)
        self._stream = TextToAudioStream(engine, muted=True)

    def run(self, text: str, meta: dict) -> Iterator[np.ndarray | SpeakResult]:
        normalized = bn_normalize(text, mode="tts").strip()
        if not normalized:
            yield SpeakResult(text, normalized, errors=["nothing to speak"])
            return
        self._engine.reset()
        q: queue.Queue = queue.Queue()
        first_at: list[float] = []

        def on_chunk(chunk: bytes) -> None:
            if not first_at:
                first_at.append(time.perf_counter())
            q.put(chunk)

        t0 = time.perf_counter()
        self._stream.feed(normalized)
        self._stream.play_async(on_audio_chunk=on_chunk, **PLAY_KWARGS)
        chunks: list[np.ndarray] = []
        while True:
            try:
                arr = pcm16_to_array(q.get(timeout=0.02))
            except queue.Empty:
                if self._stream.is_playing():
                    continue
                if q.empty():
                    break
                continue
            chunks.append(arr)
            yield arr
        timings = list(self._engine.timings_log)
        # total = last sentence done (spec); the stream-end time only when nothing finished
        total_ms = ((max(t.end for t in timings) if timings else time.perf_counter()) - t0) * 1000
        audio_s = sum(t.audio_s for t in timings)
        synth_s = sum(t.synth_s for t in timings)
        wav_path = None
        if chunks:
            self._audio_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
            wav_path = self._audio_dir / f"{ts}-{meta['slot']}.wav"
            sf.write(wav_path, np.concatenate(chunks), self._engine.get_stream_info()[2])
        res = SpeakResult(
            text=text, normalized=normalized, sentences=timings,
            first_audio_ms=(first_at[0] - t0) * 1000 if first_at else None,
            total_ms=total_ms, audio_s=audio_s,
            rtf=synth_s / audio_s if audio_s else None,
            wav_path=wav_path, errors=list(self._engine.errors),
        )
        runlog.log(
            "speak", **{k: _jsonable(v) for k, v in meta.items()},
            text=text, normalized=normalized, first_audio_ms=res.first_audio_ms,
            total_ms=total_ms, audio_s=audio_s, rtf=res.rtf,
            sentences=[_sentence_record(t, t0) for t in timings], audio_file=_jsonable(wav_path),
            errors=res.errors,
        )
        yield res

    def stop(self) -> None:
        self._stream.stop()
        self._engine.stop()
