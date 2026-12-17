"""RealtimeTTS engine that synthesises through a WorkerClient."""
from __future__ import annotations

import time
from dataclasses import dataclass

import pyaudio
from RealtimeTTS.engines import BaseEngine

from client import WorkerClient, WorkerError


@dataclass
class SentenceTiming:
    text: str
    start: float
    first_chunk: float | None
    end: float
    synth_s: float
    audio_s: float
    error: str | None


class WorkerEngine(BaseEngine):
    def __init__(self, client: WorkerClient):
        self._client = client
        self._ref = {"ref_wav": "", "ref_text": "", "seed": 0, "nfe_step": 32, "fast": True}
        self._next_id = 1
        self._stopped = False
        self.timings_log: list[SentenceTiming] = []
        self.errors: list[str] = []

    def post_init(self) -> None:
        # BaseEngine.__init__ runs after ours and resets engine_name.
        self.engine_name = "tts-playground-worker"

    def configure(self, ref_wav: str, ref_text: str, seed: int, nfe_step: int, fast: bool = True) -> None:
        """fast: F5's bf16 + torch.compile path (worker_f5); other families ignore it."""
        self._ref = {"ref_wav": ref_wav, "ref_text": ref_text, "seed": seed, "nfe_step": nfe_step, "fast": fast}

    def get_stream_info(self):
        return pyaudio.paInt16, 1, self._client.sample_rate

    def synthesize(self, text: str, *args) -> bool:
        req = {"op": "synth", "id": self._next_id, "text": text, **self._ref}
        self._next_id += 1
        start = time.perf_counter()
        first: float | None = None
        synth_s = audio_s = 0.0
        error: str | None = None
        try:
            for kind, payload in self._client.synth(req):
                if kind == "A":
                    if first is None:
                        first = time.perf_counter()
                    if not self._stopped:
                        self.queue.put(payload)
                elif payload.get("ev") == "error":
                    error = payload.get("message") or "synthesis error"
                else:
                    synth_s = float(payload.get("synth_s", 0.0))
                    audio_s = float(payload.get("audio_s", 0.0))
        except WorkerError as exc:
            error = str(exc)
        if error is not None:
            self.errors.append(error)
        self.timings_log.append(SentenceTiming(text, start, first, time.perf_counter(), synth_s,
                                               audio_s, error))
        return error is None

    def stop(self) -> None:
        self._stopped = True

    def reset(self) -> None:
        self.timings_log.clear()
        self.errors.clear()
        self._stopped = False

    def get_voices(self):
        return []

    def set_voice(self, voice) -> None:
        pass
