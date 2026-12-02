"""Bangla TTS through the tts-playground worker processes (spec §4). The playground's WorkerClient runs the model in
its backend venv (backend/workers/backends/<family>) and its WorkerEngine feeds RealtimeTTS, so every worker fix in
model-specification/TTS/ (IndicF5 T1-T9, Chatterbox, CosyVoice) applies here unchanged. This module adds the Bangla
text path (bn_normalize mode="tts"), worker crash handling, the reference voices and per-sentence timings."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

from app.core.text import bn_normalize
from RealtimeTTS import TextToAudioStream

from voicebot.bn.playground import (REPO, Ref, RefUnavailable, SentenceTiming, WorkerClient, WorkerEngine, WorkerError,
                                    fetch_ref, ref_wav, refs_for, registry, worker_command)
from voicebot.config import REPO_ROOT

log = logging.getLogger(__name__)

LOGS = REPO_ROOT / "logs"  # voice-agent/logs/tts-worker-<family>.log
DEFAULT_SEED = 0
DEFAULT_NFE_STEP = 32
NFE_STEP_MIN, NFE_STEP_MAX = 8, 64  # the playground's F5 steps slider


class BanglaWorkerEngine(WorkerEngine):
    """The playground's WorkerEngine fed Bangla text: each sentence goes through bn_normalize(mode="tts").

    A failed sentence is skipped (synthesize returns False; RealtimeTTS goes on with the next one). A worker that
    dies ends the reply's synthesis: the rest of the reply is skipped and take_crash() reports it once; the next
    reply restarts the worker (load again)."""

    def __init__(self, client: WorkerClient, ckpt: str = "", device: str = "cuda"):
        super().__init__(client)
        self._ckpt, self._device = ckpt, device
        self._closed = False
        self._crash: str | None = None   # this reply's worker crash, until take_crash()
        self._crashed = False            # the worker died during this reply: skip its remaining sentences

    def reset_audio_duration(self) -> None:
        # TextToAudioStream.play() calls this at the start of every reply (BaseEngine.__init__ once too): a Stop
        # of the previous reply no longer drops audio, and a crash belongs to the reply it happened in.
        super().reset_audio_duration()
        self._stopped = False
        self._crashed = False
        self._crash = None

    def synthesize(self, text: str, *args) -> bool:
        normalized = bn_normalize(text, mode="tts").strip()
        if not normalized:
            return True  # nothing to speak: skipped, not an error
        if self._crashed or self._closed:
            return False
        if not self._client.alive():
            try:
                self._client.load(self._ckpt, self._device)
            except (WorkerError, OSError) as exc:
                now = time.perf_counter()
                self.timings_log.append(SentenceTiming(normalized, now, None, now, 0.0, 0.0, str(exc)))
                return self._crash_reply(f"restarting the TTS worker failed: {exc}")
        ok = super().synthesize(normalized, *args)
        if ok or self._closed:
            return ok
        error = self.errors[-1] if self.errors else "synthesis error"
        if not self._client.alive():
            return self._crash_reply(error)
        log.warning("TTS sentence failed and was skipped: %r: %s", normalized, error)
        return False

    def _crash_reply(self, message: str) -> bool:
        log.error("TTS worker failed; the rest of this reply is skipped: %s", message)
        self._crashed = True
        self._crash = message
        return False

    def take_crash(self) -> str | None:
        """The worker failure of the reply just played, once (None: none)."""
        message, self._crash = self._crash, None
        return message

    def shutdown(self) -> None:
        self._closed = True
        self.stop()
        self._client.close()


class WorkerStream(TextToAudioStream):
    """TextToAudioStream over one worker. shutdown() (ModelManager's unload) stops the reply and closes the worker,
    so its VRAM is free before the next model loads. tts_ref / seed / nfe_step: the engine's current request."""

    worker = True

    def __init__(self, engine: BanglaWorkerEngine, entry, **kwargs):
        super().__init__(engine, **kwargs)
        self.entry = entry
        self.tts_ref: str | None = None
        self.seed, self.nfe_step = DEFAULT_SEED, DEFAULT_NFE_STEP
        self._ref: Ref | None = None

    def shutdown(self) -> None:
        self.engine.stop()      # audio still arriving from the worker is dropped
        self.engine.shutdown()  # the worker exits after its current sentence; the synthesis thread then returns
        self.stop()             # joins the play and synthesis threads


def _spawn(family: str) -> WorkerClient:
    return WorkerClient(worker_command(family, REPO), LOGS / f"tts-worker-{family}.log")


def make_worker_stream(entry, settings, *, spawn: Callable[[str], WorkerClient] | None = None) -> WorkerStream:
    """Start the family's worker, load entry.model and pick the default reference (the first of list_refs that is
    available). Raises WorkerError when the load fails (the worker is closed)."""
    from voicebot.tts import _stream_kwargs

    client = (spawn or _spawn)(entry.family)
    try:
        client.load(entry.model, entry.device)
    except BaseException:
        client.close()
        raise
    stream = WorkerStream(BanglaWorkerEngine(client, entry.model, entry.device), entry, **_stream_kwargs(settings))
    for ref in _refs(entry, []):
        try:
            _use(stream, fetch_ref(ref), ref_id(ref))
            break
        except RefUnavailable as exc:
            log.warning("%s", exc)
    else:
        log.warning("no reference voice for TTS %s", entry.slug)
    return stream


# ---------- reference voices (tts-playground/registry.py) ----------

def _registry_entry(e) -> registry.Entry:
    """A catalog entry as the playground's registry Entry. A run's clips: export/refs, else the train dataset's refs
    from prepared_refs.json (registry._prepared_refs), as the playground finds them."""
    run = (e.options or {}).get("run")
    if run is None:
        return registry.Entry(e.label or e.slug, e.family, e.model, None, None)
    refs_dir = e.options.get("refs_dir")
    if refs_dir:
        refs = Path(refs_dir)
    else:
        run_dir = next((p for p in Path(e.model).parents if p.name == run), None)
        refs = registry._prepared_refs(run_dir) if run_dir is not None else None
    return registry.Entry(e.label or e.slug, e.family, e.model, refs, run, e.options.get("dataset"))


def _refs(entry, entries: list) -> list[Ref]:
    others = [_registry_entry(e) for e in entries if e.kind == "tts" and e.engine == "worker"]
    return refs_for(_registry_entry(entry), others)


def ref_id(ref: Ref) -> str:
    if ref.builtin:
        return "builtin"
    if ref.remote is not None:
        return f"docs:{ref.remote.repo or 'url'}:{ref.remote.path}"
    return str(ref.wav)


def list_refs(entry, entries: list) -> list[dict]:
    """The reference voices for entry, in the playground's order: a run's own clips first, then the docs voices (a
    base model: the docs voices, then the runs' clips). Chatterbox also has its built-in voice (id "builtin")."""
    return [{"id": ref_id(r), "label": r.label, "wav": str(r.wav) if r.wav else None, "text": r.text}
            for r in _refs(entry, entries)]


def _use(stream: WorkerStream, ref: Ref | None, rid: str | None) -> None:
    stream._ref, stream.tts_ref = ref, rid
    stream.engine.configure(ref_wav(ref) if ref else "", ref.text if ref else "", stream.seed, stream.nfe_step)


def select_ref(stream: WorkerStream, rid: str, entries: list) -> None:
    """Speak with the reference rid (a list_refs id). ValueError: unknown, or a docs clip that cannot be downloaded."""
    ref = next((r for r in _refs(stream.entry, entries) if ref_id(r) == rid), None)
    if ref is None:
        raise ValueError(f"unknown tts_ref {rid!r}")
    try:
        _use(stream, fetch_ref(ref), rid)
    except RefUnavailable as exc:
        raise ValueError(str(exc)) from exc


def set_nfe_step(stream: WorkerStream, nfe_step: int) -> None:
    stream.nfe_step = int(nfe_step)
    _use(stream, stream._ref, stream.tts_ref)


# ---------- timings ----------

def take_sentence_timings(engine, since_perf: float | None = None) -> list[dict]:
    """The sentences synthesized since the last call (text, synth_ms, audio_s, first_chunk_ms, error); clears the
    engine's log.
    since_perf (time.perf_counter()): drop sentences that started earlier (a previous turn's late sentence)."""
    timings, engine.timings_log = engine.timings_log, []
    if since_perf is not None:
        timings = [t for t in timings if t.start >= since_perf]
    engine.errors = []
    return [{"text": t.text, "synth_ms": round(t.synth_s * 1000),
             "audio_s": round(t.audio_s, 3),
             "first_chunk_ms": None if t.first_chunk is None else round((t.first_chunk - t.start) * 1000),
             "error": t.error} for t in timings]
