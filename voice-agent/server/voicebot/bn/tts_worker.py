"""Bangla TTS through the tts-playground worker processes (spec §4). The playground's WorkerClient runs the model in
its backend venv (backend/workers/backends/<family>) and its WorkerEngine feeds RealtimeTTS, so every worker fix in
model-specification/TTS/ (IndicF5 T1-T9, Chatterbox, CosyVoice) applies here unchanged. This module adds the Bangla
text path (bn_normalize mode="tts"), worker crash handling, the reference voices and per-sentence timings."""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable

from app.core.text import bn_normalize
from RealtimeTTS import TextToAudioStream

from voicebot.bn.sh_respell import respell_sh, wants_sh
from voicebot.bn.speech_text import for_f5
from voicebot.bn.playground import (REPO, Ref, RefUnavailable, SentenceTiming, WorkerClient, WorkerEngine, WorkerError,
                                    fetch_ref, ref_wav, refs_for, registry, worker_command)
from voicebot.config import REPO_ROOT

log = logging.getLogger(__name__)

LOGS = REPO_ROOT / "logs"  # voice-agent/logs/tts-worker-<family>.log
DEFAULT_SEED = 0
SEED_ENV = "TTS_SEED"  # another fixed seed for every sentence; the real-estate agent sets 1 (picked by ear, 2026-12-29)
# 16 steps with F5's bf16 + torch.compile path: ~3x faster first audio than 32 steps fp32 at the same Whisper CER and
# no audible difference (2026-12-17, r-30a9e238). The settings panel can go back to 32 steps / fast off for an A/B.
DEFAULT_NFE_STEP = 16
NFE_STEP_MIN, NFE_STEP_MAX = 8, 64  # the playground's F5 steps slider
DEFAULT_F5_FAST = True


def default_seed() -> int:
    """TTS_SEED, read when a model loads; DEFAULT_SEED when unset or not a whole number."""
    raw = os.environ.get(SEED_ENV, "").strip()
    try:
        return int(raw) if raw else DEFAULT_SEED
    except ValueError:
        log.warning("%s=%r is not a whole number; using %d", SEED_ENV, raw, DEFAULT_SEED)
        return DEFAULT_SEED


class BanglaWorkerEngine(WorkerEngine):
    """The playground's WorkerEngine fed Bangla text: each sentence goes through bn_normalize(mode="tts").

    A failed sentence is skipped (synthesize returns False; RealtimeTTS goes on with the next one). A worker that
    dies ends the reply's synthesis: the rest of the reply is skipped and take_crash() reports it once; the next
    reply restarts the worker (load again)."""

    def __init__(self, client: WorkerClient, ckpt: str = "", device: str = "cuda", sh_voices: tuple = (),
                 family: str = "f5"):
        super().__init__(client)
        self.f5 = family == "f5"           # the respellings below were made for F5 and hurt the other models
        self._ckpt, self._device = ckpt, device
        self.sh_voices = tuple(sh_voices)  # TTS_SH_VOICES: voices whose lone স is sent as শ (voicebot.bn.sh_respell)
        self.sh = False                    # the current reference is one of them
        self._closed = False
        self._crash: str | None = None   # this reply's worker crash, until take_crash()
        self._crashed = False            # the worker died during this reply: skip its remaining sentences
        self._one_at_a_time = threading.Lock()   # the worker answers one request at a time

    def reset_audio_duration(self) -> None:
        # TextToAudioStream.play() calls this at the start of every reply (BaseEngine.__init__ once too): a Stop
        # of the previous reply no longer drops audio, and a crash belongs to the reply it happened in.
        super().reset_audio_duration()
        self._stopped = False
        self._crashed = False
        self._crash = None

    def synthesize(self, text: str, *args) -> bool:
        normalized = self._readable(text)
        if not normalized:
            return True  # nothing to speak: skipped, not an error
        if self._crashed or self._closed:
            return False
        if not self._client.alive():
            try:
                self._client.load(self._ckpt, self._device)
            except (WorkerError, OSError) as exc:
                now = time.perf_counter()
                self.timings_log.append(SentenceTiming(text=normalized, start=now, first_chunk=None, end=now,
                                                       synth_s=0.0, audio_s=0.0, error=str(exc)))
                return self._crash_reply(f"restarting the TTS worker failed: {exc}")
        with self._one_at_a_time:
            ok = super().synthesize(normalized, *args)
        if ok or self._closed:
            return ok
        error = self.errors[-1] if self.errors else "synthesis error"
        if not self._client.alive():
            return self._crash_reply(error)
        log.warning("TTS sentence failed and was skipped: %r: %s", normalized, error)
        return False

    def _readable(self, text: str) -> str:
        normalized = bn_normalize(for_f5(text) if self.f5 else text, mode="tts").strip()
        return respell_sh(normalized) if normalized and self.sh else normalized

    def speak_aside(self, text: str) -> bytes:
        """text as s16le PCM in the current voice, outside the reply's own sentences (a quick line). Empty when the
        worker cannot: the next sentence of a reply restarts it."""
        normalized = self._readable(text)
        with self._one_at_a_time:
            if not normalized or self._crashed or self._closed or not self._client.alive():
                return b""
            request = {"op": "synth", "id": self._next_id, "text": normalized, **self._ref}
            self._next_id += 1
            pcm = []
            try:
                for kind, payload in self._client.synth(request):
                    if kind == "A":
                        pcm.append(bytes(payload))
                    elif payload.get("ev") == "error":
                        return b""
            except WorkerError as exc:
                log.warning("a quick line could not be synthesized: %s", exc)
                return b""
        return b"".join(pcm)

    def _crash_reply(self, message: str) -> bool:
        log.error("TTS worker failed; the rest of this reply is skipped: %s", message)
        self._crashed = True
        self._crash = message
        return False

    def set_voice(self, ref_name: str) -> None:
        """The reference now in use (its file stem, "" for none): turns the স -> শ respelling on or off (F5 only)."""
        self.sh = self.f5 and wants_sh(ref_name, self.sh_voices)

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
    so its VRAM is free before the next model loads. tts_ref / seed / nfe_step / f5_fast: the engine's current request."""

    worker = True

    def __init__(self, engine: BanglaWorkerEngine, entry, **kwargs):
        super().__init__(engine, **kwargs)
        self.entry = entry
        self.tts_ref: str | None = None
        self.seed, self.nfe_step = default_seed(), DEFAULT_NFE_STEP
        self.f5_fast = DEFAULT_F5_FAST
        self._ref: Ref | None = None
        # ref_lock guards _ref, tts_ref, nfe_step, f5_fast, ref_seq and engine.configure: tts_ref selections run on their own
        # threads (a docs clip downloads) and set_nfe_step on the caller's, so without it one could write back the
        # other's old values. ref_seq: the latest claimed selection (claim_ref); an older one is dropped.
        self.ref_lock = threading.Lock()
        self.ref_seq = 0

    def greeting(self) -> tuple[str, Path] | None:
        """The current reference clip and its text, played when a call starts (voicebot.greeting). None for a voice
        without one: Chatterbox's built-in voice, a run's model voice, or a clip with no text."""
        with self.ref_lock:
            ref = self._ref
        if ref is None or ref.builtin or getattr(ref, "model_voice", None) or ref.wav is None:
            return None
        text = (ref.text or "").strip()
        return (text, Path(ref.wav)) if text else None

    def shutdown(self) -> None:
        self.engine.stop()      # audio still arriving from the worker is dropped
        self.engine.shutdown()  # the worker exits after its current sentence; the synthesis thread then returns
        self.stop()             # joins the play and synthesis threads


def _spawn(family: str) -> WorkerClient:
    return WorkerClient(worker_command(family, REPO), LOGS / f"tts-worker-{family}.log")


def make_worker_stream(entry, settings, *, spawn: Callable[[str], WorkerClient] | None = None) -> WorkerStream:
    """Start the family's worker, load entry.model and pick the default reference (the first of startup_refs that is
    available). Raises WorkerError when the load fails (the worker is closed)."""
    from voicebot.tts import _stream_kwargs

    client = (spawn or _spawn)(entry.family)
    try:
        client.load(entry.model, entry.device)
    except BaseException:
        client.close()
        raise
    engine = BanglaWorkerEngine(client, entry.model, entry.device, sh_voices=getattr(settings, "tts_sh_voices", ()),
                                family=entry.family)
    stream = WorkerStream(engine, entry, **_stream_kwargs(settings))
    for ref in startup_refs(entry, getattr(settings, "tts_ref", "")):
        try:
            _use(stream, _fetch(ref), ref_id(ref))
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
    return registry.Entry(e.label or e.slug, e.family, e.model, refs, run, e.options.get("dataset"),
                          e.options.get("run_name"))


# The model's own voice when no reference clip is sent (id "builtin"): the provider default (OpenRouter) or a random
# voice (fish-speech S2 Pro).
OPENROUTER_DEFAULT_REF = Ref("Model voice · provider default (no reference clip)", None, "", builtin=True)
FISH_DEFAULT_REF = Ref("Model voice · random (no reference clip)", None, "", builtin=True)
# Engines that clone any clip given with the request: options.refs_dir clips first, the default voice, then every
# clip the worker models offer.
CLONING_ENGINES = {"openrouter": OPENROUTER_DEFAULT_REF, "fish": FISH_DEFAULT_REF}


def _dir_refs(refs_dir: str | None) -> list[Ref]:
    """<name>.wav + <name>.txt pairs in refs_dir (e.g. the long voices for S2 Pro), labelled with their length."""
    d = Path(refs_dir) if refs_dir else None
    if d is None or not d.is_dir():
        return []
    out = []
    for wav in sorted(d.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        text = txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""
        if text:
            secs = registry.clip_seconds(wav)
            out.append(Ref(f"Long voice · {wav.stem}" + (f" ({secs:.1f} s)" if secs else ""), wav, text))
    return out


def _refs(entry, entries: list) -> list[Ref]:
    others = [_registry_entry(e) for e in entries if e.kind == "tts" and e.engine == "worker"]
    refs = refs_for(_registry_entry(entry), others)
    default = CLONING_ENGINES.get(entry.engine)
    if default is None:
        return refs
    return _dir_refs((entry.options or {}).get("refs_dir")) + [default] + refs


def _own_clip(ref: Ref) -> bool:
    return ref.wav is not None and ref.remote is None and not ref.builtin


def startup_refs(entry, wanted: str = "") -> list[Ref]:
    """entry's reference voices in the order a model load tries them.

    wanted (TTS_REF): a clip named by its file stem (the speaker, e.g. "Farhan(premium)") or its path goes first; no
    match logs a warning and keeps the default order. F5: the run's own clips of at most registry.F5_REF_MAX_S go
    before longer ones (F5 cuts a longer reference to 12 s but keeps its whole transcript: garbled speech, as
    r-8561459d's 18 s export reference did). A run whose own clips are all too long still starts with its own voice,
    with a warning: a docs voice is a different speaker, and the Settings dropdown shows the length warning."""
    refs = _refs(entry, [])
    wanted = (wanted or "").strip()
    if wanted:
        hit = next((r for r in refs if _own_clip(r) and wanted in (Path(r.wav).stem, str(r.wav))), None)
        if hit is not None:
            return [hit] + [r for r in refs if r is not hit]
        log.warning("TTS_REF %r matches no reference clip of %s; using the default reference", wanted, entry.slug)
    if entry.family != "f5":
        return refs
    own = [r for r in refs if _own_clip(r)]
    too_long = [r for r in own if registry.ref_warning("f5", r)]
    if own and len(too_long) == len(own):
        log.warning("every reference clip of %s is over %g s (F5 garbles it); pick a shorter one",
                    entry.slug, registry.F5_REF_MAX_S)
        return refs
    return [r for r in refs if not any(r is t for t in too_long)] + too_long


def ref_id(ref: Ref) -> str:
    if ref.builtin:
        return "builtin"
    if ref.remote is not None:
        return f"docs:{ref.remote.repo or 'url'}:{ref.remote.path}"
    return str(ref.wav)


def list_refs(entry, entries: list) -> list[dict]:
    """The reference voices for entry, in the playground's order: a run's own clips first, then the docs voices (a
    base model: the docs voices, then the runs' clips). Chatterbox also has its built-in voice (id "builtin").
    seconds: the clip's length (None until a docs clip is downloaded); warning: an F5 clip over 12 s, else None.
    kind: "model" for a voice the run ships (Chatterbox voices/<speaker>.pt; listed first), else "clip"."""
    return [{"id": ref_id(r), "label": r.label, "wav": str(r.wav) if r.wav else None, "text": r.text,
             "seconds": None if r.model_voice else registry.clip_seconds(r.wav),
             "warning": registry.ref_warning(entry.family, r), "kind": "model" if r.model_voice else "clip"}
            for r in _refs(entry, entries)]


def _use(stream: WorkerStream, ref: Ref | None, rid: str | None) -> None:
    stream._ref, stream.tts_ref = ref, rid
    stream.engine.set_voice(Path(ref.wav).stem if ref is not None and ref.wav is not None and not ref.builtin else "")
    stream.engine.configure(ref_wav(ref) if ref else "", ref.text if ref else "", stream.seed, stream.nfe_step,
                            fast=stream.f5_fast)


_fetch_guard = threading.Lock()
_fetch_locks: dict[str, threading.Lock] = {}


def _fetch(ref: Ref) -> Ref:
    """registry.fetch_ref, one fetch per clip at a time: the playground writes a docs clip's cache file without a lock,
    so two sessions (or two quick picks) downloading the same clip would write it at once. Different clips still
    download in parallel."""
    key = ref_id(ref)
    with _fetch_guard:
        lock = _fetch_locks.setdefault(key, threading.Lock())
    with lock:
        return fetch_ref(ref)


def claim_ref(stream: WorkerStream) -> int:
    """A new tts_ref selection: its sequence number. Every earlier selection still in flight is superseded."""
    with stream.ref_lock:
        stream.ref_seq += 1
        return stream.ref_seq


def is_current(stream: WorkerStream, seq: int) -> bool:
    with stream.ref_lock:
        return stream.ref_seq == seq


def resolve_ref(stream: WorkerStream, rid: str, entries: list) -> Ref:
    """The reference rid (a list_refs id), downloaded if it is a docs clip (may take up to a minute). ValueError:
    unknown, or a docs clip that cannot be downloaded."""
    ref = next((r for r in _refs(stream.entry, entries) if ref_id(r) == rid), None)
    if ref is None:
        raise ValueError(f"unknown tts_ref {rid!r}")
    try:
        return _fetch(ref)
    except RefUnavailable as exc:
        raise ValueError(str(exc)) from exc


def apply_ref(stream: WorkerStream, ref: Ref, rid: str, seq: int | None = None) -> bool:
    """Speak with ref from now on, unless selection seq was superseded by a later claim_ref (False: dropped)."""
    with stream.ref_lock:
        if seq is not None and seq != stream.ref_seq:
            return False
        _use(stream, ref, rid)
        return True


def select_ref(stream: WorkerStream, rid: str, entries: list) -> bool:
    """resolve_ref + apply_ref as one selection (False: a later selection superseded it while it downloaded)."""
    seq = claim_ref(stream)
    return apply_ref(stream, resolve_ref(stream, rid, entries), rid, seq)


def set_nfe_step(stream: WorkerStream, nfe_step: int) -> None:
    with stream.ref_lock:
        stream.nfe_step = int(nfe_step)
        _use(stream, stream._ref, stream.tts_ref)


def set_f5_fast(stream: WorkerStream, on: bool) -> None:
    """F5's bf16 + torch.compile path on or off from the next sentence (off: the fp32 eager path, as before)."""
    with stream.ref_lock:
        stream.f5_fast = bool(on)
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
             "error": t.error, "start_perf": t.start} for t in timings]
