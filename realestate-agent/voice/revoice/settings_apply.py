"""The voice settings a slot runs and how a saved change reaches the slots (spec §6.3-§6.5).

AppliedSettings is the dashboard's agent_config voice fields with the .env defaults filled in. The Applier keeps a
settings version: POST /internal/apply loads the saved settings as a new version and, off the request thread, rebuilds
the idle slots now (loading -> idle, or the old session kept on a failed load) and the busy ones when their call ends,
resizes the pool to the VRAM slot plan, and for a local GGUF LLM change drains the pool (new calls get busy) and
restarts the shared llama-server. SlotBuilder and the functions after it are the voicebot side: they build a slot's
VoiceSession and synthesize WAV from a slot's TTS.
"""

from __future__ import annotations

import dataclasses
import io
import logging
import os
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from voicebot.config import Settings
from voicebot.jev.small_models import DEFAULT_QUICK_MODEL

from reapp.services.agent_config_service import ResolvedAgentConfig
from revoice.diarize import TAKEOVER_TURNS, SharedModel, switch_on
from revoice.fillers import Fillers
from revoice.isolation import NearVoice
from revoice.persist import MetricsDispatcher
from revoice.slots import Slot, SlotPool
from voicebot.bn.speech_text import to_speech

log = logging.getLogger(__name__)

DRAIN_END_TEXT = "দুঃখিত, এখন কলটি শেষ করতে হচ্ছে। একটু পরে আবার কল করুন।"
PREVIEW_TEXT = "আসসালামু আলাইকুম, আমি আপনাকে কীভাবে সাহায্য করতে পারি?"
APOLOGY_TEXT = "দুঃখিত, একটু সমস্যা হচ্ছে। আরেকবার বলবেন?"
RESUME_INSTRUCTION = ("[সিস্টেম: গ্রাহক আসলে কিছু বলেননি, শুধু শব্দ হয়েছিল। যেখানে থেমেছিলেন সেখান থেকে এক বা দুই বাক্যে কথাটা "
                      "শেষ করুন; ক্ষমা চাইবেন না, এই বার্তার কথাও বলবেন না।]")
BUSY_DETAIL = "All voice slots are busy"
APOLOGY_WAV = "apology.wav"   # in each slot's logs dir
HEADROOM_MB = 2048
RETRY_MAX_S = 600.0   # the longest back-off between retries of a slot whose build failed or waited
# Measured on the RTX 5090 VM (2026-12-21) for catalog entries whose vram_mb is missing (0) or lower: an F5 worker,
# one faster-whisper copy (with its CUDA context), the fish-speech server at its synthesis peak. A Chatterbox worker
# (2026-12-31, r-0598e16e): 3.7 GB loaded, 5420 MB at the peak of a 17 s sentence; CosyVoice 3: 5.1 GB and 6149 MB.
FAMILY_VRAM_MB = {"f5": 3400, "chatterbox": 5600, "cosyvoice": 6300, "faster-whisper": 2000, "fish": 22000}
DIARIZER_MB = 1000   # the one Nemotron diarizer all slots share (945 MB measured 2026-12-22)
PREVIEW_MAX_CHARS = 300
# The shared llama-server of this service (spec §4): its own port and container so the playground's (8091) can stay
# installed; its --parallel is one llama.cpp slot per call slot (VOICE_SLOTS, service_settings). Context sizing stays
# in the env (LLAMA_CTX).
SERVICE_LLAMA = {"llama_port": 8092, "llama_container": "realestate-llama"}
# voicebot.bn.tts_worker's DEFAULT_NFE_STEP / DEFAULT_F5_FAST (that module needs RealtimeTTS, absent on a PC venv).
DEFAULT_NFE_STEP = 16
DEFAULT_F5_FAST = True
NFE_STEP_MIN, NFE_STEP_MAX = 8, 64
# The dashboard's OpenRouter effort -> voicebot's LLM_REASONING choices.
_REASONING = {"none": "off", "minimal": "off", "low": "low", "medium": "medium", "high": "high"}
# agent_config fields a preview's draft may override.
DRAFT_FIELDS = ("tts_model", "tts_ref", "tts_fast", "tts_nfe_step", "tts_sh_voices")


class SlotsBusy(Exception):
    """No idle slot for a preview."""


@dataclass(frozen=True)
class AppliedSettings:
    stt_model: str
    tts_model: str
    tts_ref: str | None
    tts_fast: bool
    nfe_step: int
    sh_voices: tuple[str, ...]
    llm_model: str
    reasoning: str
    temperature: float
    max_tokens: int
    api_key: str = field(default="", repr=False)   # the OpenRouter key (dashboard, else OPENROUTER_API_KEY)
    barge_in: bool = True      # the caller may interrupt the agent
    jev_enabled: bool = False                     # the Jev pipeline (voicebot.jev); off: the main LLM and the fixed clips
    quick_line_model: str = DEFAULT_QUICK_MODEL   # its lightweight model
    quick_replies: bool = True                    # a short line before the answer: Jev's, or a fixed clip
    speaker_filter: str = "diarization"   # how other voices in the room are ignored: off, diarization or isolation


def from_config(cfg: ResolvedAgentConfig, env: Settings) -> AppliedSettings:
    """The saved settings, each NULL replaced by the voice service's .env default."""
    if cfg.tts_sh_voices is None:
        sh_voices = tuple(env.tts_sh_voices)
    else:
        sh_voices = tuple(v.strip() for v in cfg.tts_sh_voices.split(",") if v.strip())
    return AppliedSettings(
        stt_model=cfg.stt_model or env.stt_final,
        tts_model=cfg.tts_model or env.tts_model,
        tts_ref=cfg.tts_ref or env.tts_ref or None,
        tts_fast=DEFAULT_F5_FAST if cfg.tts_fast is None else cfg.tts_fast,
        nfe_step=DEFAULT_NFE_STEP if cfg.tts_nfe_step is None else cfg.tts_nfe_step,
        sh_voices=sh_voices,
        llm_model=cfg.llm_model or env.llm_model,
        reasoning=_REASONING.get(cfg.reasoning_effort or "", env.llm_reasoning),
        temperature=env.llm_temperature if cfg.temperature is None else cfg.temperature,
        max_tokens=env.llm_max_tokens if cfg.max_output_tokens is None else cfg.max_output_tokens,
        api_key=cfg.api_key or env.openrouter_api_key,
        barge_in=cfg.barge_in_enabled,
        speaker_filter=cfg.speaker_filter,
        jev_enabled=cfg.jev_enabled,
        quick_line_model=cfg.quick_line_model or DEFAULT_QUICK_MODEL,
        quick_replies=cfg.quick_replies_enabled,
    )


def slot_overrides(s: AppliedSettings) -> dict:
    """The voicebot Settings fields of a slot (build_slot overrides). F5 fast/steps are not Settings: configure_stream
    sets them on the built stream."""
    return {"stt_final": s.stt_model, "tts_model": s.tts_model, "tts_ref": s.tts_ref or "",
            "tts_sh_voices": s.sh_voices, "llm_model": s.llm_model, "llm_reasoning": s.reasoning,
            "llm_temperature": s.temperature, "llm_max_tokens": s.max_tokens, "openrouter_api_key": s.api_key}


# A call's exchanges the LLM sees: voicebot's default of 10 forgot the first listings and the caller's name in a long call.
HISTORY_TURNS = 40


# Learns the Bangla spelling of English words no table has (voicebot.bn.latin), in the background.
SPELLING_MODEL = "openai/gpt-6-luna"


def service_settings(env: Settings, slots: int = 3, hedge_ms: int = 0) -> Settings:
    """The env Settings with this service's llama-server port, container and parallel slots (one per call slot), the
    whole call in the LLM's history, and SPELLING_MODEL learning new words unless TRANSLIT_LEARN is set."""
    if not os.environ.get("TRANSLIT_LEARN"):
        env = dataclasses.replace(env, translit_learn="live", translit_model=SPELLING_MODEL)
    base_url = env.llama_base_url
    own = f":{env.llama_port}"
    if base_url.endswith(own):   # derived from LLAMA_PORT, not a LLAMA_BASE_URL of its own: follow the service's port
        base_url = f"{base_url.removesuffix(own)}:{SERVICE_LLAMA['llama_port']}"
    return dataclasses.replace(env, llama_parallel=max(1, slots), llama_base_url=base_url, llm_hedge_ms=hedge_ms,
                               history_turns=max(env.history_turns, HISTORY_TURNS), **SERVICE_LLAMA)


def _entry(entries, kind: str, slug: str):
    return next((e for e in entries if e.kind == kind and e.slug == slug), None)


def _is_local_llm(entries, slug: str) -> bool:
    entry = _entry(entries, "llm", slug)
    return entry is not None and entry.engine == "llamacpp"


def _model_mb(entry) -> int:
    if entry is None:
        return 0
    return max(entry.vram_mb or 0, FAMILY_VRAM_MB.get(entry.family or "", 0))


def slot_mb(entries, s: AppliedSettings) -> int:
    """One slot's VRAM: its TTS + final STT (each slot loads its own): the catalog's vram_mb or the measured family
    figure, whichever is larger; 0 when neither is known."""
    return _model_mb(_entry(entries, "tts", s.tts_model)) + _model_mb(_entry(entries, "stt", s.stt_model))


def slots_budget_mb(entries, s: AppliedSettings, gpu_total_mb: int) -> int:
    """The VRAM the slots may use: the GPU less the local LLM's llama-server, the diarizer and 2 GB headroom."""
    llm = _entry(entries, "llm", s.llm_model)
    llm_mb = llm.vram_mb or 0 if llm is not None and llm.engine == "llamacpp" else 0
    return gpu_total_mb - llm_mb - (DIARIZER_MB if s.speaker_filter == "diarization" else 0) - HEADROOM_MB


def slot_limit(entries, s: AppliedSettings, gpu_total_mb: int, max_slots: int = 3) -> int:
    """How many slots fit: slots_budget_mb over slot_mb. At least 1, at most max_slots."""
    per_slot = slot_mb(entries, s)
    if per_slot <= 0:
        return max(1, max_slots)
    return max(1, min(max_slots, slots_budget_mb(entries, s, gpu_total_mb) // per_slot))


def _never_fits(entries, s: AppliedSettings, gpu_total_mb: int) -> str | None:
    """Why no slot on s can ever load (its TTS + STT alone over the budget left beside the LLM); None when one can."""
    per_slot, budget = slot_mb(entries, s), slots_budget_mb(entries, s, gpu_total_mb)
    if per_slot <= budget:
        return None
    return (f"{s.tts_model} + {s.stt_model} need {per_slot} MB per call, but only {budget} MB of GPU memory is left "
            f"for calls beside {s.llm_model}: pick a lighter TTS or a cloud LLM")


def _close_session(session) -> None:
    if session is None:
        return
    try:
        session.close()
    except Exception:
        log.exception("closing a slot session failed")


class Applier:
    """Applies saved settings to the pool (spec §6.3) and serves previews (§6.5). build(slot_id, settings) makes a
    slot's session; synthesize(session, text, settings) returns WAV bytes from it; restart_llm(shared, settings)
    restarts the shared llama-server on settings.llm_model. Builds run one at a time on the applier's own thread."""

    def __init__(self, pool: SlotPool, shared, env: Settings, load_config: Callable[[], ResolvedAgentConfig], *,
                 applied: AppliedSettings, build: Callable[[int, AppliedSettings], Any],
                 synthesize: Callable[[Any, str, AppliedSettings], bytes] | None = None,
                 restart_llm: Callable[[Any, AppliedSettings], None] | None = None,
                 list_refs: Callable[[Any, list], list[dict]] | None = None,
                 load_entries: Callable[[], list] | None = None,
                 gpu_total_mb: int | None = None, free_mb: Callable[[], int | None] | None = None,
                 max_slots: int = 3, drain_timeout_s: float = 300.0,
                 hangup_wait_s: float = 30.0, poll_s: float = 0.5, retry_s: float = 30.0,
                 learn_words: Callable[[], None] | None = None) -> None:
        self.pool, self.shared, self.env = pool, shared, env
        self._load_config = load_config
        self._learn_words = learn_words
        self._build = build
        self._synthesize = synthesize or make_synthesizer(shared)
        self._restart_llm = restart_llm or restart_llm_server
        self._list_refs = list_refs or _list_refs
        self._load_entries = load_entries or (lambda: _load_entries(shared))
        self._gpu_total_mb = env.gpu_total_mb if gpu_total_mb is None else gpu_total_mb
        self._free_mb = free_mb or gpu_free_mb
        self._max_slots = max_slots
        self._drain_timeout_s, self._hangup_wait_s, self._poll_s = drain_timeout_s, hangup_wait_s, poll_s
        self._lock = threading.Lock()
        self._settings = applied
        self._version = max((s.version for s in pool.slots), default=1)
        self._limit = slot_limit(shared.entries, applied, self._gpu_total_mb, max_slots)
        self._last_error: str | None = None
        self._switching = 0   # local LLM switches queued or waiting for calls to end: slots are rebuilt after them
        # The settings each slot's loaded session was built on (its VRAM, for the build budget below).
        self._built: dict[int, AppliedSettings] = {s.id: applied for s in pool.slots if s.session is not None}
        self._retry_s = retry_s
        self._retry_at: dict[int, float] = {}   # slot id -> when a slot whose build failed or waited is retried
        self._fails: dict[int, int] = {}
        self._reconcile_queued = False
        self._stop = threading.Event()
        self._retrier: threading.Thread | None = None
        self._jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="settings-apply")
        pool.on_release = self._on_release

    @property
    def settings(self) -> AppliedSettings:
        """The settings saved last."""
        with self._lock:
            return self._settings

    # ---------- spellings ----------

    def learn_words(self) -> None:
        """The listings, offers or agency details changed: learns the English words in them, on its own thread."""
        def run() -> None:
            try:
                self._learn_words()
            except Exception:
                log.exception("could not look for new words to spell")
        if self._learn_words is not None:
            threading.Thread(target=run, name="learn-words", daemon=True).start()

    # ---------- apply ----------

    def start(self) -> None:
        """Builds the slots the pool is missing for the current settings, now, one at a time (service startup), then
        retries every retry_s while slots are missing, failed or stale (a build that waited for free GPU memory)."""
        self._reconcile()
        self._retrier = threading.Thread(target=self._retry_loop, name="settings-retry", daemon=True)
        self._retrier.start()

    def apply(self) -> dict:
        """Loads the saved settings as a new version and starts applying them; returns at once with the status."""
        new = from_config(self._load_config(), self.env)
        entries = self.shared.entries
        with self._lock:
            old, self._settings = self._settings, new
            self._version += 1
            self._limit = slot_limit(entries, new, self._gpu_total_mb, self._max_slots)
            self._last_error = _never_fits(entries, new, self._gpu_total_mb)
            self._retry_at.clear(), self._fails.clear()   # new settings are tried at once
            switch = old.llm_model != new.llm_model and (_is_local_llm(entries, old.llm_model)
                                                          or _is_local_llm(entries, new.llm_model))
            if switch:
                self._switching += 1
            version = self._version
        if switch:
            self.pool.draining = True   # before returning: no new call starts on the old LLM
        log.info("applying settings version %d%s", version, " (LLM switch: draining)" if switch else "")
        self._submit(self._apply_job, switch)
        self.learn_words()
        return {"version": version, **self.status()}

    def _submit(self, job: Callable, *args) -> None:
        try:
            self._jobs.submit(self._guarded, job, *args)
        except RuntimeError:   # closed: the service is shutting down
            pass

    def _guarded(self, job: Callable, *args) -> None:
        try:
            job(*args)
        except Exception as exc:
            log.exception("applying settings failed")
            self._record_error(str(exc))

    def _record_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message

    def _apply_job(self, switch: bool) -> None:
        if not switch:
            self._reconcile()
            return
        try:
            self._drain()
            with self._lock:
                settings = self._settings
            log.info("restarting the shared llama-server on %s", settings.llm_model)
            self._restart_llm(self.shared, settings)
        except Exception as exc:
            log.exception("switching the LLM failed")
            self._record_error(f"LLM switch failed: {exc}")
        finally:
            with self._lock:
                self._switching -= 1
                last = self._switching == 0
        if last:   # a later switch still queued rebuilds after its own restart
            try:
                self._reconcile(after_switch=True)
            finally:
                self.pool.draining = False

    def _busy(self) -> bool:
        return any(s.state in ("in_call", "preview") for s in self.pool.slots)

    def _wait_idle(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while self._busy() and time.monotonic() < deadline:
            time.sleep(self._poll_s)

    def _drain(self) -> None:
        """Waits for the live calls to end, at most drain_timeout_s; then each remaining call speaks DRAIN_END_TEXT and
        hangs up (model_switch), and the calls get hangup_wait_s more."""
        self._wait_idle(self._drain_timeout_s)
        for slot in [s for s in self.pool.slots if s.state == "in_call"]:
            hang_up = getattr(slot.call, "hang_up", None)
            if hang_up is None:
                continue
            log.info("slot %d: ending its call for the LLM switch", slot.id)
            try:
                hang_up(DRAIN_END_TEXT, "model_switch")
            except Exception:
                log.exception("slot %d: hang_up failed", slot.id)
        self._wait_idle(self._hangup_wait_s)

    # ---------- reconcile and rebuild (the job thread) ----------

    def _held(self, after_switch: bool) -> bool:
        """An LLM switch is queued or draining: only its own reconcile, after the restart, builds slots (a slot built
        before would keep the old LLM)."""
        with self._lock:
            return self._switching > 0 and not after_switch

    def _backing_off(self, slot: Slot) -> bool:
        with self._lock:
            return self._retry_at.get(slot.id, 0.0) > time.monotonic()

    def _reconcile(self, after_switch: bool = False) -> None:
        """Brings the pool to the current version and slot limit: retires idle slots over the limit, rebuilds stale
        or failed idle slots (not a slot backing off after a failed build), adds missing ones while they fit. Busy
        slots are handled when released (_on_release)."""
        with self._lock:
            self._reconcile_queued = False
        if self._held(after_switch):
            return
        with self._lock:
            limit, version = self._limit, self._version
        while len(self.pool.slots) > limit:
            slot = self.pool.retire_idle()
            if slot is None:
                break
            log.info("slot %d retired (slot limit %d)", slot.id, limit)
            self._close_retired(slot)
        for slot in list(self.pool.slots):
            if self._held(after_switch):
                return
            if ((slot.version < version or slot.state == "failed") and not self._backing_off(slot)
                    and self.pool.reserve(slot)):
                self._rebuild(slot, after_switch)
        while not self._held(after_switch):
            with self._lock:
                limit, settings = self._limit, self._settings
            if len(self.pool.slots) >= limit:
                break
            why = self._no_room_for_another(settings)
            if why:
                log.warning("slot plan: %d of %d slot(s) loaded; %s", len(self.pool.slots), limit, why)
                self._record_error(why)
                break
            self._rebuild(self.pool.add(), after_switch)

    def _no_room_for_another(self, settings: AppliedSettings) -> str:
        """Why one more slot on settings can't load beside the loaded sessions now; "" when it can."""
        never = _never_fits(self.shared.entries, settings, self._gpu_total_mb)
        if never:
            return never
        if not self._fits(settings):
            return "the loaded slots leave no room for another (catalog figures)"
        free = self._free_mb()
        need = slot_mb(self.shared.entries, settings) + HEADROOM_MB
        if free is not None and free < need:
            return f"not enough free GPU memory: {free} MB free, {need} MB needed"
        return ""

    def _loaded_mb(self, exclude: Slot | None = None) -> int:
        """The VRAM of the slot sessions still loaded, but exclude's."""
        entries = self.shared.entries
        with self._lock:
            built = dict(self._built)
        return sum(slot_mb(entries, built[s.id]) for s in list(self.pool.slots)
                   if s is not exclude and s.id in built)

    def _fits(self, settings: AppliedSettings, exclude: Slot | None = None) -> bool:
        """Whether one more slot on settings fits beside the loaded sessions (exclude's not counted), catalog figures."""
        entries = self.shared.entries
        return (self._loaded_mb(exclude) + slot_mb(entries, settings)
                <= slots_budget_mb(entries, settings, self._gpu_total_mb))

    def _clear_error_if_settled(self) -> None:
        """Every slot loaded on the current version and none missing: an earlier wait or failure is over."""
        status = self.pool.status()
        with self._lock:
            settled = (len(status["slots"]) == self._limit
                       and all(s["state"] != "failed" and s["version"] == self._version for s in status["slots"]))
            if settled and not _never_fits(self.shared.entries, self._settings, self._gpu_total_mb):
                self._last_error = None

    def _forget(self, slot: Slot) -> None:
        with self._lock:
            self._built.pop(slot.id, None)

    def _close_retired(self, slot: Slot) -> None:
        """Closes a retired slot's session; its VRAM stops counting once it is closed."""
        _close_session(slot.session)
        self._forget(slot)

    def _failed(self, slot: Slot, message: str) -> None:
        """A build that did not happen or failed: the error is shown and the slot is retried later, backing off."""
        self._record_error(f"slot {slot.id}: {message}")
        with self._lock:
            n = self._fails[slot.id] = self._fails.get(slot.id, 0) + 1
            self._retry_at[slot.id] = time.monotonic() + min(self._retry_s * 2 ** (n - 1), RETRY_MAX_S)
        self.pool.restore(slot)

    def _rebuild(self, slot: Slot, after_switch: bool = False) -> None:
        """Builds a reserved (loading) slot on the current settings; the slot never stays loading."""
        try:
            self._rebuild_reserved(slot, after_switch)
        except BaseException:
            if slot.state == "loading":
                self.pool.restore(slot)
            raise

    def _rebuild_reserved(self, slot: Slot, after_switch: bool) -> None:
        """Never loads a session beside sessions it does not fit with. A slot over the limit is retired instead. The
        old session is kept beside the new one only for the same TTS/STT models when both fit (catalog figures and
        the GPU's free memory); else it is closed first, but only when that makes room. Otherwise the slot keeps its
        old session and waits: the error is shown and it is retried later (a release, the retry timer, an apply)."""
        if self._held(after_switch):
            self.pool.restore(slot)
            return
        with self._lock:
            version, settings, limit = self._version, self._settings, self._limit
            built = self._built.get(slot.id)
        if len(self.pool.slots) > limit and self.pool.retire(slot):
            log.info("slot %d retired (slot limit %d)", slot.id, limit)
            self._close_retired(slot)
            return
        entries = self.shared.entries
        never = _never_fits(entries, settings, self._gpu_total_mb)
        if never:
            self._failed(slot, never)
            return
        if not self._fits(settings, exclude=slot):
            log.info("slot %d: settings version %d waits: the other slots leave no room", slot.id, version)
            self._failed(slot, "the other loaded slots leave no room for it (catalog figures)")
            return
        need = slot_mb(entries, settings) + HEADROOM_MB
        own = slot_mb(entries, built) if built is not None and slot.session is not None else 0
        free = self._free_mb()
        room_now = free is None or free >= need
        room_after_closing = free is None or free + own >= need
        same_models = built is not None and (built.tts_model, built.stt_model) == (settings.tts_model,
                                                                                   settings.stt_model)
        if slot.session is not None and not (same_models and self._fits(settings) and room_now):
            if not room_after_closing:
                log.warning("slot %d: settings version %d waits for free GPU memory", slot.id, version)
                self._failed(slot, f"not enough free GPU memory: {free} MB free, {need} MB needed")
                return
            log.info("slot %d: closing its old session before loading settings version %d", slot.id, version)
            self._forget(slot)
            _close_session(self.pool.unload(slot))
        elif slot.session is None and not room_now:
            self._failed(slot, f"not enough free GPU memory: {free} MB free, {need} MB needed")
            return
        log.info("slot %d: building settings version %d", slot.id, version)
        try:
            session = self._build(slot.id, settings)
        except Exception as exc:
            log.exception("slot %d: building settings version %d failed", slot.id, version)
            self._failed(slot, str(exc))
            return
        old = self.pool.install(slot, session, version)
        with self._lock:
            self._built[slot.id] = settings
            self._retry_at.pop(slot.id, None), self._fails.pop(slot.id, None)
        _close_session(old)
        self._clear_error_if_settled()

    def _on_release(self, slot: Slot) -> None:
        """A call or preview gave the slot back (the releasing thread): retire it if the pool is over its limit, else
        rebuild it if its settings are stale or its session needs a rebuild; then a reconcile, since its VRAM may let
        waiting builds go ahead. Nothing while an LLM switch waits: that rebuilds after the restart."""
        with self._lock:
            limit, version, switching = self._limit, self._version, self._switching
        if switching:
            return
        if len(self.pool.slots) > limit:
            if self.pool.retire(slot):
                log.info("slot %d retired after its call (slot limit %d)", slot.id, limit)
                self._submit(self._close_retired, slot)
        elif (slot.version < version or slot.state == "failed") and not self._backing_off(slot) \
                and self.pool.reserve(slot):
            self._submit(self._rebuild, slot)
        self._queue_reconcile()

    def _queue_reconcile(self) -> None:
        with self._lock:
            if self._reconcile_queued:
                return
            self._reconcile_queued = True
        self._submit(self._reconcile)

    def _retry_loop(self) -> None:
        while not self._stop.wait(self._retry_s):
            status = self.status()
            if status["pending_version"] is not None or any(s["state"] == "failed" for s in status["slots"]):
                self._queue_reconcile()

    # ---------- status, preview, catalog ----------

    def status(self) -> dict:
        status = self.pool.status()
        with self._lock:
            version, limit, error = self._version, self._limit, self._last_error
        stale = any(s["version"] < version for s in status["slots"]) or len(status["slots"]) != limit
        status.update(version=version, pending_version=version if stale else None, last_error=error,
                      slot_limit=limit)
        return status

    def preview_settings(self, draft: dict) -> AppliedSettings:
        """The saved settings with the draft's voice fields laid over them. ValueError: a bad draft."""
        cfg = self._load_config()
        values = {k: draft[k] for k in DRAFT_FIELDS if k in draft}
        _check_draft(values)
        if values.get("tts_model") not in (None, cfg.tts_model) and "tts_ref" not in values:
            values["tts_ref"] = None   # the saved reference belongs to the saved model
        settings = from_config(dataclasses.replace(cfg, **values), self.env)
        if _entry(self.shared.entries, "tts", settings.tts_model) is None:
            raise ValueError(f"unknown TTS model {settings.tts_model!r}")
        return settings

    def preview(self, text: str | None, draft: dict) -> bytes:
        """WAV of text (None: PREVIEW_TEXT) from an idle slot's TTS in the draft settings. SlotsBusy: none idle."""
        text = (text or "").strip() or PREVIEW_TEXT
        if len(text) > PREVIEW_MAX_CHARS:
            raise ValueError(f"preview text is limited to {PREVIEW_MAX_CHARS} characters")
        settings = self.preview_settings(draft or {})
        slot = self.pool.take_for_preview()
        if slot is None:
            raise SlotsBusy(BUSY_DETAIL)
        try:
            return self._synthesize(slot.session, text, settings)
        finally:
            self.pool.release(slot)

    def catalog(self) -> list[dict]:
        """The models the dashboard can pick (realtime STT is not one): slug, kind, label, family, vram_mb, and
        whether the LLM takes a reasoning effort (OpenRouter models)."""
        return [{"slug": e.slug, "kind": e.kind, "label": e.label or e.slug, "family": e.family,
                 "vram_mb": e.vram_mb, "reasoning": e.kind == "llm" and e.engine == "openrouter"}
                for e in self.shared.entries if not (e.kind == "stt" and e.role != "final")]

    def refs(self, model: str) -> list[dict] | None:
        """The reference voices of a TTS model; None: no such TTS model."""
        entry = _entry(self.shared.entries, "tts", model)
        if entry is None:
            return None
        return self._list_refs(entry, list(self.shared.entries))

    def rescan(self) -> list[dict]:
        """Reloads the catalog (new training runs appear); slots built from now on see it."""
        self.shared.entries = list(self._load_entries())
        return self.catalog()

    # ---------- lifetime ----------

    def wait(self, timeout: float | None = 10.0) -> None:
        """Returns when every apply job queued so far (and rebuilds they queue on release) has run."""
        self._jobs.submit(lambda: None).result(timeout)

    def close(self) -> None:
        self._stop.set()
        self._jobs.shutdown(wait=True, cancel_futures=True)


def _check_draft(values: dict) -> None:
    checks = {"tts_model": lambda v: isinstance(v, str) and v,
              "tts_ref": lambda v: v is None or isinstance(v, str),
              "tts_fast": lambda v: v is None or isinstance(v, bool),
              "tts_nfe_step": lambda v: v is None or (isinstance(v, int) and not isinstance(v, bool)
                                                      and NFE_STEP_MIN <= v <= NFE_STEP_MAX),
              "tts_sh_voices": lambda v: v is None or isinstance(v, str)}
    bad = [k for k, v in values.items() if not checks[k](v)]
    if bad:
        raise ValueError(f"invalid draft field(s): {', '.join(bad)}")


# ---------- the voicebot side (not loaded by the tests) ----------

class SlotBuilder:
    """build(slot_id, settings) for the Applier and the pool: one voicebot slot over the shared parts, logging to
    <logs_dir>/slot-<n>/, with no RAG (spec §7.2), the Bangla TTS text hook, the slot's MetricsDispatcher (also the
    call controller's, see dispatcher()), F5 fast/steps and the reference set, and the apology clip synthesized once
    (spec §8: played when a reply's LLM fails twice)."""

    def __init__(self, shared, logs_dir: Path, *, build_slot: Callable | None = None,
                 configure: Callable | None = None, synthesize: Callable[[Any, str], bytes] | None = None,
                 barge_in_ms: int = 400, fillers: bool = True, diarizer: SharedModel | None = None,
                 raw_logs: bool = True) -> None:
        self.shared = shared
        self._barge_in_ms, self._fillers = barge_in_ms, fillers
        self._raw_logs = raw_logs   # False: no transcripts and recordings under slot-<n>/
        self._diarizer = diarizer or SharedModel()
        self.logs_dir = Path(logs_dir)
        self._build_slot = build_slot
        self._configure = configure or configure_stream
        self._synthesize = synthesize or (lambda stream, text: synthesize_wav(stream, text, shared.settings))
        self._dispatchers: dict[int, MetricsDispatcher] = {}
        self._lock = threading.Lock()

    def dispatcher(self, slot_id: int) -> MetricsDispatcher:
        with self._lock:
            return self._dispatchers.setdefault(slot_id, MetricsDispatcher())

    def __call__(self, slot_id: int, settings: AppliedSettings):
        build_slot = self._build_slot
        if build_slot is None:
            from voicebot.slot_parts import build_slot
        logs = self.logs_dir / f"slot-{slot_id}"
        overrides = slot_overrides(settings)
        clips = getattr(self.shared.settings, "clip_record_dir", None)
        if clips is not None:   # CLIP_RECORD_DIR: each slot's benchmark clips apart
            overrides["clip_record_dir"] = Path(clips) / f"slot-{slot_id}"
        session = build_slot(self.shared, logs_dir=logs, overrides=overrides, shop=None,
                             tts_text_hook=to_speech, rag=False, metrics_sink=self.dispatcher(slot_id),
                             turn_files=False, raw_logs=self._raw_logs)   # revoice.call_log writes the calls' files
        try:
            self._configure(session.stream, settings, list(self.shared.entries))
            session.apology_text, session.llm_retries = APOLOGY_TEXT, 1
            session.barge_in_mode = "onset" if settings.barge_in else "off"
            session.barge_in_min_ms = self._barge_in_ms
            session.join_unanswered = True
            session.diarize_calls = settings.speaker_filter in ("diarization", "isolation")
            if settings.speaker_filter == "diarization":
                session.diarizer_factory = self._diarizer.diarizer
                session.diar_first_turn, session.diar_takeover_turns = True, TAKEOVER_TURNS
            elif settings.speaker_filter == "isolation":   # NearVoice itself decides when somebody else takes over
                session.diarizer_factory = NearVoice
            session.resume_instruction = RESUME_INSTRUCTION
            session.quick_replies = settings.quick_replies
            if self._fillers and settings.quick_replies:
                session.tool_filler = Fillers.synthesize(lambda text: self._synthesize(session.stream, to_speech(text)))
            try:
                wav = self._synthesize(session.stream, to_speech(APOLOGY_TEXT))
                path = logs / APOLOGY_WAV
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(wav)
                session.apology_clip = (APOLOGY_TEXT, path)
            except Exception:
                log.warning("slot %d: the apology clip could not be synthesized; the apology is synthesized when "
                            "needed", slot_id, exc_info=True)
            switch_on(session)
        except BaseException:
            _close_session(session)
            raise
        return session


def configure_stream(stream, settings: AppliedSettings, entries: list) -> None:
    """A worker TTS stream on settings' reference (a list_refs id; a speaker name was already matched at load by
    TTS_REF), F5 steps, fast path and স->শ voices. Other TTS streams have none of these."""
    if not getattr(stream, "worker", False):
        return
    from voicebot.bn import tts_worker
    stream.engine.sh_voices = tuple(settings.sh_voices)
    rid = settings.tts_ref
    if rid and rid != stream.tts_ref and rid in {r["id"] for r in tts_worker.list_refs(stream.entry, entries)}:
        tts_worker.select_ref(stream, rid, entries)
    tts_worker.set_f5_fast(stream, settings.tts_fast)
    tts_worker.set_nfe_step(stream, settings.nfe_step)   # also re-reads sh_voices for the current reference


def synthesize_wav(stream, text: str, settings: Settings) -> bytes:
    """text spoken by a TTS stream nobody else is using, as a 16-bit WAV."""
    from voicebot.audio_io import play_kwargs
    from voicebot.tts import output_format

    chunks: list[bytes] = []
    stream.feed(text)
    stream.play(on_audio_chunk=lambda c: chunks.append(c.tobytes() if hasattr(c, "tobytes") else bytes(c)),
                muted=True, **play_kwargs(settings))
    pcm = b"".join(chunks)
    if not pcm:
        raise RuntimeError("the TTS produced no audio")
    fmt = output_format(stream)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(fmt["channels"])
        w.setsampwidth(2)
        w.setframerate(fmt["sample_rate"])
        w.writeframes(pcm)
    return buf.getvalue()


def make_synthesizer(shared) -> Callable[[Any, str, AppliedSettings], bytes]:
    """synthesize(session, text, settings) for previews: the lent slot's own TTS stream set to the draft and set back
    after; a draft TTS model other than the slot's loads beside it for the preview and is closed after."""

    def synthesize(session, text: str, settings: AppliedSettings) -> bytes:
        text = to_speech(text)
        entries = list(shared.entries)
        current = session.models.current.get("tts") if getattr(session, "models", None) is not None else None
        if settings.tts_model != current:
            from voicebot.tts import make_tts
            entry = _entry(entries, "tts", settings.tts_model)
            stream = make_tts(dataclasses.replace(shared.settings, **slot_overrides(settings)), entry=entry)
            try:
                configure_stream(stream, settings, entries)
                return synthesize_wav(stream, text, shared.settings)
            finally:
                try:
                    stream.shutdown()
                except Exception:
                    log.exception("closing the preview TTS failed")
        stream = session.stream
        saved = _stream_settings(stream, settings)
        try:
            configure_stream(stream, settings, entries)
            return synthesize_wav(stream, text, shared.settings)
        finally:
            configure_stream(stream, saved, entries)

    return synthesize


def _stream_settings(stream, base: AppliedSettings) -> AppliedSettings:
    """A worker stream's current reference, steps, fast path and স->শ voices, as settings to set back."""
    if not getattr(stream, "worker", False):
        return base
    return dataclasses.replace(base, tts_ref=stream.tts_ref, nfe_step=stream.nfe_step, tts_fast=stream.f5_fast,
                               sh_voices=tuple(stream.engine.sh_voices))


def restart_llm_server(shared, settings: AppliedSettings) -> None:
    """The shared llama-server on settings.llm_model: the old one is stopped, a new one started for a local model
    (none for an OpenRouter model). Slots built after this use the new entry."""
    from voicebot.llm.llama_server import LlamaServer
    from voicebot.llm.llamacpp_backend import is_cloud
    from voicebot.llm.select import startup_llm

    old, shared.llm_server = shared.llm_server, None
    if old is not None:
        old.close()
    shared.settings = dataclasses.replace(shared.settings, llm_model=settings.llm_model)
    shared.llm_entry = startup_llm(shared.entries, shared.settings)
    if shared.settings.llama_autostart and not is_cloud(shared.llm_entry):
        server = LlamaServer(shared.settings, model=shared.llm_entry)
        server.start()
        shared.llm_server = server


def gpu_free_mb() -> int | None:
    """GPU 0's free memory in MB from nvidia-smi (no CUDA context of our own); None when it cannot be read."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def _list_refs(entry, entries: list) -> list[dict]:
    from voicebot.bn.tts_worker import list_refs
    return list_refs(entry, entries)


def _load_entries(shared) -> list:
    from voicebot.bn.runs import load_entries
    from voicebot.web import CATALOG
    return load_entries(CATALOG, shared.settings.voice_runs_root)
