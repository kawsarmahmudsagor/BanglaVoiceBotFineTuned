"""Shared parts and per-slot sessions (real-estate spec §4): several VoiceSessions ("slots") in one process over one
LLM. build_shared() loads what slots can share (the catalog, the startup LLM entry, one llama-server for a local GGUF,
the GPU sampler, the TTS translit); build_slot() builds one VoiceSession with everything a call needs of its own (LLM
client, ModelManager, STT recorder with its own Whisper, TTS stream, streaming transcriber, turn logs under logs_dir).

The playground (voicebot.web.build_session) is one slot over shared parts that start no server: its backend starts
llama-server itself, so its LLM switch still restarts it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable

from voicebot.bn.record import GpuSampler
from voicebot.catalog import Entry
from voicebot.config import Settings
from voicebot.llm.llama_server import LlamaServer, LlamaServerError

log = logging.getLogger(__name__)

TURNS_JSONL = "turns.jsonl"   # under a slot's logs_dir, with turns.log, turns/<conversation>.log, latency-<date>.jsonl
TURNS_TEXT = "turns.log"      # human-readable copy of turns.jsonl
AUDIO_SUBDIR = "audio"        # the turns' STT audio (voicebot.bn.record)


class ExternalServer:
    """server_factory for a slot's LlamaCppBackend: the shared llama-server already runs, so start() and close() do
    nothing. It takes LlamaServer's constructor arguments; shared: the entry that server serves. One server serves one
    model, so starting another local model (a slot's LLM switch) raises and the backend keeps its model."""

    def __init__(self, settings: Settings, *, model=None, shared: Entry | None = None, **_ignored) -> None:
        self.settings, self.model, self.shared = settings, model, shared

    def start(self) -> None:
        if self.shared is not None and self.model is not None and self.model.slug != self.shared.slug:
            raise LlamaServerError(f"the shared llama-server serves {self.shared.slug}; "
                                   f"{self.model.slug} cannot run beside it")

    def close(self) -> None:
        pass


@dataclass
class SharedParts:
    settings: Settings
    entries: list[Entry]
    llm_entry: Entry | None   # the catalog LLM at startup; None: LLAMA_HF_REPO without a catalog entry
    llm_server: LlamaServer | None   # the shared llama-server (local GGUF, LLAMA_AUTOSTART); None for OpenRouter
    gpu: GpuSampler
    translit: Any

    def close(self) -> None:
        """Stops the GPU sampler and the shared llama-server (idempotent). Close the slots first."""
        from voicebot.web import _safe_call
        _safe_call(self.gpu.stop, "gpu.stop")
        server, self.llm_server = self.llm_server, None
        if server is not None:
            _safe_call(server.close, "llm_server.close")


def build_shared(settings: Settings, *, start_llm_server: bool = True) -> SharedParts:
    """The catalog, the startup LLM entry, one llama-server for a local model (start_llm_server, llamacpp with
    LLAMA_AUTOSTART; none for OpenRouter), the GPU sampler (started by the first slot) and the translit."""
    from voicebot.llm.llamacpp_backend import is_cloud
    from voicebot.web import CATALOG, _build_translit, default_catalog
    from voicebot.bn.runs import load_entries

    s = settings
    entries = load_entries(CATALOG, s.voice_runs_root) if CATALOG.exists() else default_catalog(s)
    log.info("catalog: %s", ", ".join(e.slug for e in entries))
    llm_entry = None
    if CATALOG.exists() and s.llm_backend == "llamacpp":
        from voicebot.llm.select import startup_llm
        llm_entry = startup_llm(entries, s)   # LLM_MODEL, else the entry of LLAMA_HF_REPO (spec 2026-12-09 §4)
    server = None
    if start_llm_server and s.llm_backend == "llamacpp" and s.llama_autostart and not is_cloud(llm_entry):
        log.info("starting the shared llama-server: %s", llm_entry.slug if llm_entry else s.llama_hf_repo)
        server = LlamaServer(s, model=llm_entry)
        server.start()
    try:
        translit = _build_translit(s)
    except BaseException:
        if server is not None:
            server.close()
        raise
    return SharedParts(settings=s, entries=entries, llm_entry=llm_entry, llm_server=server, gpu=GpuSampler(),
                       translit=translit)


def build_slot(shared: SharedParts, *, logs_dir: Path, overrides: dict | None = None, shop=None, tts_text_hook=None,
               rag: bool = True, metrics_sink: Callable[[dict], None] | None = None, turn_files: bool = True,
               raw_logs: bool = True):
    """One VoiceSession over shared: its own LLM client bound to shared.llm_server (ExternalServer), ModelManager,
    recorder, TTS stream and streaming transcriber; turns.jsonl, turns.log, turns/ and audio/ under logs_dir.
    overrides: Settings fields for this slot (stt_final, tts_model, tts_ref, llm_model, ...). shop: the ToolExecutor
    (None: no tools). rag=False: no RagService (no bge-m3). metrics_sink: also gets every turn record, after the
    slot's own logs; its exceptions are logged. turn_files=False: no turns/, conversations/ and latency-<date>.jsonl (the
    caller writes its own); raw_logs=False: no turns.jsonl, turns.log and audio/ either. session.close() closes only the slot's own parts."""
    return _build_slot(shared, logs_dir=Path(logs_dir), overrides=overrides, shop=shop, tts_text_hook=tts_text_hook,
                       rag=rag, metrics_sink=metrics_sink, turn_files=turn_files, raw_logs=raw_logs,
                       server_factory=partial(ExternalServer, shared=shared.llm_entry), owns_shared=False)


def _slot_llm(shared: SharedParts, s: Settings) -> Entry | None:
    """The slot's LLM entry: the shared one, unless overrides named another LLM_MODEL (an OpenRouter model, or the
    model the shared server already serves; ExternalServer refuses any other local one)."""
    if s.llm_model == shared.settings.llm_model or s.llm_backend != "llamacpp" or shared.llm_entry is None:
        return shared.llm_entry
    from voicebot.llm.select import startup_llm
    return startup_llm(shared.entries, s)


def _make_slot_backend(s: Settings, entry, server_factory):
    """server_factory None: make_backend as the playground always did (the backend owns its llama-server)."""
    if server_factory is not None and s.llm_backend == "llamacpp":
        from voicebot.llm.llamacpp_backend import LlamaCppBackend
        return LlamaCppBackend(s, entry, server_factory=server_factory)
    from voicebot.llm.factory import make_backend
    return make_backend(s, entry)


def _build_slot(shared: SharedParts, *, logs_dir: Path, overrides: dict | None, shop, tts_text_hook, rag: bool,
                metrics_sink: Callable[[dict], None] | None, server_factory, owns_shared: bool,
                turn_files: bool = True, raw_logs: bool = True):
    """owns_shared (the playground): the GPU sampler is started and stopped with this session, as before, and its
    close() also closes shared."""
    from voicebot.audio_io import BrowserAudio, ServerAudio, play_kwargs
    from voicebot.bench.clips import clip_callbacks, merge_callbacks
    from voicebot.bn import UNSUPPORTED
    from voicebot.bn.record import make_record_extras
    from voicebot.bn.stream import StreamingTranscriber
    from voicebot.llm.base import GenerationParams
    from voicebot.models import ModelError, ModelManager
    from voicebot.session import VoiceSession
    from voicebot.stt import make_recorder, timing_callbacks
    from voicebot.timing import TurnTimer, append_jsonl, append_turn_text
    from voicebot.tts import list_voices, make_tts, output_format, warm_up
    from voicebot.call_audio import ConversationAudio
    from voicebot.conversation_files import ConversationLog
    from voicebot.turn_files import TurnFileLog
    from voicebot.web import (FALLBACK, _build_diarizer_factory, _build_rag, _build_word_aligner, _conversation,
                              _jev_factory, _safe_call, make_close, session_callbacks, shutdown_resources, start_with_sampler)

    s = replace(shared.settings, **overrides) if overrides else shared.settings
    entries, gpu, translit = shared.entries, shared.gpu, shared.translit
    llm_entry = _slot_llm(shared, s)
    log.info("starting LLM backend: %s (%s)", s.llm_backend, llm_entry.slug if llm_entry else s.llama_hf_repo)
    backend = _make_slot_backend(s, llm_entry, server_factory)
    backend.start()
    holder: list = []  # the session, once built: partials arrive through the recorder callbacks
    try:
        timer = TurnTimer()
        parts = [timing_callbacks(timer), session_callbacks(holder)]
        if s.clip_record_dir is not None:
            log.info("recording benchmark clips to %s", s.clip_record_dir)
            parts.append(clip_callbacks(s.clip_record_dir))
        callbacks = merge_callbacks(*parts)

        def tts_factory(entry):
            log.info("loading TTS %s", entry.slug)
            stream = make_tts(s, entry=entry)
            warm_up(stream)
            return stream

        def recorder_factory(final, realtime, **kw):
            log.info("loading STT %s (realtime: %s, audio mode: %s)", final.slug,
                     realtime.slug if realtime else "off", s.audio_io)
            return make_recorder(s, final=final, realtime=realtime, **kw)

        browser = s.audio_io == "browser"
        models = ModelManager(entries, s, recorder_factory=recorder_factory, tts_factory=tts_factory,
                              llm=llm_entry.slug if llm_entry else None)
        try:
            recorder, stream = models.start(not browser, callbacks)
        except ModelError as e:
            log.warning("%s; falling back to %s", e, " / ".join(FALLBACK.values()))
            models.settings = replace(s, **FALLBACK)
            recorder, stream = models.start(not browser, callbacks)
        pk = play_kwargs(s)
        audio = BrowserAudio(recorder, output_format(stream), play_kwargs=pk) if browser else ServerAudio(recorder, play_kwargs=pk)
    except BaseException:
        backend.close()
        raise
    info = {"llm_backend": s.llm_backend, "audio_io": s.audio_io, "model_label": backend.model_label,
            "stt_model": s.stt_model, "stt_device": s.stt_device, "stt_compute_type": s.stt_compute_type,
            "stt_silence_sec": s.stt_silence_sec,
            # TTS pacing: logged per turn so latency_report --by can compare settings.
            "kokoro_trim_silence": s.kokoro_trim_silence, "kokoro_extra_end_ms": s.kokoro_extra_end_ms,
            "tts_first_fragment_words": s.tts_first_fragment_words,
            "tts_fast_sentence_fragment": s.tts_fast_sentence_fragment,
            "tts_sentence_silence_ms": s.tts_sentence_silence_ms, "kokoro_speed": s.kokoro_speed}
    try:
        voices = list_voices(stream) or ["default"]
    except Exception:
        voices = ["default"]
    tts_entry = models.entry("tts")
    voice = tts_entry.voice if tts_entry is not None and tts_entry.voice in voices else voices[0]
    rag_service = _build_rag(s, lambda ev: holder[0]._emit(ev) if holder else None) if rag else None
    stt_stream = StreamingTranscriber(s.stt_silence_sec)

    turns_jsonl, turns_text = logs_dir / TURNS_JSONL, logs_dir / TURNS_TEXT
    turn_log = TurnFileLog(logs_dir) if turn_files else None
    conversation_log = ConversationLog(logs_dir) if turn_files else None
    if conversation_log is not None and browser and s.save_conversation_audio:
        audio.recording = conversation_log.audio = ConversationAudio(conversation_log.folder, conversation_log.current)

    def sink(record: dict) -> None:
        try:
            if raw_logs:
                append_jsonl(turns_jsonl, record)
                append_turn_text(turns_text, record)
            if turn_log is not None:
                turn_log(record)
                conversation_log(record)
        finally:
            if metrics_sink is not None:
                try:
                    metrics_sink(record)
                except Exception:
                    log.exception("slot metrics_sink failed")

    def new_session():
        return VoiceSession(
            backend=backend, audio=audio, stream=stream,
            conversation=_conversation(s),
            params=GenerationParams(s.llm_temperature, s.llm_top_p, s.llm_max_tokens),
            voice=voice, voices=voices, info=info, timer=timer,
            metrics_sink=sink,
            models=models, callbacks=callbacks, rag=rag_service,
            word_aligner=_build_word_aligner(s), word_align=s.word_align,
            diarizer_factory=_build_diarizer_factory(s), stt_stream=stt_stream,
            shop=shop, tools_enabled=s.tools_enabled, translit=translit, tts_text_hook=tts_text_hook,
            unsupported=UNSUPPORTED, record_extras=make_record_extras(
                models=models, get_stream=lambda: session.stream, get_recorder=lambda: session.audio.recorder,
                stt_stream=stt_stream, gpu=gpu, audio_dir=logs_dir / AUDIO_SUBDIR if raw_logs else None))

    def cleanup() -> None:   # VoiceSession() failed: nothing else will close what was started
        shutdown_resources(lambda: None, audio.recorder, backend, rag=rag_service, stream=stream, stt_stream=stt_stream)

    if owns_shared:
        session = start_with_sampler(gpu, new_session, cleanup)
    else:
        gpu.start()   # idempotent: the first slot starts the shared sampler, SharedParts.close() stops it
        try:
            session = new_session()
        except BaseException:
            _safe_call(cleanup, "cleanup after a failed slot build")
            raise
    holder.append(session)
    if owns_shared:   # a service that brings its own tools gives each call its own turn_assist
        session.quick_replies = s.quick_replies
        session.jev_factory = _jev_factory(s, shop)
        if s.jev_enabled and (session.jev_factory is None or not session._set_jev(True)):
            log.warning("JEV_ENABLED needs OPENROUTER_API_KEY and the mock shop; the Jev pipeline stays off")
    close_slot = make_close(session, gpu if owns_shared else None, backend, rag=rag_service, stt_stream=stt_stream)
    if owns_shared:
        def close_all() -> None:
            try:
                close_slot()
            finally:
                shared.close()
        session.close = close_all  # type: ignore[method-assign]
    else:
        session.close = close_slot  # type: ignore[method-assign]
    return session
