"""VoiceSession: the listen/turn loop. See spec §4.7 and plan Task 9 / Task 7b.

Threads:
- handle() is called from the web server's event loop and never blocks on
  STT, the LLM or TTS.
- The listen loop runs on its own thread; typed turns run on a short-lived one.
- One turn at a time, guarded by _turn_lock.

Timing: a TurnTimer (Task 7b) collects stage marks. The recorder's callbacks
mark speech_end / endpoint / stt_start while listening; this module marks
stt_done, input, llm_first_token, first_text, llm_done, tts_first_audio,
playback_started and play_done. Each turn emits a metrics event, logs one
"turn timing" line and passes a record to metrics_sink (logs/turns.jsonl).

RAG (v3, spec §4.3): with an optional RagService that is switched on, each turn
marks retrieval_start / retrieval_done around rag.retrieve(text) before the LLM
call. The context goes into that request's system message only, never into
history. A retrieval failure is reported as rag_error and the turn answers
without context. Without RAG, turns run exactly as before.
"""
from __future__ import annotations

import logging
import string
import unicodedata
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, Protocol

from voicebot.conversation import Conversation
from voicebot.greeting import clip_pcm
from voicebot.llm.base import GenerationParams, LLMError
from voicebot.shop.sellora import SELLORA_RAG_TEMPLATE, SELLORA_SYSTEM_PROMPT
from voicebot.shop.sonya import SONYA_SYSTEM_PROMPT
from voicebot.shop.tools_v1 import SELLER_RAG_TEMPLATE, SELLER_SYSTEM_PROMPT
from voicebot.speech_filter import filter_stream
from voicebot.tool_loop import ToolTurn
from voicebot.timing import TurnTimer
from voicebot.tts import drain_audio_queue, list_voices, output_format as tts_output_format, set_voice

if TYPE_CHECKING:  # the RAG package imports chromadb; keep it out of the session's import path
    from voicebot.diarizer import Diarizer
    from voicebot.rag.service import RagService

log = logging.getLogger(__name__)


class ReplyFilter(Protocol):
    """Rewrites one LLM reply as it streams (VoiceSession reply_filter_factory): feed each chunk, then finish once
    for whatever it held back."""

    def feed(self, chunk: str) -> str: ...

    def finish(self) -> str: ...


LLM_NOT_SWITCHABLE = "LLM switching needs the llamacpp backend with LLAMA_AUTOSTART=true"


def _prompt_id(system_prompt: str, rag_template: str) -> str:
    """Short id of the system prompt + RAG template in effect, so a turn in the log points at its "prompt" event."""
    import hashlib
    return hashlib.sha1(f"{system_prompt}\0{rag_template}".encode("utf-8")).hexdigest()[:8]


def _tts_summary(record: dict | None) -> dict | None:
    """The turn's TTS totals from its per-sentence timings: synthesis time summed, audio length, sentence count."""
    sentences = (record or {}).get("tts_sentences") or []
    if not sentences:
        return None
    return {"synth_ms": sum(int(s.get("synth_ms") or 0) for s in sentences),
            "audio_s": round(sum(float(s.get("audio_s") or 0) for s in sentences), 2),
            "sentences": len(sentences)}

APOLOGY = "Sorry, something went wrong."
PLAYBACK_MARGIN_S = 0.25  # browser playback slack after the estimated end of the audio
SOURCE_PREVIEW_CHARS = 160  # spec §3.2: the Sources line shows the first 160 characters of each chunk
_STRIP_PUNCT = str.maketrans("", "", string.punctuation)
# Copied from voicebot.diarizer.MODES: importing that module here would pull numpy and the model code into
# a server that runs with diarization off.
DIAR_MODES = ("ultra_low_latency", "very_low_latency", "low_latency")
DIAR_UNAVAILABLE = "Speaker diarization is not available on this server (browser audio only)."
BARGE_SHARE = 0.5      # a barge-in fires when Speaker 0 is active in at least this share of the onset's voiced frames
BARGE_POLL_S = 0.04    # the barge-in check polls a lagging diarizer this often
_LOG_SPANS = ("silence_wait_ms", "stt_ms", "diar_wait_ms", "retrieval_ms", "llm_ttft_ms", "filter_ms", "tts_first_audio_ms",
              "first_sentence_ms", "tts_synth_first_ms", "playback_ms", "perceived_ms", "total_ms")


def is_noise(text: str) -> bool:
    """Whisper output that is not worth a turn: empty, a single letter, or a lone "you". Vowel signs count, so "জি" and
    "না" are answers, and so is a bare number ("২৫০০০", a phone number)."""
    t = (text or "").strip()
    if not any(c.isdigit() for c in t) and sum(unicodedata.category(c)[0] in "LM" for c in t) < 2:
        return True
    return t.lower().translate(_STRIP_PUNCT).strip() == "you"


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class _HookUnits:
    """Splits the reply stream into units for tts_text_hook: a unit ends at । ! ? or a newline, or at a comma followed
    by whitespace (so "২৫,০০০" is never split). feed() returns the hooked text of the completed units, finish() the
    hooked remainder."""
    def __init__(self, hook: Callable[[str], str]) -> None:
        self.hook, self.buf = hook, ""

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        cut = -1
        for i, c in enumerate(self.buf):
            if c in "।!?\n" or (c == "," and i + 1 < len(self.buf) and self.buf[i + 1].isspace()):
                cut = i
        if cut < 0:
            return ""
        unit, self.buf = self.buf[:cut + 1], self.buf[cut + 1:]
        return self.hook(unit)

    def finish(self) -> str:
        rest, self.buf = self.buf, ""
        return self.hook(rest) if rest else ""


class VoiceSession:
    def __init__(self, *, backend, audio, stream, conversation: Conversation, params: GenerationParams,
                 voice: str, voices: list[str], info: dict, timer: TurnTimer | None = None,
                 metrics_sink: Callable[[dict], None] | None = None, ack_timeout: float = 1.0,
                 models=None, callbacks: dict | None = None, rag: RagService | None = None,
                 word_aligner=None, word_align: bool = False, barge_in_mode: str = "off",
                 record_extras: Callable[[float, float], dict] | None = None,
                 barge_in_min_ms: int = 200,
                 diarizer_factory: Callable[[Callable[[str, str], None]], Diarizer] | None = None,
                 stt_stream=None, unsupported: dict[str, str] | None = None,
                 shop=None, tools_enabled: bool = False, translit=None,
                 tts_text_hook: Callable[[str], str] | None = None,
                 reply_filter_factory: Callable[[], ReplyFilter] | None = None, apology_text: str = APOLOGY,
                 apology_clip: tuple[str, Path] | None = None, llm_retries: int = 0) -> None:
        self.backend, self.audio, self.stream, self.conversation = backend, audio, stream, conversation
        self.params, self.voice, self.voices, self.info = params, voice, list(voices), dict(info)
        self._rec_wall: float | None = None   # wall clock of the latest on_recording_start (bounds the turn's STT windows)
        self.record_extras = record_extras   # Bangla turn-record fields (voicebot.bn.record), merged into every turn record
        # Features refused with a reason (Bangla: voicebot.bn.UNSUPPORTED), keyed word_align / barge_in_words.
        self.unsupported = dict(unsupported or {})
        self.timer = timer if timer is not None else TurnTimer()
        # Tool calling (spec 2026-12-10): the trained seller tools answered by a mock shop (voicebot.shop); switched
        # with update_settings {"tools": bool}. tools_enabled is guarded by _state_lock.
        self.shop = shop
        # Latin words respelled in Bangla script for the TTS only (voicebot.bn.latin); the chat text and history keep them
        self.translit = translit
        # Rewrites each text chunk handed to the TTS (before the translit streamer), e.g. digits to Bangla words; the
        # chat text, assistant_delta/segment events and the history keep the original text.
        self.tts_text_hook = tts_text_hook
        # One ReplyFilter per LLM reply, applied to the raw LLM text before anything sees it (deltas, segments, TTS,
        # history, the turn record); e.g. the real-estate service strips its hidden [show:N] markers. None: unchanged.
        self.reply_filter_factory = reply_filter_factory
        # A reply whose LLM fails: asked again llm_retries times if it failed before any text, then the apology is
        # spoken: apology_clip (its text, a WAV synthesized ahead, e.g. per real-estate slot) when the browser plays,
        # else apology_text through the TTS.
        self.apology_text, self.apology_clip, self.llm_retries = apology_text, apology_clip, llm_retries
        # Set after construction by a service that wants them (realestate revoice); None/False keeps the plain behaviour.
        # transcript_hook(text, audio) -> text: corrects a voice transcript before its turn (audio: float32 16 kHz or None).
        self.transcript_hook: Callable[[str, object], str] | None = None
        # turn_assist(messages, say) -> an object that helps one reply with tools along, made when the reply starts:
        # plan(done) may name the first tool call before the LLM does, tools(calls) hears what is about to run, stop()
        # ends it, record() goes into the turn's record. say(text) speaks a short line while the answer is worked out
        # and returns False when it is too late or the voice cannot (its engine needs speak_aside).
        self.turn_assist: Callable | None = None
        # Makes a turn_assist for this session (the Jev pipeline) or None; update_settings {"jev": bool} uses it.
        self.jev_factory: Callable[[], Callable | None] | None = None
        # tool_filler(tool names) -> s16le PCM in output_format or None: a ready clip played while a reply's tools run,
        # when turn_assist is not there to say something better.
        self.tool_filler: Callable[[list[str]], bytes | None] | None = None
        # Whether a reply may say a short line first: turn_assist's written one or tool_filler's clip. Off, turn_assist
        # gets say=None and only helps with the tools. update_settings {"quick_replies": bool} switches it.
        self.quick_replies = True
        # An utterance whose reply was interrupted before any of it was heard (the caller went on after a pause) is put
        # in front of the next one, so the LLM sees the whole sentence.
        self.join_unanswered = False
        # A hidden instruction run after a barge-in that turned out to be noise, so the cut reply is finished.
        self.resume_instruction: str | None = None
        self._unanswered: str | None = None
        # inject_instruction's queue: hidden instructions run as assistant turns one at a time, after the running
        # turn. _instr_gen is bumped by clear, so an instruction popped before it does not run after it.
        self._instr_lock = threading.Lock()
        self._instructions: list[tuple[int, str]] = []
        self._instr_draining = False
        self._instr_gen = 0
        # Bumped by clear (under _state_lock): a turn that started before a clear keeps nothing of itself (history,
        # assistant_done, turn record), so a stopped reply cannot leak into the next conversation (wait_idle).
        self._clear_gen = 0
        self.tools_enabled = bool(tools_enabled and shop is not None)
        self.metrics_sink = metrics_sink
        self.ack_timeout = ack_timeout
        self._emit_fn: Callable[[dict], None] | None = None
        self._emit_lock = threading.Lock()
        self._state_lock = threading.Lock()   # params, voice, system prompt, current turn
        self._turn_lock = threading.Lock()    # one turn at a time
        self._stop_event: threading.Event | None = None
        self._turn_id = 0
        self._current_turn: int | None = None
        self._ack = threading.Event()
        # playback_cut ack for the current turn (spec §3 "History cut"), cleared at turn start. The browser
        # can send it before the turn reaches its wait, so it is stored, not just signalled.
        self._cut = threading.Event()
        self._cut_heard: str | None = None   # guarded by _state_lock
        self._pending_voice: str | None = None
        self._status: str | None = None
        self._listening = False
        self._listen_gen = 0  # bumped per listen run; stale runs exit without touching state
        self._listen_thread: threading.Thread | None = None
        self._threads: list[threading.Thread] = []
        self._stopper: threading.Thread | None = None  # in-flight stream.stop()
        self.models = models                  # v2 ModelManager, or None (v1: fixed models)
        self.callbacks = dict(callbacks or {})
        self._switching = threading.Lock()    # one select_model (or catalog rescan) at a time
        # update_settings commands waiting behind one with a tts_ref (its clip downloads first); _settings_draining:
        # a settings thread is applying them. Both guarded by _settings_lock.
        self._settings_lock = threading.Lock()
        self._settings_queue: list[tuple[dict, dict | None]] = []
        self._settings_draining = False
        self._closed = False   # close() ran: queued settings are dropped, never applied after shutdown
        self.rag = rag                        # v3 RagService, or None (RAG not configured)
        self.barge_in_mode = barge_in_mode    # off | onset | words (guarded by _state_lock)
        self.barge_in_min_ms = barge_in_min_ms
        # Barge-in arming state for the running turn (spec §2), all guarded by _state_lock. The recorder
        # callbacks below run on RealtimeSTT's threads and check it; a turn that is not armed has
        # _barge_turn None.
        self._recording = False
        self._barge_turn: int | None = None
        self._barge_mode = "off"
        self._barge_min_ms = barge_in_min_ms
        self._barge_fired = False
        self._barge_false = 0
        self._barge_timer: threading.Timer | None = None
        # A barge-in that fired, kept until the listen loop's next transcript settles it (spec §2 step 3):
        # a noise transcript makes it a false fire. Guarded by _state_lock.
        self._barge_pending: dict | None = None
        # Forced word alignment for TTS engines without word timings: a voicebot.aligner.WordAligner (or None
        # when unavailable), switched on and off from the UI. Its model loads on first use.
        self._word_aligner = word_aligner
        self.word_align = False
        self._align_wanted = False
        if word_align and "word_align" not in self.unsupported:
            self._set_word_align(True)
        # v4 speaker diarization. diarizer_factory(on_error) builds the Diarizer on first switch-on (None:
        # unavailable). _diar_lock guards diarization, _diar_wanted, _diar_loading, _diarizer, diar_mode and
        # audio.diarizer. It is only held for quick flag flips, set_mode/start and emits, never across a model
        # load, stop() or a model switch, so _on_diar_error (on the audio or diarizer thread) can always take it.
        self.diarizer_factory = diarizer_factory
        self._diar_lock = threading.Lock()
        self._diarizer = None
        self._diar_wanted = False    # the latest on/off request; a load that finishes checks it
        self._diar_loading = False   # a switch-on worker is running: another "on" does not start a second one
        self._diar_stopper: threading.Thread | None = None   # the stop() _on_diar_error spawned
        self.diarization = False     # on and attached to the audio
        self.diar_mode = "ultra_low_latency"
        self.diar_wait_ms = 600      # guarded by _state_lock
        # Whose turns are answered. By default Speaker 0, the first voice since the last reset. diar_first_turn: the
        # speaker of the first turn instead, so a voice that only leaked in earlier (the agent's own echo during its
        # greeting) can't take the customer's place. diar_takeover_turns: after this many ignored utterances in a row
        # by one other speaker, that speaker is answered from then on (the phone was handed over, or the customer's
        # voice got a new label); 0 = never. Set both before switching diarization on.
        self.diar_first_turn = False
        self.diar_takeover_turns = 0
        self._diar_primary: int | None = 0                       # None: nobody yet; _state_lock
        self._diar_other: tuple[int | None, int] = (None, 0)     # the last ignored speaker, how often in a row
        # The current utterance on the diarizer's timeline (sample indices at 16 kHz; None: unknown), set by
        # the recorder callbacks. Guarded by _state_lock.
        self._utt_start: int | None = None
        self._utt_end: int | None = None
        # The last completed utterance (start, end, epoch), snapshotted at on_recording_stop so a following
        # on_recording_start cannot clobber it before the decision. Every diarizer reset bumps _diar_epoch and
        # clears both windows: indices on the old clock are meaningless on the new one. Guarded by _state_lock.
        # Lock order: _invalidate_window takes _state_lock inside _diar_lock; never take _diar_lock under _state_lock.
        self._last_window: tuple[int | None, int | None, int] | None = None
        self._diar_epoch = 0
        self._diar_rejects = 0       # barge-ins rejected as another speaker this turn (Task 8); _state_lock
        # The barge-in speaker check (Task 8), all guarded by _state_lock. _barge_onset_sample is where the
        # marked barge_onset starts on the diarizer's timeline (None: unknown, the check fails open);
        # _barge_onset_gen counts onset marks, so a check can tell its onset was replaced by a newer one.
        # _barge_checking: a check thread runs; _barge_recheck: the turn a confirm asked for meanwhile.
        # _barge_words_rejected: words mode rejected this recording, so its later partials do not trigger.
        self._barge_onset_sample: int | None = None
        self._barge_onset_gen = 0
        self._barge_checking = False
        self._barge_recheck: int | None = None
        self._barge_words_rejected = False
        # Bangla P7 (voicebot.bn.stream.StreamingTranscriber): decodes chunks while the user speaks. None: the
        # listen loop calls recorder.text() as before.
        self.stt_stream = stt_stream

    # ---------- wiring ----------

    def attach(self, emit: Callable[[dict], None], send_binary: Callable[[bytes], None]) -> None:
        with self._emit_lock:
            self._emit_fn = emit
            self._status = None
        self._bind_executor_emit(self._emit)
        self.audio.set_sink(send_binary)

    def detach(self) -> None:
        with self._emit_lock:
            self._emit_fn = None
        self._bind_executor_emit(None)
        self.audio.set_sink(None)

    def _bind_executor_emit(self, emit: Callable[[dict], None] | None) -> None:
        bind = getattr(self.shop, "bind_emit", None)   # optional on a ToolExecutor
        if bind is not None:
            bind(emit)

    def set_tools(self, executor) -> None:
        """Installs another ToolExecutor (None: no tools) with tools on, e.g. the real-estate service's per-call tools.
        The old executor's emit is unbound; the new one gets this session's emit while a client is attached."""
        with self._state_lock:
            old, self.shop = self.shop, executor
            self.tools_enabled = executor is not None
        if old is executor:
            return
        unbind = getattr(old, "bind_emit", None)
        if unbind is not None:
            unbind(None)
        with self._emit_lock:
            attached = self._emit_fn is not None
        if attached:
            self._bind_executor_emit(self._emit)

    def inject_instruction(self, text: str) -> None:
        """Runs one assistant turn on a hidden instruction: text goes to the LLM as that turn's user message and stays
        in the LLM history as one (so roles keep alternating for chat templates that require it), but is never shown:
        no user_transcript, and the turn record's transcript is empty. Queued behind a running turn; tools stay on."""
        text = text.strip() if isinstance(text, str) else ""
        if not text or self._closed:
            return
        with self._instr_lock:
            self._instructions.append((self._instr_gen, text))
            if self._instr_draining:
                return
            self._instr_draining = True
        self._spawn(self._drain_instructions, "instruction")

    def _drain_instructions(self) -> None:
        while True:
            with self._instr_lock:
                if not self._instructions or self._closed:
                    self._instructions.clear()
                    self._instr_draining = False
                    return
                gen, text = self._instructions.pop(0)
            try:
                with self._turn_lock:
                    with self._instr_lock:
                        stale = gen != self._instr_gen or self._closed
                    if stale:
                        continue
                    self.timer.reset()
                    self.timer.mark("input")
                    forget = getattr(self.stt_stream, "forget", None)
                    if callable(forget):
                        forget()
                    self._run_turn("", source="instruction", instruction=text)
            except Exception:
                # The drainer must survive a failed turn: later instructions (and later calls on this slot) need it.
                log.exception("instruction turn failed")

    def wait_idle(self, timeout: float) -> bool:
        """Waits up to timeout seconds for the running turn (a reply, the greeting, a queued instruction) and the
        stop of its TTS stream to finish. True when the session is idle in time. Stop the turn first (stop_speaking)
        and clear it, or this waits for the whole reply."""
        deadline = time.monotonic() + max(0.0, timeout)

        def left() -> float:
            return max(0.0, deadline - time.monotonic())

        while True:   # the instruction drainer: after a clear it ends with its running turn
            with self._instr_lock:
                draining = self._instr_draining
            if not draining:
                break
            if left() <= 0:
                return False
            time.sleep(0.01)
        if not self._turn_lock.acquire(timeout=left()):
            return False
        self._turn_lock.release()
        stopper = self._stopper
        if stopper is not None and stopper is not threading.current_thread():
            stopper.join(left())
            if stopper.is_alive():
                return False
        return True

    def _current_conversation(self, gen: int) -> bool:
        """Whether no clear happened since a turn that read _clear_gen as gen started."""
        with self._state_lock:
            return self._clear_gen == gen

    def warm_llm(self) -> None:
        """Lets the LLM read the current prompt and tools now, in the background, so the first turn finds them cached."""
        warm = getattr(self.backend, "warm", None)
        if not callable(warm):
            return
        with self._state_lock:
            messages = self.conversation.messages("...")
        tools = self.shop.schemas() if self.tools_enabled and self.shop is not None else None

        def run() -> None:
            used = warm(messages, tools)
            if isinstance(used, dict):
                self._write_event({"event": "llm_warm", **used})
        self._spawn(run, "llm-warm")

    def set_system_prompt(self, prompt: str) -> None:
        """Replaces the system prompt for the next turns (what update_settings {"system_prompt"} does, without the
        client command)."""
        with self._state_lock:
            self.conversation.system_prompt = prompt

    def _emit(self, event: dict) -> None:
        with self._emit_lock:
            fn = self._emit_fn
        if fn is None:
            return
        try:
            fn(event)
        except Exception:
            log.exception("emit failed")

    def _set_status(self, state: str) -> None:
        with self._emit_lock:
            if self._status == state:
                return
            self._status = state
        self._emit({"type": "status", "state": state})

    def _error(self, code: str, message: str) -> None:
        self._emit({"type": "error", "code": code, "message": message})

    def on_client_audio(self, data: bytes) -> None:
        self.audio.on_client_audio(data)

    def config(self) -> dict:
        with self._state_lock:
            p, prompt, voice = self.params, self.conversation.system_prompt, self.voice
            template = self.conversation.rag_template
            barge_mode, barge_min = self.barge_in_mode, self.barge_in_min_ms
            diar_wait = self.diar_wait_ms
        with self._diar_lock:
            diar_on, diar_mode = self.diarization, self.diar_mode
        cfg = {**self.info, "voices": list(self.voices), "output_format": self.audio.output_format,
               "defaults": {"system_prompt": prompt, "temperature": p.temperature, "top_p": p.top_p,
                            "max_tokens": p.max_tokens, "voice": voice, "rag_template": template,
                            "word_align": self.word_align, "barge_in_mode": barge_mode,
                            "barge_in_min_ms": barge_min, "diarization": diar_on, "diar_mode": diar_mode,
                            "diar_wait_ms": diar_wait, "tts_ref": getattr(self.stream, "tts_ref", None),
                            "nfe_step": getattr(self.stream, "nfe_step", None),
                            "f5_fast": getattr(self.stream, "f5_fast", None), "tools": self.tools_enabled,
                            "jev": self.turn_assist is not None, "quick_replies": self.quick_replies,
                            "reasoning": getattr(self.backend, "reasoning", "off")},
               "jev_available": self.jev_factory is not None,
               "tools_available": self.shop is not None, "seller_prompt": SELLER_SYSTEM_PROMPT,
               "seller_rag_template": SELLER_RAG_TEMPLATE,
               "sellora_prompt": SELLORA_SYSTEM_PROMPT, "sellora_rag_template": SELLORA_RAG_TEMPLATE,
               "sonya_prompt": SONYA_SYSTEM_PROMPT,
               "unsupported": dict(self.unsupported),
               "barge_words_available": self.barge_words_available(),
               "diarization_available": self.diarization_available()}
        if self.models is not None:
            m, st = self.models.current, self.models.settings
            cfg.update(stt_final=m.get("stt_final"), stt_realtime=m.get("stt_realtime", "off"), tts=m.get("tts"),
                       gpu_total_mb=st.gpu_total_mb, llm_vram_mb=st.llm_vram_mb)
            llm = self.models.entry("llm")
            if llm is not None:
                cloud = llm.engine == "openrouter"   # no GPU memory: the model runs at OpenRouter
                cfg.update(llm=llm.slug, llm_switchable=bool(getattr(self.backend, "switchable", False)),
                           llm_vram_mb=0 if cloud else (llm.vram_mb or st.llm_vram_mb))
        cfg["llm_reasoning"] = bool(getattr(self.backend, "supports_reasoning", False))
        return cfg

    def barge_words_available(self) -> bool:
        return self.models is not None and self.models.current.get("stt_realtime", "off") != "off"

    def diarization_available(self) -> bool:
        return self.diarizer_factory is not None and self.audio.output_format is not None

    def catalog(self) -> list[dict]:
        if self.models is None:
            return []
        from dataclasses import asdict
        return [asdict(e) for e in self.models.entries.values()]

    def tts_refs(self) -> list[dict]:
        """The reference voices of the TTS model in use (worker models only; else [])."""
        if not getattr(self.stream, "worker", False):
            return []
        from voicebot.bn.tts_worker import list_refs
        entries = list(self.models.entries.values()) if self.models is not None else []
        return list_refs(self.stream.entry, entries)

    def rescan(self, entries: list) -> bool:
        """Replace the model catalog (new runs appear, the models in use stay) and push it to the client. False: a
        model switch is in progress (it reads the catalog), nothing changed."""
        if self.models is None:
            return True
        if not self._switching.acquire(blocking=False):
            return False
        try:
            self.models.rescan(entries)
        finally:
            self._switching.release()
        self._emit({"type": "catalog", "entries": self.catalog()})
        return True

    def rag_events(self) -> list[dict]:
        """The RAG state a newly connected client needs: [] without RAG, else rag_config and rag_status."""
        if self.rag is None:
            return []
        return [self.rag.config_event(), self.rag.status_event()]

    # ---------- commands ----------

    def handle(self, command: dict) -> None:
        kind = command.get("type") if isinstance(command, dict) else None
        handler = {
            "start_listening": self._start_listening,
            "stop_listening": self._stop_listening,
            "stop_speaking": self._stop_command,
            "send_text": self._send_text,
            "update_settings": self._update_settings,
            "clear": self._clear,
            "playback_started": self._playback_started,
            "playback_cut": self._playback_cut,
            "select_model": self._select_model,
            "update_rag": self._update_rag,
            "start_call": self._start_call,
        }.get(kind)  # type: ignore[arg-type]
        if handler is None:
            self._error("bad_command", f"unknown command type {kind!r}")
            return
        handler(command)

    def _start_listening(self, _cmd: dict) -> None:
        if self._listening:
            return
        self._listening = True
        self._listen_gen += 1
        previous = self._listen_thread
        self._listen_thread = threading.Thread(target=self._listen_loop, args=(self._listen_gen, previous),
                                               name="listen", daemon=True)
        self._listen_thread.start()

    def _stop_listening(self, _cmd: dict) -> None:
        if not self._listening:
            return
        self._listening = False
        self._disarm()
        with self._state_lock:
            self._recording = False   # abort() may not fire on_recording_stop
            self._barge_pending = None
        # abort() can block until the recorder acknowledges, so keep it off the caller's thread.
        self._spawn(self.audio.recorder.abort, "stt-abort")
        if self.stt_stream is not None:
            self.stt_stream.close(join_timeout=0)   # the chunking thread of an idle recording ends (no wait here)
        if not self._turn_lock.locked():
            self._set_status("idle")

    def _stop_command(self, cmd: dict) -> None:
        """The user's Stop. It disarms the running turn's barge-in first, so a later onset cannot fire on a
        reply Stop already cut; a pending onset is dropped with its mark (a Stop cut has no onset). The stop
        event is set under the lock too, so a turn that arms after this sees it and stays disarmed."""
        with self._state_lock:
            ev = self._stop_event
            if ev is not None:
                ev.set()
                if self._barge_turn is not None and not self._barge_fired:
                    self._barge_fired = True
                    if self._barge_timer is not None:
                        self._barge_timer.cancel()
                        self._barge_timer = None
                    self.timer.unmark("barge_onset")
        self._stop_speaking(cmd)

    def _stop_speaking(self, _cmd: dict, *, turn_id: int | None = None) -> None:
        """Stop the running reply. With turn_id, only if that turn is still the one running."""
        with self._state_lock:
            ev = self._stop_event
            if turn_id is not None and self._current_turn != turn_id:
                return
        if ev is None:
            return
        ev.set()
        self.audio.cut()
        # RealtimeTTS stream.stop() can block until synthesis winds down, and handle()
        # runs on the web event loop, so stop the stream on a helper thread.

        def stop_stream() -> None:
            # Silence the player first: stream.stop() sets RealtimeTTS's abort flags, after
            # which play() runs its own cleanup with a draining (non-immediate) player stop
            # that could otherwise take the player lock first and play out the buffer.
            player = getattr(self.stream, "player", None)
            if player is not None:
                try:
                    player.stop(immediate=True)
                except Exception:
                    log.exception("player.stop failed")
            try:
                self.stream.stop()
            except Exception:
                log.exception("stream.stop failed")
        self._stopper = threading.Thread(target=stop_stream, name="tts-stop", daemon=True)
        self._stopper.start()

    def _send_text(self, cmd: dict) -> None:
        text = cmd.get("text")
        text = text.strip() if isinstance(text, str) else ""
        if not text:
            return
        if not self._turn_lock.acquire(blocking=False):
            self._error("busy", "A reply is already in progress. Press Stop first.")
            return
        self.timer.reset()
        self.timer.mark("input")

        forget = getattr(self.stt_stream, "forget", None)
        if callable(forget):
            forget()   # a typed turn decodes nothing: its record must not carry the last voice turn's STT fields

        def run() -> None:
            try:
                self._run_turn(text, source="text")
            finally:
                self._turn_lock.release()
        self._spawn(run, "typed-turn")

    def _start_call(self, cmd: dict) -> None:
        """Start call: a fresh conversation, then the greeting. greeting_mode "clip" (default): the voice's reference
        clip (voicebot.greeting), none for a voice without a clip (a built-in voice, a non-worker TTS) or with the PC's
        speakers; without a clip, a given greeting_text is spoken instead. "text": greeting_text synthesized by the TTS."""
        text_greeting = cmd.get("greeting_text") or None
        text_mode = cmd.get("greeting_mode", "clip") == "text" and text_greeting is not None
        if not self._turn_lock.acquire(blocking=False):
            self._error("busy", "A reply is already in progress. Press Stop first.")
            return
        clip = None
        try:
            self._clear({})
            greeting = getattr(self.stream, "greeting", None)
            if not text_mode and callable(greeting) and self.audio.output_format is not None:
                clip = greeting()
        except Exception:
            log.exception("start_call: could not find the greeting clip")
        if clip is None and text_greeting is None:
            self._turn_lock.release()
            return
        self.timer.reset()

        def run() -> None:
            try:
                if clip is not None:
                    self._run_greeting(*clip)
                else:
                    self._run_greeting_text(text_greeting)
            finally:
                self._turn_lock.release()
        self._spawn(run, "greeting")

    def say_line(self, text: str) -> bool:
        """Speaks a line of the service's own between two turns ("are you there?"), without the LLM. The conversation
        goes on; the line is not kept in its history. False when a turn is running."""
        if not self._turn_lock.acquire(blocking=False):
            return False
        self.timer.reset()

        def run() -> None:
            try:
                self._run_greeting_text(text, keep=False)
            finally:
                self._turn_lock.release()
        self._spawn(run, "line")
        return True

    def _run_greeting_text(self, text: str, keep: bool = True) -> None:
        """Speaks the greeting text through the TTS as a turn of its own, the way a reply is spoken: segments as it is
        synthesized, Stop and barge-in cut it, and the history keeps what was heard (keep)."""
        stop_event = threading.Event()
        browser = self.audio.output_format is not None
        with self._state_lock:
            self._turn_id += 1
            turn_id = self._turn_id
            self._current_turn = turn_id
            self._stop_event = stop_event
            self._ack.clear()
            self._cut.clear()
            self._cut_heard = None
            voice, self._pending_voice = self._pending_voice, None
            gen = self._clear_gen
        armed, _min_ms, fire_now = self._arm_barge(turn_id, "greeting", stop_event)
        if not armed:
            self.audio.mute_input(True)

        def tokens():
            if stop_event.is_set():
                return
            spoken = self._speakable(text)
            speak = self.translit.streamer() if self.translit is not None else None
            out = speak.feed(spoken) if speak is not None else spoken
            if out:
                yield out
            if speak is not None and not stop_event.is_set():
                tail = speak.finish()
                if tail:
                    yield tail

        def on_first_audio() -> None:
            self.timer.mark("tts_first_audio")
            self._set_status("speaking")

        def on_sentence(sentence: str, at_s: float | None) -> None:
            if not stop_event.is_set():
                self._emit({"type": "assistant_segment", "turn_id": turn_id, "text": sentence, "at_s": at_s})

        def on_words(sentence: str, word_s: list[float] | None, end_s: float) -> None:
            if not stop_event.is_set():
                self._emit({"type": "assistant_words", "turn_id": turn_id, "word_s": word_s, "end_s": end_s})

        try:
            if fire_now:
                self._confirm_barge(turn_id)
            self._emit({"type": "assistant_start", "turn_id": turn_id})
            drain_audio_queue(self.stream)
            if voice:
                set_voice(self.stream, voice)
            self.stream.feed(tokens())
            seconds = self.audio.play(self.stream, on_first_audio, on_sentence, on_words)
            take_crash = getattr(getattr(self.stream, "engine", None), "take_crash", None)
            crash = take_crash() if callable(take_crash) else None
            if crash:
                self._error("tts_error", f"Text-to-speech worker failed: {crash}")
            self._wait_for_browser_playback(seconds, stop_event)
            interrupted = stop_event.is_set()
            heard = self._await_cut() if interrupted and browser else None
            self._finish_greeting(gen, text, interrupted, heard, keep)
        except Exception as e:
            log.exception("greeting turn %d failed", turn_id)
            self._error("tts_error", str(e))
        finally:
            self._disarm()
            discard = getattr(self.record_extras, "discard", None)
            if callable(discard):
                try:
                    discard()
                except Exception:
                    log.exception("record_extras.discard failed")
            with self._state_lock:
                self._stop_event = None
                self._current_turn = None
            self.timer.reset()
            if not armed:
                self.audio.mute_input(False)
            self._set_status("listening" if self._listening else "idle")

    def _speakable(self, chunk: str) -> str:
        """The text the TTS gets for a unit: tts_text_hook applied (identity without one); a failing hook is logged
        and the unhooked text is spoken."""
        if self.tts_text_hook is None:
            return chunk
        try:
            return self.tts_text_hook(chunk)
        except Exception:
            log.exception("tts_text_hook failed; speaking the text unchanged")
            return chunk

    def _hook_units(self) -> "_HookUnits | None":
        """Buffer for the reply path: the hook sees whole units, not token-sized chunks. None without a hook."""
        return _HookUnits(self._speakable) if self.tts_text_hook is not None else None

    def _run_greeting(self, text: str, wav) -> None:
        """Plays the greeting clip as a turn of its own: shown word by word, Stop and barge-in cut it, and the history
        keeps what was heard (like a reply)."""
        fmt = self.audio.output_format or {}
        rate, channels = fmt.get("sample_rate", 24000), fmt.get("channels", 1)
        try:
            pcm = clip_pcm(wav, rate, channels)
        except Exception as e:
            log.exception("greeting clip %s could not be read", wav)
            self._error("tts_error", f"Could not play the greeting clip: {e}")
            return
        stop_event = threading.Event()
        with self._state_lock:
            self._turn_id += 1
            turn_id = self._turn_id
            self._current_turn = turn_id
            self._stop_event = stop_event
            self._ack.clear()
            self._cut.clear()
            self._cut_heard = None
            gen = self._clear_gen
        armed, _min_ms, fire_now = self._arm_barge(turn_id, "greeting", stop_event)
        if not armed:
            self.audio.mute_input(True)
        try:
            if fire_now:
                self._confirm_barge(turn_id)
            seconds = len(pcm) / (2 * channels * rate)
            self._emit({"type": "assistant_start", "turn_id": turn_id})
            self._emit({"type": "assistant_segment", "turn_id": turn_id, "text": text, "at_s": 0.0})
            self._emit({"type": "assistant_words", "turn_id": turn_id, "word_s": None, "end_s": round(seconds, 3)})

            def on_first_audio() -> None:
                self.timer.mark("tts_first_audio")
                self._set_status("speaking")
            sent = 0.0 if stop_event.is_set() else self.audio.play_pcm(pcm, on_first_audio)
            self._wait_for_browser_playback(sent, stop_event)
            interrupted = stop_event.is_set()
            heard = self._await_cut() if interrupted else None
            self._finish_greeting(gen, text, interrupted, heard)
        except Exception as e:
            log.exception("greeting turn %d failed", turn_id)
            self._error("tts_error", str(e))
        finally:
            self._disarm()
            with self._state_lock:
                self._stop_event = None
                self._current_turn = None
            self.timer.reset()
            if not armed:
                self.audio.mute_input(False)
            self._set_status("listening" if self._listening else "idle")

    def _finish_greeting(self, gen: int, text: str, interrupted: bool, heard: str | None, keep: bool = True) -> None:
        """The greeting's history entry (what was heard) and assistant_done, unless a clear came since it started."""
        stored = text if heard is None else heard
        with self._state_lock:
            current = self._clear_gen == gen
            if current and stored and keep:
                self.conversation.set_greeting(stored)
        if current:
            self._emit({"type": "assistant_done", "text": text, "interrupted": interrupted, "heard": heard})
            self._write_event({"event": "greeting", "text": stored, "interrupted": interrupted})

    def _playback_started(self, cmd: dict) -> None:
        with self._state_lock:
            current = self._current_turn
        if current is None or cmd.get("turn_id") != current:
            return  # late ack or an old turn: ignore silently
        self.timer.mark("playback_started")
        self._ack.set()

    def _playback_cut(self, cmd: dict) -> None:
        """The browser stopped this turn's audio; heard is the reply text it had revealed (spec §3)."""
        turn_id, heard = cmd.get("turn_id"), cmd.get("heard")
        if not isinstance(turn_id, int) or isinstance(turn_id, bool) or not isinstance(heard, str):
            return
        with self._state_lock:
            if self._current_turn is None or turn_id != self._current_turn or self._cut.is_set():
                return  # late, stale or repeated ack: ignore silently
            self._cut_heard = heard
            # Marked under the lock: the turn clears _current_turn under it before timer.reset().
            self.timer.mark("playback_cut")
            self._cut.set()

    def _update_settings(self, cmd: dict) -> None:
        bad = []
        if "temperature" in cmd and not (_is_number(cmd["temperature"]) and 0 <= cmd["temperature"] <= 2):
            bad.append("temperature must be a number from 0 to 2")
        if "top_p" in cmd and not (_is_number(cmd["top_p"]) and 0 <= cmd["top_p"] <= 1):
            bad.append("top_p must be a number from 0 to 1")
        if "max_tokens" in cmd and not (isinstance(cmd["max_tokens"], int) and not isinstance(cmd["max_tokens"], bool)
                                        and 32 <= cmd["max_tokens"] <= 1024):
            bad.append("max_tokens must be an integer from 32 to 1024")
        if "voice" in cmd and cmd["voice"] not in self.voices:
            bad.append(f"unknown voice {cmd['voice']!r}")
        if "system_prompt" in cmd and not isinstance(cmd["system_prompt"], str):
            bad.append("system_prompt must be a string")
        if "rag_template" in cmd and not (isinstance(cmd["rag_template"], str) and "{context}" in cmd["rag_template"]):
            bad.append("rag_template must be a string containing {context}")
        if "tools" in cmd:
            if not isinstance(cmd["tools"], bool):
                bad.append("tools must be true or false")
            elif cmd["tools"] and self.shop is None:
                bad.append("tools need the mock shop, which this server did not load")
            elif cmd["tools"] and not getattr(self.backend, "supports_tools", False):
                bad.append("tools need an LLM served by llama-server (tool calls)")
        if "jev" in cmd:
            if not isinstance(cmd["jev"], bool):
                bad.append("jev must be true or false")
            elif cmd["jev"] and self.jev_factory is None:
                bad.append("the Jev pipeline needs an OpenRouter key and the mock shop")
        if "quick_replies" in cmd and not isinstance(cmd["quick_replies"], bool):
            bad.append("quick_replies must be true or false")
        if "reasoning" in cmd:
            if cmd["reasoning"] not in ("off", "low", "medium", "high"):
                bad.append("reasoning must be off, low, medium or high")
            elif not getattr(self.backend, "supports_reasoning", False):
                bad.append("reasoning needs a cloud LLM (OpenRouter)")
        if "word_align" in cmd and not isinstance(cmd["word_align"], bool):
            bad.append("word_align must be true or false")
        elif cmd.get("word_align") is True and "word_align" in self.unsupported:
            bad.append(self.unsupported["word_align"])
        if "barge_in_mode" in cmd:
            if cmd["barge_in_mode"] not in ("off", "onset", "words"):
                bad.append("barge_in_mode must be off, onset or words")
            elif cmd["barge_in_mode"] == "words" and "barge_in_words" in self.unsupported:
                bad.append(self.unsupported["barge_in_words"])
            elif cmd["barge_in_mode"] == "words" and not self.barge_words_available():
                bad.append("barge_in_mode words needs a realtime STT model")
        if "barge_in_min_ms" in cmd and not (isinstance(cmd["barge_in_min_ms"], int)
                                             and not isinstance(cmd["barge_in_min_ms"], bool)
                                             and 0 <= cmd["barge_in_min_ms"] <= 1000):
            bad.append("barge_in_min_ms must be an integer from 0 to 1000")
        if "diarization" in cmd and not isinstance(cmd["diarization"], bool):
            bad.append("diarization must be true or false")
        if "diar_mode" in cmd and cmd["diar_mode"] not in DIAR_MODES:
            bad.append("diar_mode must be ultra_low_latency, very_low_latency or low_latency")
        if "diar_wait_ms" in cmd and not (isinstance(cmd["diar_wait_ms"], int)
                                          and not isinstance(cmd["diar_wait_ms"], bool)
                                          and 0 <= cmd["diar_wait_ms"] <= 2000):
            bad.append("diar_wait_ms must be an integer from 0 to 2000")
        if "f5_fast" in cmd and not isinstance(cmd["f5_fast"], bool):
            bad.append("f5_fast must be true or false")
        if ("tts_ref" in cmd or "nfe_step" in cmd or "f5_fast" in cmd) and not getattr(self.stream, "worker", False):
            bad.append("tts_ref, nfe_step and f5_fast need a TTS model that runs in a worker")
        elif "tts_ref" in cmd or "nfe_step" in cmd:
            from voicebot.bn.tts_worker import NFE_STEP_MAX, NFE_STEP_MIN
            if "tts_ref" in cmd and not (isinstance(cmd["tts_ref"], str)
                                         and cmd["tts_ref"] in {r["id"] for r in self.tts_refs()}):
                bad.append(f"unknown tts_ref {cmd['tts_ref']!r}")
            if "nfe_step" in cmd and not (isinstance(cmd["nfe_step"], int) and not isinstance(cmd["nfe_step"], bool)
                                          and NFE_STEP_MIN <= cmd["nfe_step"] <= NFE_STEP_MAX):
                bad.append(f"nfe_step must be an integer from {NFE_STEP_MIN} to {NFE_STEP_MAX}")
        if bad:
            self._error("bad_settings", "; ".join(bad))
            return
        # Everything is valid. A tts_ref may still fail (a docs clip that cannot be downloaded), so a command with one
        # is applied as a whole after the clip is fetched, off the event loop; commands that arrive meanwhile queue
        # behind it, so the settings still apply in the order they were sent.
        job = self._start_ref_fetch(cmd["tts_ref"]) if "tts_ref" in cmd else None
        with self._settings_lock:
            if job is None and not self._settings_queue and not self._settings_draining:
                queued = start = False
            else:
                self._settings_queue.append((cmd, job))
                queued, start = True, not self._settings_draining
                self._settings_draining = True
        if not queued:
            self._apply_settings(cmd)
        elif start:
            self._spawn(self._drain_settings, "settings")

    def _start_ref_fetch(self, rid: str) -> dict:
        """Claims a tts_ref selection (superseding any earlier one) and fetches its clip on a tts-ref thread."""
        from voicebot.bn import tts_worker
        stream = self.stream
        entries = list(self.models.entries.values()) if self.models is not None else []
        job = {"stream": stream, "rid": rid, "seq": tts_worker.claim_ref(stream), "ref": None, "error": None,
               "done": threading.Event()}

        def fetch() -> None:
            try:
                job["ref"] = tts_worker.resolve_ref(stream, rid, entries)
            except ValueError as e:
                job["error"] = str(e)
            except Exception as e:  # noqa: BLE001 - never lose the error with the thread
                log.exception("tts_ref %s failed", rid)
                job["error"] = str(e)
            finally:
                job["done"].set()

        self._spawn(fetch, "tts-ref")
        return job

    def _drain_settings(self) -> None:
        from voicebot.bn import tts_worker
        while True:
            with self._settings_lock:
                if not self._settings_queue or self._closed:
                    self._settings_queue.clear()
                    self._settings_draining = False
                    return
                cmd, job = self._settings_queue.pop(0)
            try:
                if job is None:
                    self._apply_settings(cmd)
                    continue
                stream, seq = job["stream"], job["seq"]
                while not job["done"].wait(0.05) and tts_worker.is_current(stream, seq) and not self._closed:
                    pass   # a later tts_ref supersedes this one: stop waiting for its download
                if self._closed:
                    continue
                if not tts_worker.is_current(stream, seq):
                    self._apply_settings({k: v for k, v in cmd.items() if k != "tts_ref"})
                elif job["error"] is not None:
                    self._error("bad_settings", job["error"])
                    self._emit({"type": "config", **self.config()})   # the UI shows the ref actually in use
                else:
                    self._apply_settings(cmd, ref=(stream, job["ref"], seq))
            except Exception as e:
                log.exception("applying settings %s failed", sorted(cmd))
                self._error("bad_settings", f"applying {', '.join(sorted(cmd))} failed: {e}")

    def _apply_settings(self, cmd: dict, *, ref: tuple | None = None) -> None:
        """Applies a validated update_settings command; ref: (the stream it was fetched for, the fetched Ref, its claim)
        for cmd["tts_ref"] (a model switch meanwhile leaves the new stream alone)."""
        worker_keys = [k for k in ("nfe_step", "f5_fast") if k in cmd]
        if worker_keys and not getattr(self.stream, "worker", False):
            # Validated against the stream of the time; a queued command can meet a TTS switch to a model without a
            # worker. Skip only these keys (the others still apply) and say so.
            self._error("bad_settings", f"{' and '.join(worker_keys)} {'was' if len(worker_keys) == 1 else 'were'} "
                                        "not applied: the TTS model in use has no worker")
            cmd = {k: v for k, v in cmd.items() if k not in worker_keys}
        if "word_align" in cmd:
            self._set_word_align(cmd["word_align"])
        if "nfe_step" in cmd or "f5_fast" in cmd or ref is not None:
            from voicebot.bn import tts_worker
            if "nfe_step" in cmd:
                tts_worker.set_nfe_step(self.stream, cmd["nfe_step"])
            if "f5_fast" in cmd:
                tts_worker.set_f5_fast(self.stream, cmd["f5_fast"])
            if ref is not None:
                tts_worker.apply_ref(ref[0], ref[1], cmd["tts_ref"], ref[2])
        if "diar_mode" in cmd:   # before switching on, so a combined update starts in the new mode
            self._set_diar_mode(cmd["diar_mode"])
        if "diarization" in cmd:
            self._set_diarization(cmd["diarization"])
        if "quick_replies" in cmd:   # from the next turn on
            self.quick_replies = cmd["quick_replies"]
        if "jev" in cmd and not self._set_jev(cmd["jev"]):
            self._error("bad_settings", "the Jev pipeline could not be started; see the server log")
        stale = False
        with self._state_lock:
            changes = {k: cmd[k] for k in ("temperature", "top_p", "max_tokens") if k in cmd}
            if changes:
                self.params = replace(self.params, **changes)
            if "system_prompt" in cmd:
                self.conversation.system_prompt = cmd["system_prompt"]
            if "rag_template" in cmd:
                self.conversation.rag_template = cmd["rag_template"]
            if "tools" in cmd:
                self.tools_enabled = cmd["tools"]
            if "reasoning" in cmd:
                self.backend.reasoning = cmd["reasoning"]
            if "voice" in cmd and cmd["voice"] != self.voice:
                self.voice = self._pending_voice = cmd["voice"]
            if "barge_in_mode" in cmd:
                if cmd["barge_in_mode"] == "words" and not self.barge_words_available():
                    stale = True   # realtime STT was unloaded since validation: keep the old mode
                else:
                    self.barge_in_mode = cmd["barge_in_mode"]
            if "barge_in_min_ms" in cmd:
                self.barge_in_min_ms = cmd["barge_in_min_ms"]
            if "diar_wait_ms" in cmd:
                self.diar_wait_ms = cmd["diar_wait_ms"]
        if stale:
            self._error("bad_settings", "barge_in_mode words needs a realtime STT model")

    # ---------- forced word alignment ----------

    def _set_word_align(self, on: bool) -> None:
        """Switch forced word alignment. The first switch-on loads the model (about 1.2 GB) off the event loop;
        the browser hears {"type": "word_align", "state": "loading" | "ready" | "off" | "error"}."""
        self._align_wanted = on
        if not on:
            self.word_align = False
            self.audio.word_aligner = None
            self._emit({"type": "word_align", "state": "off"})
            return
        aligner = self._word_aligner
        if aligner is None:
            self._emit({"type": "word_align", "state": "error",
                        "message": "Word alignment is not available on this server; see the server log."})
            return
        if aligner.ready:
            self._enable_word_align(aligner)
            return
        self._emit({"type": "word_align", "state": "loading"})

        def load() -> None:
            try:
                aligner.load()
            except Exception as e:
                log.exception("loading the word alignment model failed")
                self._align_wanted = False
                self._emit({"type": "word_align", "state": "error", "message": f"Loading the alignment model failed: {e}"})
                return
            if self._align_wanted:  # still wanted: it may have been switched off while loading
                self._enable_word_align(aligner)
        self._spawn(load, "word-align-load")

    def _enable_word_align(self, aligner) -> None:
        self.audio.word_aligner = aligner
        self.word_align = True
        self._emit({"type": "word_align", "state": "ready"})

    # ---------- v4: speaker diarization ----------

    def _active_diarizer(self):
        """The diarizer when diarization is on and attached to the audio, else None."""
        d = self._diarizer
        if self.diarization and d is not None and getattr(self.audio, "diarizer", None) is d:
            return d
        return None

    def _set_diar_mode(self, mode: str) -> None:
        with self._diar_lock:
            self.diar_mode = mode
            d = self._active_diarizer()
            if d is not None:
                self._invalidate_window()
                try:
                    d.set_mode(mode)   # resets the timeline
                except Exception:
                    log.exception("diarizer set_mode failed")
                self._invalidate_window()

    def _set_diarization(self, on: bool) -> None:
        """Switch speaker diarization. The first switch-on loads the model off the event loop; the browser
        hears {"type": "diarization", "state": "loading" | "ready" | "off" | "error"}, like word_align.

        Every switch-on runs on a _switch_on worker. _diar_wanted records the latest request, and the worker
        enables the diarizer only if it is still set, so on -> off (or on -> off -> on -> off) during one load
        ends off. _diar_loading makes a second "on" while a worker runs wait for it instead of starting another."""
        if not on:
            self._diarization_off()
            return
        if not self.diarization_available():
            self._emit({"type": "diarization", "state": "error", "message": DIAR_UNAVAILABLE})
            return
        with self._diar_lock:
            self._diar_wanted = True
            if self.diarization:
                self._emit({"type": "diarization", "state": "ready"})
                return
            if self._diar_loading:   # the running worker emits ready (or error) for this request too
                if not self._diarizer.ready:
                    self._emit({"type": "diarization", "state": "loading"})
                return
            d = self._diarizer
            if d is None:
                try:
                    d = self._diarizer = self.diarizer_factory(self._on_diar_error)
                except Exception as e:
                    log.exception("building the diarizer failed")
                    self._diar_wanted = False
                    self._emit({"type": "diarization", "state": "error",
                                "message": f"Building the diarizer failed: {e}"})
                    return
            self._diar_loading = True
            if not d.ready:
                self._emit({"type": "diarization", "state": "loading"})
        self._spawn(lambda: self._switch_on(d), "diarizer-on")

    def _switch_on(self, d) -> None:
        """The switch-on worker (off the event loop): stop any previous run, load if needed, then enable.

        A run that ended with on_error keeps its thread until a stop: Diarizer.start() returns early while
        that thread is alive and would not re-arm its once-per-start error report. So wait for the stop
        _on_diar_error spawned, and stop() again (a no-op without a thread) before set_mode() and start()."""
        with self._diar_lock:
            stopper = self._diar_stopper
        if stopper is not None:
            stopper.join()
        try:
            d.stop()
        except Exception:
            log.exception("stopping the previous diarizer run failed")
        t0 = time.monotonic()
        load_ms = 0
        if not d.ready:
            try:
                d.load()
            except Exception as e:
                log.exception("loading the diarization model failed")
                with self._diar_lock:
                    self._diar_loading = False
                    wanted, self._diar_wanted = self._diar_wanted, False
                    if wanted:
                        self._emit({"type": "diarization", "state": "error",
                                    "message": f"Loading the diarization model failed: {e}"})
                if wanted:
                    self._write_event({"event": "diarizer_off", "reason": "error"})
                return
            load_ms = round((time.monotonic() - t0) * 1000)
        self._enable_diarizer(d, load_ms)

    def _enable_diarizer(self, d, load_ms: int) -> None:
        """Start and attach d if diarization is still wanted (it may have been switched off while loading).
        Clears _diar_loading in the same critical section, so an "on" that arrives meanwhile is never lost."""
        with self._diar_lock:
            self._diar_loading = False
            if not self._diar_wanted or self.diarization:
                return
            mode = self.diar_mode
            self._invalidate_window()   # windows from before this run are on another clock
            try:
                d.set_mode(mode)   # resets: a restart after an error gets a fresh stream
                d.start()
            except Exception as e:
                log.exception("starting the diarizer failed")
                self._diar_wanted = False
                self._emit({"type": "diarization", "state": "error", "message": f"Starting the diarizer failed: {e}"})
                return
            self.audio.diarizer = d
            self.diarization = True
            self._emit({"type": "diarization", "state": "ready"})
        log.info("diarizer on: mode=%s load_ms=%d", mode, load_ms)
        self._write_event({"event": "diarizer_on", "diar_mode": mode, "load_ms": load_ms})

    def _diarization_off(self) -> None:
        with self._diar_lock:
            self._diar_wanted = False
            was_on, d = self.diarization, self._diarizer
            if was_on:
                self.audio.diarizer = None
                self.diarization = False
            self._emit({"type": "diarization", "state": "off"})
        if not was_on or d is None:
            return
        # Outside _diar_lock: stop() joins the diarizer thread, whose on_error may be waiting for that lock.
        try:
            d.stop()
            d.reset()
        except Exception:
            log.exception("stopping the diarizer failed")
        self._invalidate_window()
        log.info("diarizer off: user")
        self._write_event({"event": "diarizer_off", "reason": "user"})

    def _on_diar_error(self, reason: str, message: str) -> None:
        """The Diarizer gave up: "overflow" (on the websocket audio thread, inside feed) or "error" (on the
        diarizer thread). Quick and non-blocking: detach and report. stop() joins the diarizer thread, so it
        runs on a thread of its own; after an overflow that thread is still alive and must be stopped, or a
        later start() would return early and never report another error. _switch_on waits for it."""
        with self._diar_lock:
            if not self.diarization:
                return
            d = self._diarizer
            self.audio.diarizer = None
            self.diarization = False
            self._diar_wanted = False
            self._emit({"type": "diarization", "state": "error", "message": message})
            self._diar_stopper = self._spawn(lambda: self._stop_quietly(d), "diarizer-stop")
        log.warning("diarizer off: %s (%s)", reason, message)
        self._write_event({"event": "diarizer_off", "reason": reason})

    @staticmethod
    def _stop_quietly(d) -> None:
        try:
            d.stop()
        except Exception:
            log.exception("stopping the diarizer failed")

    def _reset_diarizer(self) -> None:
        """Clear and model switches: the next voice heard becomes Speaker 0."""
        d = self._active_diarizer()
        if d is None:
            return
        # Before and after: a decision that snapshotted before the reset sees the first bump, and a
        # position() read on the old clock between the two is cleared by the second.
        self._invalidate_window()
        try:
            d.reset()
        except Exception:
            log.exception("diarizer reset failed")
        self._invalidate_window()

    def _invalidate_window(self) -> None:
        """The diarizer's clock restarted: no window recorded so far can be decided on."""
        with self._state_lock:
            self._diar_epoch += 1
            self._utt_start = self._utt_end = None
            self._last_window = None
            self._barge_onset_sample = None   # a barge check on the old clock fails open
            self._diar_primary = None if self.diar_first_turn else 0
            self._diar_other = (None, 0)

    def _other_speaker(self, speaker: int | str) -> bool:
        """True when the utterance just decided is not the customer's and gets no turn."""
        if speaker == "unknown":
            return False
        with self._state_lock:
            if self._diar_primary is None:
                self._diar_primary = speaker
            if speaker == self._diar_primary:
                self._diar_other = (None, 0)
                return False
            last, count = self._diar_other
            count = count + 1 if speaker == last else 1
            if self.diar_takeover_turns and count >= self.diar_takeover_turns:
                log.info("speaker %d takes over from speaker %d after %d utterances", speaker, self._diar_primary, count)
                self._diar_primary, self._diar_other = speaker, (None, 0)
                return False
            self._diar_other = (speaker, count)
            return True

    def _pre_samples(self) -> int:
        """RealtimeSTT's pre-roll (the audio kept from before the VAD start) in samples at 16 kHz."""
        return int(getattr(self.audio.recorder, "pre_recording_buffer_duration", 0.2) * 16000)

    def _quiet_samples(self) -> int:
        """The silence that ended the utterance, less 0.1 s: nobody spoke in it, so the speaker check need not wait for
        the diarizer (0.2-0.3 s behind) to cover it."""
        silence = float(getattr(self.audio.recorder, "post_speech_silence_duration", 0.0) or 0.0)
        return int(max(0.0, silence - 0.1) * 16000)

    @staticmethod
    def _diar_position(d) -> int | None:
        try:
            return d.position()
        except Exception:
            log.exception("diarizer position failed")
            return None

    def _decide_speaker(self, text: str = "") -> dict | None:
        """Who spoke the utterance just transcribed (spec: turn check). None when diarization is off.

        Waits (polling every 20 ms) up to diar_wait_ms for the diarizer's timeline to cover the utterance.
        Fails open: a timeout, a diarizer that fails or is switched off meanwhile, a window that a reset made
        invalid, or any diarizer exception gives "unknown", which gets a turn."""
        d = self._active_diarizer()
        if d is None:
            return None
        with self._state_lock:
            window, epoch, wait_ms = self._last_window, self._diar_epoch, self.diar_wait_ms
            self._last_window = None   # each completed window is decided once
        start, end = (None, None) if window is None or window[2] != epoch else window[:2]
        self.timer.mark("diar_start")
        speaker: int | str = "unknown"
        lag, note = 0, None
        judge = getattr(d, "judge_turn", None)   # an isolator that goes by more than who spoke most (also gets the text)
        try:
            if start is not None and end is not None and start < end:
                covered = d.covered()
                lag = max(0, end - covered)
                deadline = time.monotonic() + wait_ms / 1000
                # The epoch is read without a lock (an int): a reset during the wait ends it at once.
                while (covered < end and time.monotonic() < deadline and self._active_diarizer() is d
                       and self._diar_epoch == epoch):
                    time.sleep(0.02)
                    covered = d.covered()
                if covered >= end and self._active_diarizer() is d and self._diar_epoch == epoch:
                    if judge is not None:
                        found, note = judge(start, end, text)
                    else:
                        found = d.speaker_between(start, end)
                    # A reset that raced speaker_between may have answered from the new clock.
                    if found is not None and self._diar_epoch == epoch:
                        speaker = found
        except Exception:
            log.exception("speaker decision failed; passing the turn as unknown")
            speaker = "unknown"
        self.timer.mark("diar_done")
        fields = {"diarization": True, "diar_mode": d.mode, "diar_speaker": speaker, "diar_lag_ms": round(lag / 16)}
        return fields if note is None else {**fields, "diar_note": note}

    def _diar_turn_fields(self) -> dict:
        """The diarization fields of a turn record with no speaker decision (typed turns, or off)."""
        d = self._active_diarizer()
        rtf = None
        if d is not None:
            try:
                rtf = d.rtf()
            except Exception:
                log.exception("diarizer rtf failed")
        with self._state_lock:
            rejects = self._diar_rejects
        return {"diarization": d is not None, "diar_mode": d.mode if d is not None else None,
                "diar_speaker": None, "diar_lag_ms": None, "diar_rejects": rejects, "diar_rtf": rtf}

    # ---------- v3: RAG settings (spec §4.5) ----------

    def _update_rag(self, cmd: dict) -> None:
        rag = self.rag
        if rag is None:
            self._error("bad_command", "RAG is not available")
            return
        if self._turn_lock.locked():
            self._error("rag_busy", "Wait for the reply to finish before changing RAG settings.")
            # resync the RAG tab's drafts; off the event loop (config_event probes Ollama)
            self._spawn(lambda: self._emit_rag_config(rag), "rag-config")
            return
        patch = {k: v for k, v in cmd.items() if k != "type"}

        def run() -> None:
            # Off the event loop: loading an embedder takes seconds.
            from voicebot.rag.service import RagError
            # The service emits rag_config itself after a successful update and after a
            # failed switch (RagError); the session adds one where the service did not.
            try:
                rag.update(patch)
            except ValueError as e:
                self._error("bad_settings", str(e))
                self._emit_rag_config(rag)
            except RagError as e:  # the switch failed; the previous embedder stays
                self._error("rag_error", str(e))
            except Exception as e:
                log.exception("update_rag failed")
                self._error("rag_error", str(e))
                self._emit_rag_config(rag)
        self._spawn(run, "rag-update")

    def _emit_rag_config(self, rag) -> None:
        try:
            self._emit(rag.config_event())
        except Exception:
            log.exception("rag config_event failed")

    # ---------- v2: model switching (spec §4.4) ----------

    def on_partial(self, text: str) -> None:
        """Realtime STT partial (recorder's on_realtime_transcription_update). Dropped during a turn,
        after the words-mode barge-in check: the first partial that is not noise fires it."""
        with self._state_lock:
            fire = (self._barge_turn if self._barge_turn is not None and not self._barge_fired
                    and self._barge_mode == "words" and not self._barge_words_rejected
                    and not is_noise(text) else None)
        if fire is not None:
            self._confirm_barge(fire)
        if self._turn_lock.locked():
            return
        self._emit({"type": "user_partial", "text": text})

    def _select_model(self, cmd: dict) -> None:
        role, slug = cmd.get("role"), cmd.get("slug")
        if self._turn_lock.locked() or self._switching.locked():
            self._error("busy", "Models can only be switched while idle.")
            return
        if self.models is None:
            self._error("bad_model", "model switching is not available")
            return
        from voicebot.models import ModelError
        try:
            self.models.validate(role, slug)
        except ModelError as e:
            self._error("bad_model", str(e))
            return
        if role == "llm" and not getattr(self.backend, "switchable", False):
            self._error("bad_model", LLM_NOT_SWITCHABLE)
            return
        if not self._switching.acquire(blocking=False):
            self._error("busy", "A model switch is already in progress.")
            return
        self._spawn(lambda: self._run_switch(role, slug), "model-switch")

    def _pause_listening(self) -> bool:
        """Stop the listen loop and wait for it, so the recorder can be replaced. Returns whether it was on."""
        was = self._listening
        listener = self._listen_thread
        self._listening = False
        self._listen_gen += 1
        with self._state_lock:
            self._recording = False   # the recorder is aborted and replaced: its on_recording_stop never comes
        if listener is not None and listener.is_alive():
            recorder = self.audio.recorder

            def abort() -> None:
                try:
                    recorder.abort()
                except Exception:
                    log.exception("recorder.abort failed")
            aborter = threading.Thread(target=abort, name="stt-abort-switch", daemon=True)
            aborter.start()
            aborter.join(timeout=2)
            listener.join(timeout=10)
        return was

    def _run_switch(self, role: str, slug: str) -> None:
        from voicebot.models import ModelError
        t0 = time.monotonic()
        was_listening = False
        with self._state_lock:
            self._barge_pending = None   # the recorder is replaced: no transcript will settle it
        try:
            self._emit({"type": "model_status", "role": role, "slug": slug, "state": "loading"})
            stt = role in ("stt_final", "stt_realtime")
            if stt:
                was_listening = self._pause_listening()
            with self._turn_lock:
                try:
                    if role == "tts":
                        self._install_stream(self.models.switch_tts(slug, self.stream))
                    elif role == "llm":
                        self.models.switch_llm(slug, self.backend)
                        with self._state_lock:   # a new dict: the info given at construction may be shared
                            self.info = {**self.info, "model_label": getattr(self.backend, "model_label", slug)}
                    else:
                        self.audio.set_recorder(self.models.switch_stt(role, slug, self.audio.recorder))
                except ModelError as e:
                    if e.restored is not None:
                        if role == "tts":
                            self._install_stream(e.restored)
                        else:
                            self.audio.set_recorder(e.restored)
                    self._emit({"type": "model_status", "role": role, "slug": slug, "state": "failed",
                                "message": str(e)})
                    self._write_event({"event": "model_switch", "role": role, "slug": slug, "state": "failed",
                                       "reason": str(e)})
                    return
            load_ms = round((time.monotonic() - t0) * 1000)
            self._emit({"type": "model_status", "role": role, "slug": slug, "state": "ready", "load_ms": load_ms})
            self._write_event({"event": "model_switch", "role": role, "slug": slug, "state": "ready",
                               "load_ms": load_ms})
            if role != "tts":
                with self._state_lock:
                    if self.barge_in_mode == "words" and not self.barge_words_available():
                        self.barge_in_mode = "onset"
                self._emit({"type": "config", **self.config()})
        except Exception as e:
            log.exception("model switch %s=%s failed", role, slug)
            self._emit({"type": "model_status", "role": role, "slug": slug, "state": "failed", "message": str(e)})
        finally:
            self._reset_diarizer()   # after any switch, success or failure
            self._switching.release()
            if was_listening:
                self._start_listening({})
            elif not self._turn_lock.locked():
                self._set_status("listening" if self._listening else "idle")   # TTS/LLM switches leave the mic on

    def _install_stream(self, stream) -> None:
        """Use a new TTS stream: refresh voices and, in browser mode, the output format (spec §4.4)."""
        self.stream = stream
        try:
            voices = list_voices(stream)
        except Exception:
            voices = []
        entry = self.models.entry("tts") if self.models is not None else None
        with self._state_lock:
            self.voices = voices or ["default"]
            preferred = entry.voice if entry is not None else None
            self.voice = preferred if preferred in self.voices else self.voices[0]
            self._pending_voice = None
        if self.audio.output_format is not None:
            self.audio.set_output_format(tts_output_format(stream))
            self._emit({"type": "config", **self.config()})

    def _on_tool_call(self, turn_id: int, call: dict) -> None:
        self._emit({"type": "tool_call", "turn_id": turn_id, **call})
        self._stamp_start(call)   # after the emit: the UI needs no copy

    def _has_line_voice(self) -> bool:
        return callable(getattr(getattr(self.stream, "engine", None), "speak_aside", None))

    def _line_text(self, text: str) -> str:
        """A quick line as the TTS gets it: the same rewriting as a reply's own sentences."""
        text = self._speakable(text)
        return self.translit.convert(text) if self.translit is not None else text

    def _set_jev(self, on: bool) -> bool:
        """Switches the Jev pipeline from the next turn on. False: it could not be made (no factory, no API key)."""
        self.turn_assist = self.jev_factory() if on and self.jev_factory is not None else None
        return not on or self.turn_assist is not None

    def _stamp_start(self, call: dict) -> None:
        """When a step that just ended (a tool or LLM call) started, from the turn's origin, for the log's timeline."""
        done = self.timer.since_origin_ms()
        if done is not None:
            call["at_ms"] = done - int(call.get("ms") or 0)

    def _clear(self, _cmd: dict) -> None:
        with self._instr_lock:   # queued instructions belonged to the cleared conversation
            self._instructions.clear()
            self._instr_gen += 1
        # The per-conversation log (logs/turns/) starts a new file at the next turn.
        self._write_event({"event": "conversation_cleared"})
        self._disarm()
        with self._state_lock:
            self._barge_pending = None
            self._unanswered = None
            self._clear_gen += 1
            self.conversation.clear()
        self._reset_diarizer()

    # ---------- barge-in (spec §2) ----------
    # Public recorder callbacks, called from RealtimeSTT's threads at any time. Each one reads and
    # changes the arming state under _state_lock, and fires (which emits and calls _stop_speaking,
    # both taking locks of their own) only after releasing it.

    def on_recording_start(self) -> None:
        if self.stt_stream is not None:
            try:
                self.stt_stream.on_recording_start(self.audio.recorder)
            except Exception:
                log.exception("streaming STT on_recording_start failed")
        d = self._active_diarizer()
        with self._state_lock:
            self._recording = True
            self._rec_wall = time.time()
            # The utterance window starts before the VAD start by the recorder's pre-roll. A stale window
            # from before diarization was switched on must not be reused, so it is cleared when off.
            pos = self._diar_position(d) if d is not None else None
            self._utt_start = max(0, pos - self._pre_samples()) if pos is not None else None
            self._utt_end = None
            self._barge_words_rejected = False   # a new recording may be another speaker
            if self._barge_turn is None or self._barge_fired:
                return
            turn = self._barge_turn
            self._mark_onset_locked(self._utt_start)
            fire = self._barge_mode == "onset" and self._start_barge_timer_locked()
        if fire:
            self._confirm_barge(turn)

    def on_recording_stop(self) -> None:
        d = self._active_diarizer()
        with self._state_lock:
            self._recording = False
            pos = self._diar_position(d) if d is not None else None
            self._utt_end = max(0, pos - self._quiet_samples()) if pos is not None else None
            self._last_window = (self._utt_start, self._utt_end, self._diar_epoch)
            if self._barge_turn is None or self._barge_fired:
                return
            # A running speaker check owns the onset: it fires (and needs the mark) or rejects and counts it.
            if self._barge_mode == "words" and self.timer.has("barge_onset") and not self._barge_checking:
                self._barge_false += 1   # the recording ended without a real word: a cough or a noise
                self.timer.unmark("barge_onset")
            elif self._barge_mode == "onset" and self._barge_timer is not None:
                # The recording ended before min_ms without a pause callback. A pause that came first
                # already cancelled the timer and counted it, so this cannot count twice.
                self._barge_timer.cancel()
                self._barge_timer = None
                self.timer.unmark("barge_onset")
                self._barge_false += 1

    def on_speech_pause(self) -> None:
        """Recorder on_turn_detection_start: the speech paused before the onset timer ran out."""
        with self._state_lock:
            t = self._barge_timer
            if self._barge_turn is None or self._barge_fired or self._barge_mode != "onset" or t is None:
                return
            t.cancel()
            self._barge_timer = None
            self.timer.unmark("barge_onset")
            self._barge_false += 1

    def on_speech_resume(self) -> None:
        """Recorder on_turn_detection_stop: speech resumed inside the same recording, so arm the onset
        again (RealtimeSTT fires no second on_recording_start). It also fires after a recording ends;
        _recording is False then and nothing happens. A running speaker check keeps its onset."""
        d = self._active_diarizer()
        with self._state_lock:
            if (self._barge_turn is None or self._barge_fired or self._barge_mode != "onset"
                    or not self._recording or self._barge_timer is not None or self._barge_checking):
                return
            turn = self._barge_turn
            # Like on_recording_start: VAD reports the resume late, so the onset reaches back by the pre-roll
            # (an onset at position() would leave the check an empty window, which never decides).
            pos = self._diar_position(d) if d is not None else None
            self._mark_onset_locked(max(0, pos - self._pre_samples()) if pos is not None else None)
            fire = self._start_barge_timer_locked()
        if fire:
            self._confirm_barge(turn)

    def _mark_onset_locked(self, sample: int | None) -> None:
        """Mark barge_onset and where it starts on the diarizer's timeline (caller holds _state_lock)."""
        self.timer.mark("barge_onset")
        self._barge_onset_sample = sample
        self._barge_onset_gen += 1

    def _start_barge_timer_locked(self) -> bool:
        """Start the onset timer (caller holds _state_lock). Returns True when it must fire at once."""
        if self._barge_timer is not None:
            return False
        if self._barge_min_ms <= 0:
            return True
        turn = self._barge_turn

        def due() -> None:
            with self._state_lock:
                if self._barge_timer is not t:   # cancelled, disarmed or replaced: a late callback
                    return
                self._barge_timer = None
            self._confirm_barge(turn)
        t = threading.Timer(self._barge_min_ms / 1000, due)
        t.daemon = True
        self._barge_timer = t
        t.start()
        return False

    def _confirm_barge(self, turn_id: int | None) -> None:
        """A barge-in trigger. Diarization off: fire at once on this thread (v3). On: only Speaker 0 may
        interrupt, so a check runs on its own thread (never blocking RealtimeSTT's callback threads). One
        check at a time; a trigger that comes during one is remembered and checked after it if it still
        applies (a newer onset), else dropped."""
        d = self._active_diarizer()
        if d is None:
            self._fire_barge(turn_id)
            return
        with self._state_lock:
            if turn_id is None or self._barge_turn != turn_id or self._barge_fired:
                return
            if self._barge_checking:
                self._barge_recheck = turn_id
                return
            self._barge_checking = True
            self._barge_recheck = None
        try:
            self._spawn(lambda: self._barge_check(turn_id, d), "barge-check")
        except Exception:
            log.exception("starting the barge-in check failed; firing (fail open)")
            with self._state_lock:
                self._barge_checking = False
            self._fire_barge(turn_id)

    def _barge_check(self, turn_id: int, d) -> None:
        """The check thread: decide, then fire, reject or stop. Always clears _barge_checking."""
        try:
            while True:
                verdict, gen = self._barge_verdict(turn_id, d)
                if verdict == "fire":
                    self._fire_barge(turn_id)
                    return
                with self._state_lock:
                    if verdict == "reject" and self._barge_turn == turn_id and not self._barge_fired:
                        self._diar_rejects += 1
                        if self._barge_onset_gen == gen:   # still the onset that was checked
                            self.timer.unmark("barge_onset")
                            if self._barge_mode == "words":
                                self._barge_words_rejected = True
                            self._barge_recheck = None     # later triggers of this onset are the same speaker
                    nxt, self._barge_recheck = self._barge_recheck, None
                    if nxt is None or nxt != self._barge_turn or self._barge_fired:
                        return
                    turn_id = nxt                          # a newer onset was triggered meanwhile: check it
        finally:
            with self._state_lock:
                self._barge_checking = False
                self._barge_recheck = None

    def _barge_verdict(self, turn_id: int, d) -> tuple[str, int]:
        """("fire" | "reject" | "stop", onset generation). Fixes the window end once, then polls every
        BARGE_POLL_S up to diar_wait_ms while the diarizer has not covered it. Fails open: an unknown
        onset, a timeout, a diarizer that is gone or reset, or any diarizer exception gives "fire"."""
        with self._state_lock:
            onset, gen = self._barge_onset_sample, self._barge_onset_gen
            epoch, wait_ms, primary = self._diar_epoch, self.diar_wait_ms, self._diar_primary
        try:
            if onset is None or primary is None:
                return "fire", gen
            end = d.position()
            deadline = time.monotonic() + wait_ms / 1000
            interrupts = getattr(d, "interrupts", None)
            while True:
                with self._state_lock:
                    if self._barge_turn != turn_id or self._barge_fired:
                        return "stop", gen
                    recording = self._recording
                # The epoch is read without a lock (an int), as in _decide_speaker.
                if self._active_diarizer() is not d or self._diar_epoch != epoch:
                    return "fire", gen
                if interrupts is not None:
                    # Goes by the speech so far, for as long as it lasts: the customer may join in over somebody else.
                    if interrupts(onset):
                        return "fire", gen
                    if not recording:
                        return "reject", gen
                    time.sleep(BARGE_POLL_S)
                    continue
                share = d.share(primary, onset, end)
                if self._diar_epoch != epoch:   # a reset raced share(): its answer may be on the new clock
                    return "fire", gen
                if share is not None:
                    if share >= BARGE_SHARE:
                        return "fire", gen
                    log.info("barge-in on turn %d rejected: speaker %d share %.2f", turn_id, primary, share)
                    return "reject", gen
                if d.covered() >= end:
                    # Covered but no voiced frame (a cough, quiet echo, early audio after a reset): the
                    # window can no longer change, so waiting cannot help. Fail open at once.
                    return "fire", gen
                if time.monotonic() >= deadline:
                    return "fire", gen
                time.sleep(BARGE_POLL_S)
        except Exception:
            log.exception("barge-in speaker check failed; firing (fail open)")
            return "fire", gen

    def _fire_barge(self, turn_id: int | None) -> None:
        """Fire the barge-in once per armed turn: mark barge_in, tell the browser, stop the reply."""
        with self._state_lock:
            if turn_id is None or self._barge_turn != turn_id or self._barge_fired:
                return
            self._barge_fired = True
            if self._barge_timer is not None:
                self._barge_timer.cancel()
                self._barge_timer = None
            # Marked under the lock: the turn disarms under it before timer.reset(), so this
            # mark can never land on the next turn's timer.
            self.timer.mark("barge_in")
            self._barge_pending = {"turn_id": turn_id, "barge_in_mode": self._barge_mode,
                                   "barge_in_min_ms": self._barge_min_ms}
        # Cut first: audio or reveal events sent before barge_in would reach the browser after its flush.
        self._stop_speaking({}, turn_id=turn_id)
        self._emit({"type": "barge_in", "turn_id": turn_id})

    def _disarm(self) -> None:
        with self._state_lock:
            if self._barge_timer is not None:
                self._barge_timer.cancel()
                self._barge_timer = None
            self._barge_turn = None

    # ---------- loops ----------

    def _spawn(self, target: Callable[[], None], name: str) -> threading.Thread:
        t = threading.Thread(target=target, name=name, daemon=True)
        self._threads = [x for x in self._threads if x.is_alive()] + [t]
        t.start()
        return t

    def _listen_loop(self, gen: int, previous: threading.Thread | None) -> None:
        # A quick Mic off -> on can start this run while the previous one is still inside
        # recorder.text() (its abort runs on a helper thread) or a turn. RealtimeSTT is not
        # safe for two concurrent text() calls, so wait for it to finish first.
        if previous is not None and previous is not threading.current_thread():
            previous.join()
        if gen == self._listen_gen:
            # No recording can be in progress before this run's first text(): drop a flag left by an
            # earlier run whose abort() raced an on_recording_start.
            with self._state_lock:
                self._recording = False
        recorder = self.audio.recorder

        def current() -> bool:
            return self._listening and gen == self._listen_gen

        dropped = False
        while current():
            self._set_status("listening")
            try:
                text = self.stt_stream.text(recorder) if self.stt_stream is not None else recorder.text()
            except Exception as e:
                log.exception("STT failed")
                self._error("stt_error", str(e))
                break
            if not current():
                break
            text = self._fixed_transcript(text)
            noise = is_noise(text)
            with self._state_lock:
                pending, self._barge_pending = self._barge_pending, None
            if pending is not None and noise:
                self._log_false_fire(pending)
                if self.resume_instruction:   # nothing was said: go on instead of leaving the caller in silence
                    self.inject_instruction(self.resume_instruction)
            if noise:
                # Under _turn_lock: an armed typed turn leaves the mic open, and its marks must survive.
                with self._turn_lock:
                    self.timer.reset()
                continue
            with self._turn_lock:
                self.timer.mark("stt_done")
                text = text.strip()
                diar = self._decide_speaker(text)
                if not current():
                    # Mic off or close() during the decision wait (up to diar_wait_ms): drop the transcript,
                    # as the check before the decision does.
                    self.timer.reset()
                    dropped = True
                    break
                if diar is not None and self._other_speaker(diar["diar_speaker"]):
                    if pending is not None:
                        # The barge-in check passed (or failed open) but the turn check says another speaker.
                        log.info("barge-in on turn %d fired, but its utterance was speaker %s: ignored",
                                 pending["turn_id"], diar["diar_speaker"])
                    if self.stt_stream is not None:
                        self.stt_stream.discard()
                    self._ignore_speaker(text, diar)
                    continue
                self._run_turn(text, source="voice", diar_fields=diar)
        if gen == self._listen_gen:  # an older run must not switch off a newer one
            if self._listening:
                self._listening = False
                if not self._turn_lock.locked():
                    self._set_status("idle")
            elif dropped and not self._turn_lock.locked():
                # Mic off found the turn lock held by the decision, so it could not report idle itself.
                self._set_status("idle")

    def _fixed_transcript(self, text: str) -> str:
        """The transcript through transcript_hook(text, audio), if one is set; a failing hook keeps the text."""
        if self.transcript_hook is None or not (text or "").strip():
            return text
        audio = self.stt_stream.last_turn_audio() if self.stt_stream is not None else None
        try:
            return self.transcript_hook(text, audio) or text
        except Exception:
            log.exception("transcript_hook failed; keeping the transcript")
            return text

    def _ignore_speaker(self, text: str, diar: dict) -> None:
        """Another speaker's utterance (caller holds _turn_lock): shown as ignored, logged, no turn."""
        speaker = diar["diar_speaker"]
        start, done = self.timer.get("diar_start"), self.timer.get("diar_done")
        wait_ms = round((done - start) * 1000) if start is not None and done is not None else None
        note = {"note": diar["diar_note"]} if diar.get("diar_note") else {}
        self._emit({"type": "user_transcript", "text": text, "turn_id": None, "speaker": speaker, "ignored": True, **note})
        log.info("ignored speaker %d", speaker)
        self._write_event({"event": "diar_ignored", "speaker": speaker, "text": text, "diar_wait_ms": wait_ms,
                           "diar_mode": diar["diar_mode"], **note})
        self.timer.reset()

    def _log_false_fire(self, pending: dict) -> None:
        """A fired barge-in whose utterance transcribed as noise: one event record (spec §2 step 3, §4)."""
        log.info("barge-in on turn %d was a false fire (noise transcript)", pending["turn_id"])
        self._write_event({"event": "barge_false_fire", **pending})

    def _write_event(self, record: dict) -> None:
        """One event record for metrics_sink: the record plus ts, the server info and the model slugs."""
        if self.metrics_sink is None:
            return
        record = {"event": record.get("event"), "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                  **record, **self.info}
        if self.models is not None:
            m = self.models.current
            record.update(stt_final=m.get("stt_final"), stt_realtime=m.get("stt_realtime", "off"),
                          tts_model=m.get("tts"))
        try:
            self.metrics_sink(record)
        except Exception:
            log.exception("metrics_sink failed")

    def _reply_filtered(self, chunks: Iterable[str]) -> Iterator[str]:
        """The reply through a fresh reply filter (reply_filter_factory), if there is one."""
        if self.reply_filter_factory is None:
            yield from chunks
            return
        reply_filter = self.reply_filter_factory()
        for chunk in chunks:
            out = reply_filter.feed(chunk)
            if out:
                yield out
        tail = reply_filter.finish()
        if tail:
            yield tail

    def _marked(self, chunks: Iterable[str]) -> Iterator[str]:
        """Mark llm_first_token on the first raw chunk and llm_done when the backend stream ends."""
        for chunk in chunks:
            self.timer.mark("llm_first_token")
            yield chunk
        self.timer.mark("llm_done")

    def _arm_barge(self, turn_id: int, source: str, stop_event: threading.Event) -> tuple[bool, int, bool]:
        """Arms barge-in for this turn: (armed, barge_min_ms, fire_now). A voice turn is always armed (unless off);
        a typed turn or the greeting only while the mic listens."""
        fire_now = False
        with self._state_lock:   # barge-in settings are read once per turn (spec §2)
            barge_mode, barge_min_ms = self.barge_in_mode, self.barge_in_min_ms
            armed = barge_mode != "off" and (source == "voice" or self._listening)
            if armed:
                # Before the turn is armed: a callback that sees it armed may mark at once, and the
                # barge utterance's STT marks belong to the next turn.
                self.timer.hold()
            self._barge_turn = turn_id if armed else None
            self._barge_mode = barge_mode if armed else "off"
            self._barge_min_ms = barge_min_ms
            self._barge_fired = stop_event.is_set()   # a Stop that came before arming keeps it disarmed
            self._barge_false = 0
            self._diar_rejects = 0
            self._barge_timer = None
            if armed and self._recording and not self._barge_fired:
                # The user is already mid-utterance (e.g. during a typed turn): no on_recording_start
                # will come for it, so the onset starts now (words mode: the mark only, no timer).
                self._mark_onset_locked(self._utt_start)
                if barge_mode == "onset":
                    fire_now = self._start_barge_timer_locked()
        return armed, barge_min_ms, fire_now

    def _run_turn(self, text: str, *, source: str, diar_fields: dict | None = None,
                  instruction: str | None = None) -> None:
        """instruction: a hidden instruction turn (inject_instruction): the instruction is the LLM's user message (in
        history too) but no user_transcript is emitted and the record's transcript stays text ("")."""
        llm_user = instruction if instruction is not None else text
        if self._unanswered and instruction is None:
            llm_user = f"{self._unanswered} {text}"
        self._unanswered = None
        stop_event = threading.Event()
        turn_wall = time.time()
        with self._state_lock:
            # A voice turn's STT windows start with its utterance; a typed turn has none before now.
            stt_wall = min(self._rec_wall, turn_wall) if source == "voice" and self._rec_wall is not None else turn_wall
            self._turn_id += 1
            turn_id = self._turn_id
            self._current_turn = turn_id
            self._stop_event = stop_event
            self._ack.clear()
            self._cut.clear()
            self._cut_heard = None
            params = self.params
            voice, self._pending_voice = self._pending_voice, None
            messages = self.conversation.messages(llm_user)
            gen = self._clear_gen
            backend = self.backend
            tool_turn = (ToolTurn(backend, self.shop, self.shop.schemas(), on_call=lambda c: self._on_tool_call(turn_id, c),
                                  on_tools=lambda calls: hear_tools(calls), on_llm=self._stamp_start,
                                  first_plan=(lambda done: assist[0].plan(done) if assist else done(None))
                                  if self.turn_assist is not None and instruction is None else None)
                         if self.tools_enabled and getattr(backend, "supports_tools", False) else None)
        rag_settings = self.rag.settings if self.rag is not None else None  # the RAG switch at turn start
        diar_record = self._diar_turn_fields()   # the diarization switch at turn start
        if diar_fields is not None:   # a voice turn's speaker decision
            diar_record.update(diar_fields)
        rag_on = rag_settings is not None and rag_settings.enabled and instruction is None
        rag_fields: dict = {
            "rag_enabled": rag_on,
            "rag_embedder": rag_settings.embedder if rag_on else None,
            "rag_top_k": rag_settings.top_k if rag_on else None,
            "rag_min_score": rag_settings.min_score if rag_on else None,
            "rag_max_context_chars": rag_settings.max_context_chars if rag_on else None,
            "rag_chunk_size": rag_settings.chunk_size if rag_on else None,
            "rag_chunk_overlap": rag_settings.chunk_overlap if rag_on else None,
            "rag_chunks_used": 0,
            "rag_context_chars": 0,
        }
        parts: list[str] = []
        errors: list[BaseException] = []
        consumed: list[bool] = []  # set once TTS starts reading the LLM stream
        browser = self.audio.output_format is not None
        filled: list[bool] = []   # a quick line or a filler clip was played in this reply
        assist: list = []         # turn_assist's helper, once started
        assist_at: list = []

        def say_line(text: str) -> bool:
            """A short line while the answer is worked out; not once the answer has begun."""
            if not self._has_line_voice() or not browser or parts or stop_event.is_set():
                return False
            try:
                pcm = self.stream.engine.speak_aside(self._line_text(text))
                if not pcm or parts or stop_event.is_set():
                    return False
                filled.append(True)
                self.audio.play_lead(pcm, on_first_audio)
                return True
            except Exception:
                log.exception("turn %d: the quick line could not be played", turn_id)
                return False

        def play_filler(names: list[str]) -> None:
            """A short ready clip ("one moment") while the reply's tools run, if nothing was said yet."""
            if not self.quick_replies or self.tool_filler is None or not browser or parts or filled or stop_event.is_set():
                return
            try:
                pcm = self.tool_filler(names)
                if pcm:
                    filled.append(True)
                    self.audio.play_lead(pcm, on_first_audio)
            except Exception:
                log.exception("turn %d: the filler could not be played", turn_id)

        def hear_tools(calls: list[dict]) -> None:
            if assist:
                try:
                    assist[0].tools(calls)
                except Exception:
                    log.exception("turn %d: the turn helper failed", turn_id)
                if self._has_line_voice():
                    return
            play_filler([c["name"] for c in calls])

        def start_assist() -> None:
            if self.turn_assist is None or tool_turn is None or instruction is not None:
                return
            try:
                assist_at.append(self.timer.since_origin_ms())
                assist.append(self.turn_assist(messages, say_line if self.quick_replies else None))
            except Exception:
                log.exception("turn %d: the turn helper could not start", turn_id)

        def generate():
            source = (tool_turn.stream(messages, params, stop_event) if tool_turn is not None
                      else backend.stream(messages, params, stop_event))
            speak = self.translit.streamer() if self.translit is not None else None
            units = self._hook_units()
            for chunk in filter_stream(self._reply_filtered(self._marked(source))):
                if stop_event.is_set():
                    break
                self.timer.mark("first_text")
                parts.append(chunk)
                self._emit({"type": "assistant_delta", "text": chunk})
                heard_text = units.feed(chunk) if units is not None else chunk
                spoken = speak.feed(heard_text) if speak is not None else heard_text
                if spoken:
                    yield spoken
            if units is not None and not stop_event.is_set():
                rest = units.finish()
                rest = speak.feed(rest) if speak is not None and rest else rest
                if rest:
                    yield rest
            if speak is not None and not stop_event.is_set():
                tail = speak.finish()
                if tail:
                    yield tail

        def tokens():
            # Exceptions are captured here, not raised: RealtimeTTS consumes this
            # iterator on its own thread, where a raise would be lost.
            consumed.append(True)
            attempt = 0
            while True:
                try:
                    yield from generate()
                    return
                except Exception as e:
                    # llm_retries: an LLM that fails before any text or tool call is asked again.
                    retry = (attempt < self.llm_retries and not parts and not stop_event.is_set()
                             and not (tool_turn is not None and tool_turn.calls))
                    if not retry:
                        errors.append(e)
                        return
                    attempt += 1
                    log.warning("turn %d: the LLM failed before replying (%s); asking again", turn_id, e)

        def on_first_audio() -> None:
            self.timer.mark("tts_first_audio")
            if not browser:
                self.timer.mark("playback_started")  # server mode: the PC speakers start now
            self._set_status("speaking")

        def on_sentence(sentence: str, at_s: float | None) -> None:
            self.timer.mark("first_sentence")  # the first mark wins: when TTS got the reply's first sentence
            # The browser shows each sentence when its playback reaches at_s (None: show at once).
            if not stop_event.is_set():
                self._emit({"type": "assistant_segment", "turn_id": turn_id, "text": sentence, "at_s": at_s})

        def on_words(sentence: str, word_s: list[float] | None, end_s: float) -> None:
            # After the sentence above is synthesized: when each of its words starts on the reply clock
            # (None: the engine gave none, so the browser spreads the words up to end_s).
            if not stop_event.is_set():
                self._emit({"type": "assistant_words", "turn_id": turn_id, "word_s": word_s, "end_s": end_s})

        stopper = self._stopper
        if stopper is not None:
            stopper.join(timeout=5)  # let the previous turn's stop finish before playing again
        if instruction is None:
            transcript_event = {"type": "user_transcript", "text": text, "turn_id": turn_id}
            if diar_fields is not None:
                transcript_event["speaker"] = diar_fields["diar_speaker"]
            self._emit(transcript_event)
        armed, barge_min_ms, fire_now = self._arm_barge(turn_id, source, stop_event)
        if not armed:
            self.audio.mute_input(True)
        try:
            if fire_now:
                self._confirm_barge(turn_id)
            dropped = drain_audio_queue(self.stream)
            if dropped:
                log.info("dropped %d stale TTS audio chunks before turn %d", dropped, turn_id)
            if voice:
                set_voice(self.stream, voice)
            self._set_status("thinking")
            if rag_on:
                messages = self._retrieve(text, turn_id, rag_fields) or messages
            start_assist()
            self.stream.feed(tokens())
            audio_seconds = self.audio.play(self.stream, on_first_audio, on_sentence, on_words)
            take_crash = getattr(getattr(self.stream, "engine", None), "take_crash", None)
            crash = take_crash() if callable(take_crash) else None
            if crash:   # a TTS worker died during the reply (voicebot.bn.tts_worker); the next reply restarts it
                self._error("tts_error", f"Text-to-speech worker failed: {crash}")
            if not consumed and not stop_event.is_set():
                # RealtimeTTS failed on its own thread before reading the reply (it only prints the
                # error there). Without this the turn would end silently as an empty reply.
                log.error("turn %d: text-to-speech never read the LLM stream; see the RealtimeTTS error above", turn_id)
                self._error("tts_error", "Text-to-speech failed before speaking; see the server log.")
                if self._current_conversation(gen):
                    self._emit({"type": "assistant_done", "text": "", "interrupted": False, "heard": None})
                return
            if not errors:
                self._wait_for_browser_playback(audio_seconds, stop_event)
            self.timer.mark("play_done")

            if errors:
                e = errors[0]
                if isinstance(e, LLMError):
                    log.error("LLM error during turn %d: %s", turn_id, e)
                else:
                    log.error("unexpected error during turn %d", turn_id, exc_info=e)
                self._error("llm_error", str(e))
                apology = self._play_apology(browser)
                if self._current_conversation(gen):
                    self._emit({"type": "assistant_done", "text": apology, "interrupted": False, "heard": None})
                return

            reply = "".join(parts)
            interrupted = stop_event.is_set()
            heard = self._await_cut() if interrupted and browser else None
            # History keeps only what the user heard (spec §3): the acked text, nothing for an empty
            # ack, or the full reply when no ack came.
            stored = reply if heard is None else heard
            with self._state_lock:
                current = self._clear_gen == gen
                if current and stored:
                    self.conversation.add_exchange(llm_user, stored,
                                                   steps=tool_turn.steps if tool_turn is not None else None)
                elif current and interrupted and self.join_unanswered and instruction is None:
                    self._unanswered = llm_user
            if not current:
                # Cleared mid-turn (the call ended): its reply, done event and record belong to no conversation.
                log.info("turn %d: the conversation was cleared during the turn; its reply is dropped", turn_id)
                return
            self._emit({"type": "assistant_done", "text": reply, "interrupted": interrupted, "heard": heard})
            with self._state_lock:
                # Barge-in settings and counts, plus heard (also set by a Stop-button cut with barge-in off).
                interrupt_fields = {"barge_in_mode": self._barge_mode if armed else "off",
                                    "barge_in_min_ms": barge_min_ms, "barge_false_triggers": self._barge_false,
                                    "heard": heard}
                diar_record["diar_rejects"] = self._diar_rejects
            tool_fields = {"tools_enabled": tool_turn is not None,
                           "llm_reasoning": (getattr(backend, "reasoning", None)
                                             if getattr(backend, "supports_reasoning", False) else None)}
            if tool_turn is not None:
                tool_fields.update(tool_calls=tool_turn.calls, tool_ms=sum(c["ms"] for c in tool_turn.calls),
                                   llm_calls=tool_turn.llm_calls,
                                   filler=bool(filled))
                if assist:
                    tool_fields["assist"] = {"at_ms": assist_at[0], **assist[0].record()}
            self._finish_metrics(turn_id, source, interrupted, params, reply, text, rag_fields, interrupt_fields,
                                 diar_record, (stt_wall, turn_wall), tool_fields=tool_fields)
        except Exception as e:
            log.exception("turn %d failed", turn_id)
            self._error("llm_error", str(e))
        finally:
            if assist:
                assist[0].stop()
            self._disarm()
            # Every exit path: the TTS sentence timings of a turn that wrote no record (LLM error, TTS failure)
            # must not reach the next turn's record. audio.play has returned on all paths that reach here.
            discard = getattr(self.record_extras, "discard", None)
            if callable(discard):
                try:
                    discard()
                except Exception:
                    log.exception("record_extras.discard failed")
            with self._state_lock:
                self._stop_event = None
                self._current_turn = None
            self.timer.reset()
            if not armed:
                self.audio.mute_input(False)
            self._set_status("listening" if self._listening else "idle")

    def _play_apology(self, browser: bool) -> str:
        """Speaks the apology for a failed reply: the cached clip if there is one (browser audio), else apology_text
        through the TTS. Returns the text spoken."""
        clip = self.apology_clip
        if clip is not None and browser:
            fmt = self.audio.output_format or {}
            try:
                pcm = clip_pcm(clip[1], fmt.get("sample_rate", 24000), fmt.get("channels", 1))
            except Exception:
                log.exception("apology clip %s could not be read; synthesizing the apology", clip[1])
            else:
                self.audio.play_pcm(pcm, lambda: self._set_status("speaking"))
                return clip[0]
        self.stream.feed(self.apology_text)
        self.audio.play(self.stream, lambda: self._set_status("speaking"))
        return self.apology_text

    def _retrieve(self, text: str, turn_id: int, rag_fields: dict) -> list[dict] | None:
        """Retrieve context for this turn (spec §4.3). Returns the messages with the context in the
        system message, or None when no context was found. Never raises: a failure is reported
        as rag_error and the turn answers without context."""
        assert self.rag is not None
        self.timer.mark("retrieval_start")
        try:
            result = self.rag.retrieve(text)
            error = None
        except Exception as e:
            result, error = None, e
        self.timer.mark("retrieval_done")
        # Re-read the settings now: an embedder switch that overlapped this turn may have
        # changed what retrieve() actually used, and the log must name that.
        s = self.rag.settings
        rag_fields.update(rag_embedder=s.embedder, rag_top_k=s.top_k, rag_min_score=s.min_score,
                          rag_max_context_chars=s.max_context_chars, rag_chunk_size=s.chunk_size,
                          rag_chunk_overlap=s.chunk_overlap)
        if error is not None:
            log.warning("turn %d: RAG retrieval failed: %s", turn_id, error)
            rag_fields["rag_error"] = str(error)
            self._error("rag_error", str(error))
            return None
        assert result is not None
        if not result.context or not result.chunks:
            return None
        rag_fields.update(rag_chunks_used=len(result.chunks), rag_context_chars=len(result.context),
                          rag_hits=[{"name": h.name, "chunk": h.chunk, "score": round(h.score, 3)} for h in result.chunks],
                          rag_context=result.context)
        with self._state_lock:
            messages = self.conversation.messages(text, context=result.context)
        self._emit({"type": "rag_sources", "turn_id": turn_id, "sources": [
            {"name": h.name, "chunk": h.chunk, "score": h.score, "preview": h.text[:SOURCE_PREVIEW_CHARS]}
            for h in result.chunks]})
        return messages

    def _await_cut(self) -> str | None:
        """Wait up to ack_timeout for this turn's playback_cut; the heard text, or None without an ack."""
        self._cut.wait(self.ack_timeout)
        with self._state_lock:
            return self._cut_heard

    def _wait_for_browser_playback(self, audio_seconds: float | None, stop_event: threading.Event) -> None:
        """Browser mode: Kokoro synthesizes faster than real time, so play() returns while the
        browser still has audio queued. Keep the turn open (mic muted, status "speaking",
        Stop enabled) until that audio has played; Stop ends the wait at once."""
        if not audio_seconds or stop_event.is_set():
            return
        if not self.timer.has("playback_started"):
            self._ack.wait(self.ack_timeout)
        start = self.timer.get("playback_started") or self.timer.get("tts_first_audio")
        if start is None:
            return
        remaining = start + audio_seconds + PLAYBACK_MARGIN_S - self.timer.now()
        if remaining > 0:
            stop_event.wait(remaining)

    def _finish_metrics(self, turn_id: int, source: str, interrupted: bool, params: GenerationParams,
                        reply: str, transcript: str, rag_fields: dict, interrupt_fields: dict,
                        diar_record: dict, since: tuple[float, float] | None = None, *,
                        tool_fields: dict | None = None) -> None:
        report = self.timer.report()
        metrics = {"type": "metrics", "turn_id": turn_id, "source": source, "interrupted": interrupted, **report}
        spans = report["spans"]
        log.info("turn timing #%d (%s%s): %s", turn_id, source, ", interrupted" if interrupted else "",
                 " ".join(f"{k}={'-' if spans[k] is None else spans[k]}" for k in _LOG_SPANS))
        if self.metrics_sink is None:
            self._emit(metrics)
            return
        record = None
        try:
            record = self._turn_record(metrics, params, reply, transcript, rag_fields, interrupt_fields, diar_record,
                                       since, tool_fields)
        finally:
            # The UI's latency line gets the turn's whole TTS synthesis time (the record's per-sentence timings).
            tts = _tts_summary(record)
            if tts is not None:
                metrics["tts"] = tts
            self._emit(metrics)
        try:
            self.metrics_sink(record)
        except Exception:
            log.exception("metrics_sink failed")

    def _turn_record(self, metrics: dict, params: GenerationParams, reply: str, transcript: str, rag_fields: dict,
                     interrupt_fields: dict, diar_record: dict, since: tuple[float, float] | None,
                     tool_fields: dict | None) -> dict:
        record = {k: v for k, v in metrics.items() if k != "type"}
        record.update(ts=datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **self.info,
                      voice=self.voice, temperature=params.temperature, top_p=params.top_p,
                      max_tokens=params.max_tokens, reply_chars=len(reply), transcript=transcript, reply=reply)
        if self.models is not None:
            m = self.models.current
            record.update(stt_final=m.get("stt_final"), stt_realtime=m.get("stt_realtime", "off"),
                          tts_model=m.get("tts"), runtime=self.models.runtime())
        if self.record_extras is not None:
            try:
                now = time.time()
                extras = self.record_extras(*(since or (now, now)))
                # The session's own fields win; stt_model is the one intended override (the live STT slug, not the
                # startup setting in self.info).
                record.update({k: v for k, v in extras.items() if k not in record or k == "stt_model"})
            except Exception:
                log.exception("record_extras failed")
        # The per-turn log's timeline: the turn's origin as wall-clock time, and each TTS sentence's start from it.
        since = self.timer.since_origin_ms()
        if since is not None:
            record["origin_ts"] = (datetime.now(timezone.utc) - timedelta(milliseconds=since)).isoformat(timespec="milliseconds")
        for s in record.get("tts_sentences") or []:
            start = s.pop("start_perf", None) if isinstance(s, dict) else None
            if start is not None and since is not None:
                s["at_ms"] = self.timer.since_origin_ms(start)
        record.update(rag_fields)
        record.update(interrupt_fields)
        record.update(diar_record)
        record.update(tool_fields or {})
        record["word_align"] = self.word_align
        with self._state_lock:
            prompt, template = self.conversation.system_prompt, self.conversation.rag_template
        record["prompt_id"] = _prompt_id(prompt, template)
        if record["prompt_id"] != getattr(self, "_logged_prompt_id", None):
            # The full prompt is logged with the session's first turn and again whenever it changes; the other turns
            # name it by prompt_id.
            self._logged_prompt_id = record["prompt_id"]
            record.update(system_prompt=prompt, rag_template=template)
        return record

    def close(self) -> None:
        with self._settings_lock:
            self._closed = True
            self._settings_queue.clear()   # the settings thread stops at its next command
        self._listening = False
        self._listen_gen += 1
        self._disarm()
        with self._state_lock:
            self._recording = False
            self._barge_pending = None
        # Abort only to wake a listen thread blocked in recorder.text(). RealtimeSTT's abort()
        # waits forever when no text() is running and the recorder was left 'transcribing'
        # (after any Mic on -> off), so never call it unguarded and never wait unbounded.
        listener = self._listen_thread
        if listener is not None and listener.is_alive():
            def abort() -> None:
                try:
                    self.audio.recorder.abort()
                except Exception:
                    log.exception("recorder.abort failed")
            aborter = threading.Thread(target=abort, name="stt-abort-close", daemon=True)
            aborter.start()
            aborter.join(timeout=2)
        self._stop_speaking({})
        was_on = False
        with self._diar_lock:
            self._diar_wanted = False   # a load still running will not enable it
            d = self._diarizer
            if self.diarization:
                self.audio.diarizer = None
                self.diarization = False
                was_on = True
        if was_on:
            # Pairs the run's diarizer_on in turns.jsonl. Best effort: close() never raises.
            try:
                self._write_event({"event": "diarizer_off", "reason": "close"})
            except Exception:
                log.exception("writing the diarizer_off event failed")
        if d is not None:
            try:
                d.stop()
            except Exception:
                log.exception("stopping the diarizer failed")
        for t in [self._listen_thread, self._stopper, *self._threads]:
            if t is not None and t is not threading.current_thread():
                t.join(timeout=5)
        if self.stt_stream is not None:
            try:
                self.stt_stream.close()
            except Exception:
                log.exception("closing the streaming transcriber failed")
