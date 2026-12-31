"""One call on a slot (spec §5): resolves the ticket into the call's context, sets the session's prompt and tools,
plays the greeting, serves the browser's commands and finalizes the call's records when it ends.

The socket runs start() on a thread bounded by the heartbeat, on_command() on the call's serial worker, and end()
whenever the call ends, possibly while a timed-out start() or an on_command() is still running. One lock guards the
state transitions and everything that touches the slot's session, so a start that finishes after end() leaves the
slot alone and finalizes only what it wrote itself.
"""

import logging
import random
import re
import threading
import time
from pathlib import Path
from typing import Callable

from reapp.agent import booking_consent, client_history
from reapp.agent.booking import (BOOKING_FAILED, FormOutcome, confirm_form, edit_form, extract_customer_name,
                                 submit_form, submitted_instruction)
from reapp.agent.persona import build_system_prompt
from reapp.agent.prompt_defaults import SPOKEN_GREETINGS
from reapp.agent.session_context import resolve_call
from reapp.agent.tools._datetime import spoken_local_bn
from reapp.agent.viewing_context import set_viewing
from reapp.agent.tools.registry import tools_for
from reapp.agent.userdata import SessionUserdata
from reapp.services import agent_config_service
from reapp.services.agent_config_service import ResolvedAgentConfig, render_template
from revoice.app import CLOSE_INTERNAL_ERROR, CLOSE_SERVICE_ENDED, CloseCall
from revoice.auth import Ticket
from revoice.call_log import CallLog
from revoice.diarize import switch_on
from revoice.jev_profile import Assistant
from revoice.persist import (CallTranscript, MetricsDispatcher, TurnPersister, WriteBuffer, mark_answered,
                             mark_completed)
from revoice.phone_reader import PhoneReader
from revoice.reply_filter import ListingFocusFilter
from revoice.slots import Slot
from revoice.tools import RealEstateTools
from voicebot.call_audio import CallRecorder

log = logging.getLogger(__name__)

BAD_CALL_TEXT = "এই কলটি শুরু করা যায়নি। অনুগ্রহ করে আবার চেষ্টা করুন।"
START_FAILED_TEXT = "একটু সমস্যা হয়েছে, কলটি শুরু করা যায়নি। একটু পরে আবার চেষ্টা করুন।"
BAD_COMMAND_TEXT = "এই কমান্ডটি চেনা যায়নি।"
REPLY_IN_PROGRESS_TEXT = "এজেন্ট এখনও উত্তর দিচ্ছেন, একটু পরে আবার লিখুন।"
# What the browser shows for a session error; the technical text stays in the logs.
ERROR_TEXTS = {
    "llm_error": "উত্তর দিতে একটু সমস্যা হয়েছে। অনুগ্রহ করে আরেকবার বলুন।",
    "stt_error": "আপনার কথা শুনতে একটু সমস্যা হচ্ছে। মাইক বন্ধ করে আবার চালু করুন, অথবা লিখে পাঠান।",
    "tts_error": "কথা শোনাতে একটু সমস্যা হচ্ছে। উত্তরটি স্ক্রিনে দেখুন।",
}
ERROR_TEXT = "একটু সমস্যা হয়েছে। অনুগ্রহ করে আবার চেষ্টা করুন।"
# A caller who says nothing holds a call slot: asked once whether they are there, then the call ends. One who types
# (microphone off) may be reading the listings, so only a long pause ends that call.
NO_ANSWER_ASK_S, NO_ANSWER_END_S, TYPING_IDLE_S = 25.0, 20.0, 300.0
ARE_YOU_THERE_TEXT = "হ্যালো, আমার কথা শুনতে পাচ্ছেন?"
NO_ANSWER_TEXT = "কোনো উত্তর পাচ্ছি না, তাই এখন রাখছি। প্রয়োজনে আবার যোগাযোগ করবেন, ধন্যবাদ।"
CLOSE_NORMAL = 1000
CLOSE_BAD_CALL = 4400
# After the agent's end_call: wait this long for its goodbye's assistant_done before closing the socket.
END_CALL_WAIT_S = 10.0
# People pause between the groups of a phone number: after the agent asked for one, a turn ends after this much silence.
PHONE_SILENCE_S = 1.1
# hang_up and send_text: how long a running reply may take to stop before the line is spoken or the text sent.
TURN_STOP_WAIT_S = 3.0
# end: how long the stopped reply may take to finish before the slot is freed; past it the slot is rebuilt, not reused.
IDLE_WAIT_S = 5.0
# The session events a visitor's browser gets (spec §5); tool calls, metrics and the rest stay on the server.
PUBLIC_EVENTS = frozenset({"config", "status", "user_partial", "user_transcript", "assistant_start", "assistant_delta",
                           "assistant_segment", "assistant_done", "barge_in", "error", "shortlist", "listing_focus",
                           "booking_form", "booking_form_result", "end_call"})
SESSION_COMMANDS = frozenset({"start_listening", "stop_listening", "stop_speaking", "send_text", "playback_started",
                              "playback_cut"})
BOOKING_COMMANDS = frozenset({"booking_form_submit", "booking_form_confirm", "booking_form_edit"})


_ASKS_PHONE = re.compile(r"(?:মোবাইল|ফোন)\s*(?:নম্বর|নাম্বার)[^।]*\?")


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _drop_event(event: dict) -> None:
    """A finished call's tools emit nowhere."""


# How a reference clip that is an opening line starts. Any other clip (a long reference, a sentence from the dataset)
# is not played as the greeting: the rendered template is spoken instead.
GREETING_OPENERS = ("আসসালামু", "আস্সালামু", "সালাম", "হ্যালো", "হেলো", "নমস্কার", "শুভ", "assalamu", "salam", "hello")
_LEADING_MARKS = " \t\r\n\"'“”‘’«»-–—…।.,!?:;()[]"


def _opening(text: str) -> str:
    """The clip text as compared with GREETING_OPENERS: no zero-width (non-)joiners, no leading marks, lower case."""
    return text.replace("\u200c", "").replace("\u200d", "").lstrip(_LEADING_MARKS).lower()


def _clip_greets(session) -> bool:
    """False when the voice's reference clip exists but is not a greeting; True otherwise (no clip: the session speaks
    the text itself)."""
    greeting = getattr(getattr(session, "stream", None), "greeting", None)
    if not callable(greeting):
        return True
    try:
        clip = greeting()
    except Exception:
        log.warning("could not read the voice's greeting clip", exc_info=True)
        return True
    return clip is None or _opening(clip[0]).startswith(GREETING_OPENERS)


def greeting_text(userdata: SessionUserdata, config: ResolvedAgentConfig) -> str:
    """The call's opening line: one of the canned Bangla lines while the greeting template is the default (NULL),
    else the saved template rendered. A lead with a booked viewing gets the follow-up greeting, whatever the call's
    channel."""
    values = {"agent_name": config.assistant_name, "agency_name": config.agency_name}
    if not userdata.channel.is_outbound:
        field, template, kind = "greeting_inbound", config.greeting_inbound, "inbound"
    else:
        values["client_name"] = (userdata.client.full_name if userdata.client is not None else "") or ""
        viewing = userdata.upcoming_viewing
        if viewing is None:
            field, template, kind = "greeting_coldcall", config.greeting_coldcall, "coldcall"
        else:
            field, template, kind = "greeting_followup", config.greeting_followup, "followup"
            values.update(property=viewing.property_title or "প্রপার্টি", viewing_time=spoken_local_bn(viewing.when))
    if template is None:
        return random.choice(SPOKEN_GREETINGS[kind]).format(**values)
    return render_template(field, template, values)


class CallController:
    """call_factory's product for one socket (revoice.app). metrics: the slot's MetricsDispatcher (its
    build_slot metrics_sink); the call's turns reach the transcript through it."""

    def __init__(self, slot: Slot, ticket: Ticket, emit: Callable[[object], None], *,
                 metrics: MetricsDispatcher | None = None, end_call_wait_s: float = END_CALL_WAIT_S,
                 phone_reader: PhoneReader | None = None, call_log: CallLog | None = None,
                 conversations_dir: Path | None = None, save_audio: bool = True,
                 assistant: Assistant | None = None,
                 silence_s: tuple[float, float, float] = (NO_ANSWER_ASK_S, NO_ANSWER_END_S, TYPING_IDLE_S)) -> None:
        self.slot = slot
        self.ticket = ticket
        self._emit = emit
        self._metrics = metrics
        self._end_call_wait_s = end_call_wait_s
        self._phone_reader = phone_reader
        self._assistant = assistant   # gives the call its Jev pipeline while that is switched on
        self._conversations_dir = conversations_dir   # readable copies of the transcripts; None: only the database
        self._save_audio = save_audio and conversations_dir is not None   # the call's sound beside its copy
        self._recorder: CallRecorder | None = None
        self._log = call_log or CallLog(Path("logs"))   # writes nothing until its start()
        self._asked_phone = False                  # the agent's last reply asked for the caller's number
        self._endpoint_s: float | None = None      # the recorder's own turn-end silence, while PHONE_SILENCE_S is set
        # Re-entrant: the session can emit (an error) synchronously from a command run under it.
        self._lock = threading.RLock()
        self._state = "new"          # new -> starting -> live | failed; any -> ended
        self._end_reason = ""
        # The booking form's commands and the booking tools (RealEstateTools) take it: one booking at a time.
        self._booking_lock = threading.Lock()
        self._buffer = WriteBuffer()
        self.userdata: SessionUserdata | None = None
        self._transcript: CallTranscript | None = None
        self._persister: TurnPersister | None = None
        self._previous_tools = None
        self._previous_prompt: str | None = None
        self._previous_filter = None
        self._base_prompt: str | None = None   # the call's prompt without the viewed-listing note
        self._event_lock = threading.Lock()
        self._greeting_pending = False
        self._end_call_seen = False
        self._reply_done = threading.Event()
        self._silence_s = silence_s
        self._mic_on = False
        self._active_at = time.monotonic()   # when the caller last did something, or the agent last finished speaking
        self._asked_there = False            # ARE_YOU_THERE_TEXT was said, and nothing came since
        self._ended = threading.Event()
        self._tools: RealEstateTools | None = None
        self._status: str | None = None   # the session's last status event (thinking, speaking, listening, idle)
        # The text the browser was sent for the running turn (its assistant_segments), for playback_cut: a visitor
        # can only say they heard a prefix of it.
        self._spoken_turn: int | None = None
        self._spoken: list[str] = []

    # ---------- start ----------

    def start(self) -> None:
        with self._lock:
            if self._state != "new":
                return
            self._state = "starting"
        try:
            userdata = resolve_call(self.ticket.channel, self.ticket.visitor_id, self.ticket.call_schedule_id)
        except (ValueError, LookupError) as exc:
            log.warning("bad call ticket (%s): %s", self.ticket.channel, exc)
            self._fail("bad_call", BAD_CALL_TEXT, CLOSE_BAD_CALL)
            return
        except Exception:
            log.exception("could not resolve the call")
            self._fail("start_failed", START_FAILED_TEXT, CLOSE_INTERNAL_ERROR)
            return
        try:
            config = agent_config_service.load()
            specs = tools_for(userdata.channel, config, has_client=userdata.client is not None,
                              has_viewing=userdata.upcoming_viewing is not None)
            prompt = build_system_prompt(userdata, config,
                                         rag_tool_available=any(s.name == "search_knowledge_base" for s in specs))
            greeting = greeting_text(userdata, config)
        except Exception:
            log.exception("could not prepare the call")
            self._fail("start_failed", START_FAILED_TEXT, CLOSE_INTERNAL_ERROR)
            return
        with self._lock:
            if self._state == "ended":
                return   # ended while resolving: nothing was written
            self.userdata = userdata
        transcript = CallTranscript(userdata, self._buffer, self._conversations_dir)
        transcript.open()
        if userdata.call_schedule_id is not None:
            schedule_id = userdata.call_schedule_id
            self._buffer.run("marking the call answered", lambda: mark_answered(schedule_id))
        with self._lock:
            late = self._state == "ended"
            if not late:
                self._install(userdata, transcript, specs, prompt, greeting)
                self._state = "live"
        if not late:
            threading.Thread(target=self._watch_silence, name="silence", daemon=True).start()
        if late:
            log.info("call ended before its start finished; finalizing without the slot")
            self._finalize(userdata, transcript, None, self._end_reason)

    def _install(self, userdata: SessionUserdata, transcript: CallTranscript, specs, prompt: str,
                 greeting: str) -> None:
        """Puts the call on the slot's session (caller holds the lock) and starts the greeting."""
        persister = TurnPersister(transcript)
        self._transcript, self._persister = transcript, persister
        self._log.start(userdata.channel.value, transcript.conversation_id, self._log_settings(specs))
        tools = self._tools = RealEstateTools(userdata, specs, persister, booking_lock=self._booking_lock)
        session = self.slot.session
        self._previous_tools = getattr(session, "shop", None)
        self._previous_prompt = session.conversation.system_prompt
        self._previous_filter = session.reply_filter_factory
        self._base_prompt = prompt
        session.set_system_prompt(prompt)
        session.set_tools(tools)
        switch_on(session)   # a no-op unless an error in an earlier call stopped it
        session.reply_filter_factory = lambda: ListingFocusFilter(userdata, tools)
        session.transcript_hook = self._fix_transcript
        session.turn_assist = (self._assistant.for_call([spec.schema for spec in specs])
                               if self._assistant is not None else None)
        # Re-attached so the controller sees the session's events (assistant_done, the tools' end_call) on their way
        # to the browser; this also binds the tools' emit to the session's.
        session.attach(self._on_event, self._emit)
        if self._metrics is not None:
            self._metrics.set_target(self._on_record)
        with self._event_lock:
            self._greeting_pending = True
        # The browser plays raw PCM: tell it the TTS output format before the greeting's audio (the playground sends
        # the whole config here; only the format is for a visitor's eyes, the config also carries the prompts).
        self._emit({"type": "config", "output_format": getattr(session.audio, "output_format", None)})
        if self._save_audio:
            rate = (getattr(session.audio, "output_format", None) or {}).get("sample_rate", 24000)
            self._recorder = session.audio.recording = CallRecorder(self._conversations_dir, rate)
        # Inbound: the voice's greeting clip, the rendered template if it has none (D7); outbound: the personal line.
        mode = "text" if userdata.channel.is_outbound or not _clip_greets(session) else "clip"
        session.handle({"type": "start_call", "greeting_mode": mode, "greeting_text": greeting})
        session.warm_llm()   # while the greeting plays

    def _log_settings(self, specs) -> dict[str, object]:
        """What this call runs on, for the top of its log."""
        session = self.slot.session
        models = getattr(getattr(session, "models", None), "current", None) or {}
        backend, ref = getattr(session, "backend", None), getattr(getattr(session, "stream", None), "tts_ref", None)
        return {"Speech-to-text": models.get("stt_final"),
                "AI model": getattr(backend, "model_label", None),
                "Reasoning": getattr(backend, "reasoning", None) if getattr(backend, "cloud", False) else None,
                "Text-to-speech": models.get("tts"), "Voice": Path(ref).stem if ref else None,
                "Jev pipeline": (f"on, quick lines by {assist.model}"
                                 if (assist := getattr(session, "turn_assist", None)) is not None else "off"),
                "Quick replies": "on" if getattr(session, "quick_replies", True) else "off",
                "Interruptions": {"onset": "on"}.get(mode := getattr(session, "barge_in_mode", None), mode),
                "Other voices": self._speaker_filter(),
                "Tools": ", ".join(spec.name for spec in specs), "Call slot": self.slot.id}

    def _speaker_filter(self) -> str | None:
        session = self.slot.session
        on = getattr(session, "diarization", None)
        if not on:
            return None if on is None else "answered"
        mode = getattr(getattr(getattr(session, "audio", None), "diarizer", None), "mode", None)
        return "ignored, by speaker isolation" if mode == "isolation" else "ignored, by speaker diarization"

    def _on_record(self, record: dict) -> None:
        """The slot's records during the call: finished turns and the voice pipeline's events."""
        self._log.record(record)
        self._persister(record)

    def _fail(self, code: str, message: str, close_code: int) -> None:
        with self._lock:
            if self._state != "ended":
                self._state = "failed"
        self._emit({"type": "error", "code": code, "message": message})
        self._emit(CloseCall(close_code, code))

    # ---------- what the caller said ----------

    def _fix_transcript(self, text: str, audio) -> str:
        """The session's transcript_hook: a spoken phone number is read again by the models that can."""
        if self._phone_reader is None:
            return text
        return self._phone_reader.fix(text, audio, self._awaiting_phone())

    def _awaiting_phone(self) -> bool:
        pending = self.userdata.pending_booking if self.userdata is not None else None
        return self._asked_phone and (pending is None or not pending.phone)

    def _remember_name(self, text: str | None) -> None:
        """A name the caller gives before any booking is kept for the form."""
        if self.userdata is None or self.userdata.client is not None or getattr(self.userdata, "customer_name", None):
            return
        if name := extract_customer_name(text or ""):
            self.userdata.customer_name = name

    def _set_endpoint(self) -> None:
        """A longer turn-end silence while the caller is expected to say a phone number, the recorder's own otherwise."""
        recorder = getattr(self.slot.session.audio, "recorder", None)
        current = getattr(recorder, "post_speech_silence_duration", None)
        if current is None:
            return
        if self._awaiting_phone():
            if self._endpoint_s is None and current < PHONE_SILENCE_S:
                self._endpoint_s, recorder.post_speech_silence_duration = current, PHONE_SILENCE_S
        elif self._endpoint_s is not None:
            recorder.post_speech_silence_duration, self._endpoint_s = self._endpoint_s, None

    # ---------- session events ----------

    def _on_event(self, event: dict) -> None:
        kind = event.get("type") if isinstance(event, dict) else None
        if kind not in PUBLIC_EVENTS:
            return
        if kind != "assistant_done":
            self._log.event(event)
        if kind == "error" and event.get("code") == "busy":
            # The session's "a reply is already in progress": not the no-free-slot busy the browser ends a call on.
            event = {"type": "error", "code": "reply_in_progress", "message": REPLY_IN_PROGRESS_TEXT}
        elif kind == "error":
            log.warning("session error %s: %s", event.get("code"), event.get("message"))
            event = {**event, "message": ERROR_TEXTS.get(event.get("code"), ERROR_TEXT)}
        self._emit(event)
        if kind == "assistant_start":
            with self._event_lock:
                self._spoken_turn, self._spoken = event.get("turn_id"), []
        elif kind == "assistant_segment":
            with self._event_lock:
                if event.get("turn_id") == self._spoken_turn and isinstance(event.get("text"), str):
                    self._spoken.append(event["text"])
        if kind == "assistant_done":
            with self._event_lock:
                greeting, self._greeting_pending = self._greeting_pending, False
            self._log.event(event, greeting=greeting)
            if greeting and self._persister is not None:
                heard = event.get("heard")
                self._persister.add("assistant", heard if heard is not None else event.get("text"))
            if event.get("text") != ARE_YOU_THERE_TEXT:
                self._asked_phone = bool(_ASKS_PHONE.search(event.get("text") or ""))
                self._set_endpoint()
            # An interrupted reply counts only as far as the browser says it was heard.
            heard = event.get("heard") or "" if event.get("interrupted") else event.get("text")
            booking_consent.note_reply(self.userdata, heard)
            self._active_at = time.monotonic()
            self._reply_done.set()
        elif kind == "user_transcript" and not event.get("ignored"):
            self._caller_active()
            self._remember_name(event.get("text"))
            booking_consent.note_customer(self.userdata, event.get("text") or "")
            if self._tools is not None:
                self._tools.facts.add(event.get("text") or "")
            with self._event_lock:
                self._greeting_pending = False   # a greeting that never finished: replies come from turn records
        elif kind == "user_partial":
            self._caller_active()
        elif kind == "status":
            self._status = event.get("state")
        elif kind == "end_call":
            with self._event_lock:
                if self._end_call_seen:
                    return
                self._end_call_seen = True
            self._reply_done.clear()   # end_call comes mid-reply: wait for that reply's assistant_done
            threading.Thread(target=self._close_after_goodbye, name="end-call", daemon=True).start()

    def _close_after_goodbye(self, code: int = CLOSE_NORMAL, reason: str = "end_call") -> None:
        self._reply_done.wait(self._end_call_wait_s)
        with self._lock:
            if self._state == "ended":
                return
        self._emit(CloseCall(code, reason))

    # ---------- a silent caller ----------

    def _caller_active(self) -> None:
        self._active_at, self._asked_there = time.monotonic(), False

    def _watch_silence(self) -> None:
        """Until the call ends: asks a silent caller once whether they are there, then hangs up."""
        while not self._ended.wait(min(1.0, min(self._silence_s) / 4)):
            try:
                if self._check_silence():
                    return
            except Exception:
                log.exception("the silence check failed")

    def _check_silence(self) -> bool:
        """True once it hung up."""
        session = self.slot.session
        if self._end_call_seen or self._status in ("thinking", "speaking") or getattr(session, "_recording", False):
            self._active_at = time.monotonic()
            return False
        ask_s, end_s, typing_s = self._silence_s
        quiet = time.monotonic() - self._active_at
        if not self._mic_on:
            done = quiet >= typing_s
        elif self._asked_there:
            done = quiet >= end_s
        else:
            done = False
            if quiet >= ask_s:
                with self._lock:
                    if self._state != "live":
                        return True
                    with self._event_lock:
                        self._greeting_pending = True   # the line's assistant_done goes into the transcript
                    said = session.say_line(ARE_YOU_THERE_TEXT)
                if said:
                    self._asked_there, self._active_at = True, time.monotonic()
                else:
                    with self._event_lock:
                        self._greeting_pending = False   # a turn began meanwhile
        if done:
            log.info("call ended: the caller was silent for %.0f s", quiet)
            self.hang_up(NO_ANSWER_TEXT, "no_answer")
        return done

    # ---------- service-side hang-up ----------

    def hang_up(self, text: str, reason: str) -> None:
        """Ends the call from the service's side (revoice.settings_apply, an LLM switch): the running reply stops,
        text is spoken through the TTS (the text greeting path) and kept in the transcript, and once it has played
        (end_call_wait_s at most) the socket closes with CLOSE_SERVICE_ENDED (4000: the browser shows a neutral "call
        ended", not the busy line) and ends the call with reason."""
        with self._lock:
            live = self._state == "live"
            if live:
                for command in ({"type": "stop_listening"}, {"type": "stop_speaking"}):
                    try:
                        self.slot.session.handle(command)
                    except Exception:
                        log.exception("session %s failed", command["type"])
        if not live:
            self._emit(CloseCall(CLOSE_SERVICE_ENDED, reason))
            return
        deadline = time.monotonic() + TURN_STOP_WAIT_S
        while self._status in ("thinking", "speaking") and time.monotonic() < deadline:
            time.sleep(0.05)   # start_call is refused while the stopped reply still holds the session
        with self._event_lock:
            self._end_call_seen = True      # an end_call from the agent no longer starts its own close
            self._greeting_pending = True   # the line's assistant_done goes into the transcript
        self._reply_done.clear()
        with self._lock:
            if self._state != "live":
                return
            self.slot.session.handle({"type": "start_call", "greeting_mode": "text", "greeting_text": text})
        threading.Thread(target=self._close_after_goodbye, args=(CLOSE_SERVICE_ENDED, reason), name="hang-up",
                         daemon=True).start()

    # ---------- commands ----------

    def on_command(self, cmd: dict) -> None:
        kind = cmd.get("type")
        if kind == "ping":
            return
        if kind in ("start_listening", "stop_listening"):
            self._mic_on = kind == "start_listening"
        if kind not in ("playback_started", "playback_cut"):
            self._caller_active()
        if kind == "send_text":
            self._send_text(cmd)
            return
        with self._lock:
            if self._state != "live":
                log.info("command %r ignored: call is %s", kind, self._state)
                return
            if kind in SESSION_COMMANDS:
                if kind == "playback_cut":
                    cmd = {**cmd, "heard": self._heard_prefix(cmd.get("turn_id"), cmd.get("heard"))}
                self.slot.session.handle(cmd)
                return
        if kind in BOOKING_COMMANDS:
            self._log.command(kind)
            self._booking_command(kind, cmd.get("values"))
            return
        if kind == "viewing":
            self._viewing_command(cmd.get("property_id"))
            return
        self._emit({"type": "error", "code": "bad_command", "message": BAD_COMMAND_TEXT})

    def _send_text(self, cmd: dict) -> None:
        """Typed text while the agent is speaking stops that reply first (as the voice's barge-in does), waits for it
        to wind down (TURN_STOP_WAIT_S at most), then goes to the session."""
        with self._lock:
            if self._state != "live":
                log.info("command 'send_text' ignored: call is %s", self._state)
                return
            with self._event_lock:
                self._greeting_pending = False
            replying = self._status in ("thinking", "speaking")
            if replying:
                self.slot.session.handle({"type": "stop_speaking"})
        if replying and not self.slot.session.wait_idle(TURN_STOP_WAIT_S):
            log.info("the stopped reply did not finish within %.1fs; sending the text anyway", TURN_STOP_WAIT_S)
        with self._lock:
            if self._state == "live":
                self.slot.session.handle(cmd)

    def _heard_prefix(self, turn_id, heard) -> str:
        """What a playback_cut may claim was heard: the longest prefix of heard (whitespace normalised) that is also a
        prefix of the text sent for that turn, so a visitor cannot put words in the agent's mouth."""
        if not isinstance(heard, str):
            return heard
        with self._event_lock:
            spoken = " ".join(s.strip() for s in self._spoken) if turn_id == self._spoken_turn else ""
        heard, spoken = _normalise(heard), _normalise(spoken)
        n = 0
        for a, b in zip(heard, spoken):
            if a != b:
                break
            n += 1
        return heard[:n].rstrip()

    def _viewing_command(self, property_id) -> None:
        """The website page the caller has open: its listing id ('' once they leave it). The listing is numbered
        like a search result and a note about it joins the call's prompt (replacing the last note, never stacking)."""
        value = property_id if isinstance(property_id, str) else ""
        userdata = self.userdata
        try:
            note = set_viewing(userdata, value)
        except Exception:
            log.exception("could not apply the viewed listing")
            return
        with self._lock:
            if self._state == "live" and self._base_prompt is not None:
                self.slot.session.set_system_prompt(self._base_prompt + note)

    def _booking_command(self, kind: str, values) -> None:
        values = values if isinstance(values, dict) else {}
        userdata = self.userdata
        with self._booking_lock:
            try:
                if kind == "booking_form_submit":
                    ok, errors = submit_form(userdata, values)
                    outcome = FormOutcome(ok, errors,
                                          say=submitted_instruction(userdata.pending_booking) if ok else None)
                elif kind == "booking_form_confirm":
                    outcome = confirm_form(userdata, values)
                else:
                    outcome = edit_form(userdata, values)
            except Exception:
                log.exception("%s failed", kind)
                outcome = FormOutcome(False, {"form": BOOKING_FAILED})
        if outcome.summary is not None and self._transcript is not None:
            self._transcript.add("tool", outcome.summary, tool_name="book_appointment", tool_args={})
        result = {"type": "booking_form_result", "ok": outcome.ok, "errors": outcome.errors}
        self._log.event(result)
        self._emit(result)
        if outcome.say is not None:
            # The agent speaks about it (as the LiveKit agent's generate_reply did), queued behind a running reply.
            with self._lock:
                if self._state == "live":
                    self.slot.session.inject_instruction(outcome.say)

    # ---------- end ----------

    def end(self, reason: str) -> None:
        with self._lock:
            if self._state == "ended":
                return
            installed = self._state == "live"
            self._state = "ended"
            self._end_reason = reason
            if installed:
                self._uninstall()
        self._ended.set()
        self._reply_done.set()   # an end_call waiter stops waiting
        if installed:
            self._log.end(reason)
            self._finalize(self.userdata, self._transcript, self._persister, reason)

    def _uninstall(self) -> None:
        """Takes the call off the slot's session (caller holds the lock)."""
        session = self.slot.session
        for command in ({"type": "stop_listening"}, {"type": "stop_speaking"}):
            try:
                session.handle(command)
            except Exception:
                log.exception("session %s failed", command["type"])
        if self._recorder is not None:
            session.audio.recording = None   # the slot's next call has its own
            self._recorder.stop()
        # The last turn's record (the caller's goodbye and the reply to it) is written just after the reply ends: let it
        # reach the transcript before the records are cut off.
        try:
            session.wait_idle(TURN_STOP_WAIT_S)
        except Exception:
            log.exception("waiting for the last turn's record failed")
        if self._metrics is not None:
            self._metrics.clear()
        session.set_tools(self._previous_tools)
        session.reply_filter_factory = self._previous_filter
        session.transcript_hook = session.turn_assist = None
        self._asked_phone = False
        self._set_endpoint()   # back to the recorder's own turn-end silence
        session.set_system_prompt(self._previous_prompt)   # an idle slot keeps no caller's prompt
        self.userdata.emit = _drop_event   # a tool still running must not reach the slot's next call
        try:
            session.handle({"type": "clear"})
        except Exception:
            log.exception("clearing the session conversation failed")
        # The stopped reply must finish before the slot takes another call: it would otherwise still hold the session
        # when the next call's greeting starts. A session that does not settle is rebuilt, never reused.
        try:
            idle = session.wait_idle(IDLE_WAIT_S)
        except Exception:
            log.exception("waiting for the session to go idle failed")
            idle = False
        if not idle:
            log.warning("slot %d: the session did not go idle within %.1fs after the call; rebuilding it",
                        self.slot.id, IDLE_WAIT_S)
            self.slot.needs_rebuild = True

    def _finalize(self, userdata: SessionUserdata, transcript: CallTranscript, persister: TurnPersister | None,
                  reason: str) -> None:
        """The call's records: the transcript finished, one retry of every write that failed during the call, a cold
        call's row completed and the last search saved onto the lead (retried once more if they fail). Never
        raises."""
        try:
            if persister is not None:
                persister.flush()
            transcript.finish(self._recorder)
            # Earlier failed writes first: a lost answered_at retried after the row is completed would be refused.
            self._buffer.retry()
            if userdata.call_schedule_id is not None:
                schedule_id = userdata.call_schedule_id
                self._buffer.run("marking the call completed", lambda: mark_completed(schedule_id, reason))
            client_id = userdata.client_id or (userdata.client.id if userdata.client is not None else None)
            if client_id is not None and userdata.last_search:
                criteria = dict(userdata.last_search)
                self._buffer.run("saving the last search",
                                 lambda: client_history.save_last_search(client_id, criteria))
            self._buffer.retry()
        except Exception:
            log.exception("finalizing the call failed")
