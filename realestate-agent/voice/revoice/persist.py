"""A call's database writes: the transcript (conversations / conversation_messages) and the call_schedule row.

Writes that fail (the database is down) are kept in a WriteBuffer and retried once when the call ends; a retry that
fails again is logged, never raised. User and assistant turns come from the session's turn records (metrics_sink):
each slot's sink is a MetricsDispatcher whose target the call controller sets to the call's TurnPersister.
"""

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from reapp.agent.transcript import TOOL_OUTPUT_MAX_CHARS, create_conversation
from reapp.agent.userdata import SessionUserdata
from reapp.db.session import SessionLocal
from reapp.models.call_schedule import CallStatus
from reapp.models.conversation import MessageRole
from reapp.repositories import call_schedule_repo, conversation_repo
from voicebot.call_audio import CallRecorder
from voicebot.conversation_files import ConversationFile, tool_line

log = logging.getLogger(__name__)

AUDIO_WAIT_S = 5.0   # the file is written during the call; at its end only the last seconds are left
_LIVE_CALL_STATUSES = {CallStatus.dispatched, CallStatus.in_progress}
_ROLES = {role.value for role in MessageRole}


class MetricsDispatcher:
    """A slot's metrics_sink (build_slot): hands each turn record to the current call's target, or drops it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._target: Callable[[dict], None] | None = None

    def set_target(self, target: Callable[[dict], None]) -> None:
        with self._lock:
            self._target = target

    def clear(self) -> None:
        with self._lock:
            self._target = None

    def __call__(self, record: dict) -> None:
        with self._lock:
            target = self._target
        if target is not None:
            target(record)


class WriteBuffer:
    """Runs database writes; one that raises is logged and kept, and retry() runs the kept ones again in order."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._failed: list[tuple[str, Callable[[], None]]] = []

    def run(self, label: str, write: Callable[[], None]) -> bool:
        try:
            write()
        except Exception as exc:
            log.warning("%s failed (%s); retried when the call ends", label, exc)
            with self._lock:
                self._failed.append((label, write))
            return False
        return True

    def retry(self) -> None:
        with self._lock:
            failed, self._failed = self._failed, []
        for label, write in failed:
            try:
                write()
            except Exception:
                log.exception("%s failed again; dropped", label)


def _db_call(fn: Callable, *args, **kwargs):
    db = SessionLocal()
    try:
        return fn(db, *args, **kwargs)
    finally:
        db.close()


class CallTranscript:
    """The call's conversations row and its messages, written in order (seq) on one writer thread so the voice loop
    never waits for the database. Same add()/finish() as reapp's TranscriptRecorder, with failed writes buffered.
    folder: also keep a readable copy of the conversation there (voicebot.conversation_files), database or not."""

    def __init__(self, userdata: SessionUserdata, buffer: WriteBuffer, folder: Path | None = None) -> None:
        self._userdata = userdata
        self._buffer = buffer
        self._folder = folder
        self._file: ConversationFile | None = None
        self._seq = 0
        self._closed = False
        self._lock = threading.Lock()
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="transcript")
        self.conversation_id: uuid.UUID | None = None

    def _create(self) -> None:
        if self.conversation_id is None:
            self.conversation_id = create_conversation(self._userdata, None)
            self._userdata.conversation_id = self.conversation_id

    def open(self) -> None:
        """Creates the conversations row (status active); on a database error it is created on the next write."""
        self._buffer.run("creating the conversation row", self._create)

    def add(self, role: str, text: str | None, tool_name: str | None = None, tool_args: dict | None = None) -> None:
        """One message: role "user", "assistant" or "tool". Blank user/assistant text is skipped; a tool row keeps a
        gist of its output."""
        if role not in _ROLES:
            raise ValueError(f"unknown transcript role {role!r}")
        if role == MessageRole.tool.value:
            if text is not None and len(text) > TOOL_OUTPUT_MAX_CHARS:
                text = text[: TOOL_OUTPUT_MAX_CHARS - 1] + "…"
        else:
            text = (text or "").strip()
            if not text:
                return
        with self._lock:
            if self._closed:
                log.warning("transcript item after finish dropped (conversation %s)", self.conversation_id)
                return
            self._seq += 1
            row = {"role": role, "text": text, "seq": self._seq, "created_at": datetime.now(timezone.utc)}
            if role == MessageRole.tool.value:
                row.update(tool_name=tool_name, tool_args=tool_args)
            self._writer.submit(self._write, row)

    def _write(self, row: dict) -> None:
        def insert() -> None:
            self._create()   # the row may not exist yet if the database was down at open()
            _db_call(conversation_repo.add_message, self.conversation_id, **row)
        self._buffer.run(f"storing transcript item {row['seq']}", insert)
        if self._folder is not None:
            try:
                self._copy(row)
            except Exception:
                log.exception("saving the conversation's local copy failed")

    def _copy(self, row: dict) -> None:
        if self._file is None:
            # The dashboard finds the copy by the conversation's id; without a database there is none to share.
            self._file = ConversationFile(self._folder, self._userdata.channel.value,
                                          str(self.conversation_id or uuid.uuid4()))
        tool = row["role"] == MessageRole.tool.value
        self._file.add(row["role"], tool_line(row["tool_name"], row["tool_args"]) if tool else row["text"],
                       row["created_at"])

    def finish(self, audio: CallRecorder | None = None) -> None:
        """Waits for the queued messages, saves the call's audio beside the readable copy (first, so the dashboard has it
        once the conversation reads ended), then marks the conversation ended and links the lead found in the call.
        Safe to call twice. A write that fails is left in the buffer for the caller's retry()."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._writer.shutdown(wait=True)
        if audio is not None and not audio.save(lambda: self._file and self._file.path).wait(AUDIO_WAIT_S):
            log.warning("the audio of conversation %s is still being saved", self.conversation_id)

        def end() -> None:
            self._create()
            userdata = self._userdata
            client_id = userdata.client_id or (userdata.client.id if userdata.client is not None else None)
            _db_call(conversation_repo.end, self.conversation_id, client_id=client_id)
        self._buffer.run("ending the conversation", end)


class TurnPersister:
    """Feeds a call's transcript: the session's turn records (user text, then the reply as heard) arrive as a slot's
    metrics_sink target, and the tool rows of a turn, which run before its record arrives, are held so the transcript
    reads user, tools, assistant. Other rows (the greeting) go straight through."""

    def __init__(self, recorder) -> None:
        self._recorder = recorder
        self._lock = threading.Lock()
        self._held: list[tuple] = []

    def add(self, role: str, text: str | None, tool_name: str | None = None, tool_args: dict | None = None) -> None:
        if role == MessageRole.tool.value:
            with self._lock:
                self._held.append((text, tool_name, tool_args))
            return
        self._recorder.add(role, text)

    def __call__(self, record: dict) -> None:
        if "event" in record:   # session event records (conversation_cleared, barge_false_fire, ...)
            return
        heard = record.get("heard")
        self._recorder.add(MessageRole.user.value, record.get("transcript"))
        self.flush()
        self._recorder.add(MessageRole.assistant.value, heard if heard is not None else record.get("reply"))

    def flush(self) -> None:
        with self._lock:
            held, self._held = self._held, []
        for text, tool_name, tool_args in held:
            self._recorder.add(MessageRole.tool.value, text, tool_name=tool_name, tool_args=tool_args)


def mark_answered(call_schedule_id: uuid.UUID) -> bool:
    """A cold call or follow-up was answered: answered_at and status in_progress, unless the row was already declined,
    missed or ended. Returns whether it changed."""
    now = datetime.now(timezone.utc)
    return _db_call(call_schedule_repo.transition, call_schedule_id, from_statuses=_LIVE_CALL_STATUSES,
                    values={"answered_at": now, "status": CallStatus.in_progress})


def mark_completed(call_schedule_id: uuid.UUID, reason: str) -> None:
    """The call ended: a live row becomes completed with completed_at, keeping an outcome a tool recorded (else
    "call ended (<reason>)"); a row a tool already completed gets its completed_at."""
    db = SessionLocal()
    try:
        entry = call_schedule_repo.get(db, call_schedule_id)
        if entry is None:
            return
        now = datetime.now(timezone.utc)
        if entry.status in _LIVE_CALL_STATUSES:
            call_schedule_repo.update_fields(db, entry, {"status": CallStatus.completed, "completed_at": now,
                                                         "outcome": entry.outcome or f"call ended ({reason})"})
        elif entry.status == CallStatus.completed and entry.completed_at is None:
            call_schedule_repo.update_fields(db, entry, {"completed_at": now})
    finally:
        db.close()
