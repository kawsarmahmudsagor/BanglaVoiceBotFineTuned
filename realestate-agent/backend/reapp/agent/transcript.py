"""Stores each session's transcript in `conversations` / `conversation_messages`.

`add` numbers each message and hands it to a single writer thread, which keeps
rows in the order they arrived (`seq`) without making the voice loop wait for
the database. `finish` waits for the writer, then marks the conversation ended.
"""

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from reapp.agent.userdata import SessionUserdata
from reapp.db.session import SessionLocal
from reapp.models.conversation import MessageRole
from reapp.repositories import conversation_repo

logger = logging.getLogger("agent.transcript")

# Tool outputs can be long (a whole search result); the transcript keeps a gist.
TOOL_OUTPUT_MAX_CHARS = 500
_ROLES = {role.value for role in MessageRole}


def _short(text: str | None) -> str | None:
    if text is None:
        return None
    if len(text) <= TOOL_OUTPUT_MAX_CHARS:
        return text
    return text[: TOOL_OUTPUT_MAX_CHARS - 1] + "…"


def _insert(conversation_id: uuid.UUID, row: dict[str, Any]) -> None:
    db = SessionLocal()
    try:
        conversation_repo.add_message(db, conversation_id, **row)
    except Exception:
        logger.exception(
            "could not store transcript item %s of conversation %s", row.get("seq"), conversation_id
        )
    finally:
        db.close()


def _finish(conversation_id: uuid.UUID, client_id: uuid.UUID | None) -> None:
    db = SessionLocal()
    try:
        conversation_repo.end(db, conversation_id, client_id=client_id)
    finally:
        db.close()


def create_conversation(userdata: SessionUserdata, room_name: str | None) -> uuid.UUID:
    db = SessionLocal()
    try:
        client_id = userdata.client_id or (userdata.client.id if userdata.client else None)
        conversation = conversation_repo.create(
            db,
            channel=userdata.channel.value,
            room_name=room_name,
            client_id=client_id,
            call_schedule_id=userdata.call_schedule_id,
            visitor_id=getattr(userdata, "visitor_id", None),
        )
        return conversation.id
    finally:
        db.close()


class TranscriptRecorder:
    def __init__(self, conversation_id: uuid.UUID, userdata: SessionUserdata) -> None:
        self.conversation_id = conversation_id
        self._userdata = userdata
        self._seq = 0
        self._closed = False
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="transcript")

    @classmethod
    def start(cls, userdata: SessionUserdata, room_name: str | None = None) -> "TranscriptRecorder | None":
        """Creates the conversation row. Returns None (and logs) if it can't be
        created -- a transcript problem must never take the call down with it."""
        try:
            conversation_id = create_conversation(userdata, room_name)
        except Exception:
            logger.exception("could not create the conversation row; transcript disabled")
            return None
        userdata.conversation_id = conversation_id
        return cls(conversation_id, userdata)

    def add(
        self,
        role: str,
        text: str | None,
        tool_name: str | None = None,
        tool_args: dict | None = None,
    ) -> None:
        """Stores one message: role is "user", "assistant" or "tool". Blank
        user/assistant text is skipped; a tool row keeps a gist of its output."""
        if role not in _ROLES:
            raise ValueError(f"unknown transcript role {role!r}")
        if self._closed:
            logger.warning("transcript item after finish dropped (conversation %s)", self.conversation_id)
            return
        if role == MessageRole.tool.value:
            text = _short(text)
        else:
            text = (text or "").strip()
            if not text:
                return
        self._seq += 1
        row = {
            "role": role,
            "text": text,
            "seq": self._seq,
            "created_at": datetime.now(timezone.utc),
        }
        if role == MessageRole.tool.value:
            row["tool_name"] = tool_name
            row["tool_args"] = tool_args
        self._writer.submit(_insert, self.conversation_id, row)

    def finish(self) -> None:
        """Waits for every queued message, then marks the conversation ended and
        links it to the lead found during the session. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        self._writer.shutdown(wait=True)
        userdata = self._userdata
        client_id = userdata.client_id or (
            userdata.client.id if getattr(userdata, "client", None) is not None else None
        )
        try:
            _finish(self.conversation_id, client_id)
        except Exception:
            logger.exception("could not mark conversation %s ended", self.conversation_id)
