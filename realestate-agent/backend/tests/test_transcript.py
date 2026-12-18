import asyncio
import time
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from reapp.agent import transcript
from reapp.agent.transcript import TOOL_OUTPUT_MAX_CHARS, TranscriptRecorder
from reapp.agent.userdata import Channel, SessionUserdata
from reapp.db.session import SessionLocal
from reapp.models.conversation import Conversation
from reapp.repositories import client_repo, conversation_repo
from reapp.scheduler import jobs

ROOM_PREFIX = "pytest-transcript-"
TEST_EMAIL = "pytest.transcript@example.invalid"


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    db = SessionLocal()
    try:
        db.execute(text("delete from conversations where room_name like :p"), {"p": ROOM_PREFIX + "%"})
        db.execute(text("delete from clients where email = :e"), {"e": TEST_EMAIL})
        db.commit()
    finally:
        db.close()


def _userdata(**kwargs) -> SessionUserdata:
    return SessionUserdata(channel=Channel.inbound_chat, **kwargs)


def _room() -> str:
    return f"{ROOM_PREFIX}{uuid.uuid4().hex[:8]}"


def _rows(conversation_id: uuid.UUID):
    db = SessionLocal()
    try:
        return [
            (m.seq, m.role, m.text, m.tool_name, m.tool_args)
            for m in conversation_repo.list_messages(db, conversation_id)
        ]
    finally:
        db.close()


def _conversation(conversation_id: uuid.UUID) -> Conversation:
    db = SessionLocal()
    try:
        conversation = conversation_repo.get(db, conversation_id)
        db.expunge(conversation)
        return conversation
    finally:
        db.close()


def test_recorder_stores_messages_and_tools_in_order():
    recorder = TranscriptRecorder.start(_userdata(), _room())
    recorder.add("assistant", "Hi, I'm Alexa.")
    recorder.add("user", "Flats in Gulshan?")
    recorder.add("tool", "Found 3 listings", "search_apartments", {"location": "Gulshan"})
    recorder.add("tool", "x" * 2000, "book_appointment", {})
    recorder.add("assistant", "Here are three.")
    recorder.finish()

    rows = _rows(recorder.conversation_id)
    assert [r[0] for r in rows] == [1, 2, 3, 4, 5]
    assert [r[1] for r in rows] == ["assistant", "user", "tool", "tool", "assistant"]
    assert rows[1][2] == "Flats in Gulshan?"
    assert rows[2][3:] == ("search_apartments", {"location": "Gulshan"})
    assert rows[2][2] == "Found 3 listings"
    assert rows[3][4] == {}
    assert len(rows[3][2]) == TOOL_OUTPUT_MAX_CHARS

    conversation = _conversation(recorder.conversation_id)
    assert conversation.status == "ended"
    assert conversation.ended_at is not None
    assert conversation.message_count == 5
    assert conversation.channel == "inbound_chat"


def test_blank_text_is_skipped_and_unknown_roles_are_refused():
    recorder = TranscriptRecorder.start(_userdata(), _room())
    recorder.add("user", "   ")
    recorder.add("assistant", None)
    with pytest.raises(ValueError):
        recorder.add("system", "You are...")
    recorder.add("user", "হ্যালো")
    recorder.finish()
    assert [(r[0], r[1], r[2]) for r in _rows(recorder.conversation_id)] == [(1, "user", "হ্যালো")]


def test_finish_drains_queue_before_ending(monkeypatch):
    real_insert = transcript._insert
    order: list[str] = []

    def _slow_insert(conversation_id, row):
        time.sleep(0.05)
        real_insert(conversation_id, row)
        order.append(f"insert {row['seq']}")

    real_finish = transcript._finish

    def _finish(conversation_id, client_id):
        order.append("finish")
        real_finish(conversation_id, client_id)

    monkeypatch.setattr(transcript, "_insert", _slow_insert)
    monkeypatch.setattr(transcript, "_finish", _finish)

    recorder = TranscriptRecorder.start(_userdata(), _room())
    for index in range(4):
        recorder.add("user", f"message {index}")
    recorder.finish()
    # Late items after finish are dropped, not written after "ended".
    recorder.add("user", "too late")
    recorder.finish()  # idempotent

    assert order == ["insert 1", "insert 2", "insert 3", "insert 4", "finish"]
    assert len(_rows(recorder.conversation_id)) == 4
    assert _conversation(recorder.conversation_id).status == "ended"


def test_finish_links_conversation_to_lead_found_during_session():
    db = SessionLocal()
    try:
        client = client_repo.get_or_create_by_email(
            db, full_name="Pytest Transcript", email=TEST_EMAIL, phone=None
        )
        client_id = client.id
    finally:
        db.close()

    userdata = _userdata()
    recorder = TranscriptRecorder.start(userdata, _room())
    assert _conversation(recorder.conversation_id).client_id is None
    userdata.client_id = client_id  # what book_appointment does
    recorder.finish()

    assert _conversation(recorder.conversation_id).client_id == client_id


def test_start_records_cold_call_metadata():
    userdata = SessionUserdata(channel=Channel.outbound_followup, client=SimpleNamespace(id=None))
    recorder = TranscriptRecorder.start(userdata, _room())
    recorder.finish()

    conversation = _conversation(recorder.conversation_id)
    assert conversation.channel == "outbound_followup"
    assert conversation.is_phone_call is False
    assert userdata.conversation_id == recorder.conversation_id


def test_stale_sweep_ends_only_idle_active_conversations():
    db = SessionLocal()
    try:
        stale = conversation_repo.create(db, channel="inbound_chat", room_name=_room())
        fresh = conversation_repo.create(db, channel="inbound_chat", room_name=_room())
        idle_since = datetime.now(timezone.utc) - jobs.STALE_CONVERSATION_IDLE - timedelta(minutes=5)
        db.execute(
            text("update conversations set updated_at = :t, started_at = :t where id = :id"),
            {"t": idle_since, "id": stale.id},
        )
        db.commit()
        stale_id, fresh_id = stale.id, fresh.id
    finally:
        db.close()

    asyncio.run(jobs.sweep_stale_conversations())

    swept = _conversation(stale_id)
    assert swept.status == "ended"
    assert abs((swept.ended_at - idle_since).total_seconds()) < 1
    assert _conversation(fresh_id).status == "active"
