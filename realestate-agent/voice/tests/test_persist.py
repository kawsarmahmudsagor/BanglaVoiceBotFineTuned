import uuid

import pytest
from sqlalchemy.exc import OperationalError

from reapp.agent.userdata import Channel, SessionUserdata
from reapp.db.session import SessionLocal
from reapp.models.call_schedule import CallStatus
from reapp.repositories import call_schedule_repo, conversation_repo

from dbdata import conversation_row, delete_rows, make_lead, message_rows, schedule_row
from revoice.persist import (CallTranscript, MetricsDispatcher, TurnPersister, WriteBuffer, mark_answered,
                             mark_completed)

_conversations: list = []
_clients: list = []


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    delete_rows(_conversations, _clients)
    _conversations.clear()
    _clients.clear()


def db_down(*_args, **_kwargs):
    raise OperationalError("insert", {}, Exception("database is down"))


class Recorder:
    def __init__(self) -> None:
        self.rows: list[tuple] = []

    def add(self, role, text, tool_name=None, tool_args=None) -> None:
        self.rows.append((role, text, tool_name))


def turn(transcript="হ্যালো", reply="জি বলুন", heard=None) -> dict:
    return {"turn_id": 1, "source": "voice", "transcript": transcript, "reply": reply, "heard": heard}


def test_dispatcher_forwards_to_its_current_target():
    dispatcher, got = MetricsDispatcher(), []
    dispatcher({"turn_id": 0})          # no target: dropped
    dispatcher.set_target(got.append)
    dispatcher({"turn_id": 1})
    dispatcher.clear()
    dispatcher({"turn_id": 2})
    assert got == [{"turn_id": 1}]


def test_turn_persister_writes_user_then_tools_then_reply():
    recorder = Recorder()
    persister = TurnPersister(recorder)
    persister.add("assistant", "আসসালামু আলাইকুম")          # not a tool row: written now
    persister.add("tool", "found", tool_name="search_apartments")
    assert recorder.rows == [("assistant", "আসসালামু আলাইকুম", None)]
    persister(turn("মিরপুরে ফ্ল্যাট", "দুটো পেয়েছি।"))
    assert recorder.rows[1:] == [("user", "মিরপুরে ফ্ল্যাট", None), ("tool", "found", "search_apartments"),
                                 ("assistant", "দুটো পেয়েছি।", None)]


def test_turn_persister_keeps_what_was_heard_and_skips_event_records():
    recorder = Recorder()
    persister = TurnPersister(recorder)
    persister({"event": "conversation_cleared"})
    persister(turn("হ্যালো", "জি বলুন, কী ধরনের ফ্ল্যাট?", heard="জি বলুন,"))
    assert recorder.rows == [("user", "হ্যালো", None), ("assistant", "জি বলুন,", None)]


def test_turn_persister_flush_writes_held_tool_rows():
    recorder = Recorder()
    persister = TurnPersister(recorder)
    persister.add("tool", "Recorded.", tool_name="confirm_interest")
    persister.flush()
    assert recorder.rows == [("tool", "Recorded.", "confirm_interest")]


def test_write_buffer_retries_failed_writes_in_order():
    buffer, done, failing = WriteBuffer(), [], [True]

    def flaky():
        if failing[0]:
            raise OperationalError("x", {}, Exception("down"))
        done.append("a")
    assert not buffer.run("a", flaky)
    assert buffer.run("b", lambda: done.append("b"))
    failing[0] = False
    buffer.retry()
    assert done == ["b", "a"]
    buffer.retry()   # nothing left
    assert done == ["b", "a"]


def test_write_buffer_failed_retry_is_logged_not_raised(caplog):
    buffer = WriteBuffer()
    buffer.run("still down", db_down)
    buffer.retry()
    assert any("still down" in r.getMessage() for r in caplog.records)


def test_call_transcript_writes_rows_and_finishes_once():
    userdata = SessionUserdata(channel=Channel.inbound_chat, visitor_id=uuid.uuid4())
    transcript = CallTranscript(userdata, WriteBuffer())
    transcript.open()
    _conversations.append(transcript.conversation_id)
    assert userdata.conversation_id == transcript.conversation_id
    transcript.add("assistant", "আসসালামু আলাইকুম")
    transcript.add("user", "  ")                        # blank: skipped
    transcript.add("tool", "x" * 900, tool_name="search_apartments", tool_args={"location": "Mirpur"})
    transcript.finish()
    first = conversation_row(transcript.conversation_id)
    transcript.finish()
    again = conversation_row(transcript.conversation_id)
    rows = message_rows(transcript.conversation_id)
    assert [r[:2] for r in rows] == [(1, "assistant"), (2, "tool")]
    assert len(rows[1][2]) == 500
    assert first.status == "ended" and first.ended_at is not None and first.message_count == 2
    assert (again.ended_at, again.message_count) == (first.ended_at, first.message_count)


def test_transcript_keeps_a_readable_copy_even_when_the_db_is_down(tmp_path, monkeypatch):
    transcript = CallTranscript(SessionUserdata(channel=Channel.inbound_chat), WriteBuffer(), tmp_path)
    transcript.open()
    _conversations.append(transcript.conversation_id)
    transcript.add("assistant", "আসসালামু আলাইকুম")
    transcript.add("user", "গুলশানে ফ্ল্যাট আছে?")
    transcript.add("tool", "5 found", tool_name="search_apartments", tool_args={"location": "Gulshan"})
    monkeypatch.setattr(conversation_repo, "add_message", db_down)
    transcript.add("assistant", "জি, পাঁচটি আছে।")
    transcript.finish()
    (path,) = tmp_path.iterdir()
    assert path.name.startswith("inbound_chat_") and path.name.endswith(f"_{transcript.conversation_id}.txt")
    said = [x.split("] ", 1)[1] for x in path.read_text(encoding="utf-8").splitlines() if x.startswith("[")]
    assert said == ["Agent: আসসালামু আলাইকুম", "Customer: গুলশানে ফ্ল্যাট আছে?",
                    '  (tool) search_apartments {"location": "Gulshan"}', "Agent: জি, পাঁচটি আছে।"]


def test_db_down_buffers_and_retries(monkeypatch):
    real, calls = conversation_repo.add_message, []

    def first_insert_fails(*args, **kwargs):
        calls.append(kwargs["seq"])
        if len(calls) == 1:
            db_down()
        return real(*args, **kwargs)
    monkeypatch.setattr(conversation_repo, "add_message", first_insert_fails)
    buffer = WriteBuffer()
    transcript = CallTranscript(SessionUserdata(channel=Channel.inbound_chat), buffer)
    transcript.open()
    _conversations.append(transcript.conversation_id)
    transcript.add("assistant", "আসসালামু আলাইকুম")
    transcript.add("user", "হ্যালো")
    transcript.finish()
    buffer.retry()
    assert calls == [1, 2, 1]
    assert [r[:3] for r in message_rows(transcript.conversation_id)] == [
        (1, "assistant", "আসসালামু আলাইকুম"), (2, "user", "হ্যালো")]
    assert conversation_row(transcript.conversation_id).message_count == 2


def test_conversation_row_created_on_retry_when_db_was_down(monkeypatch):
    monkeypatch.setattr(conversation_repo, "create", db_down)
    buffer = WriteBuffer()
    userdata = SessionUserdata(channel=Channel.inbound_chat)
    transcript = CallTranscript(userdata, buffer)
    transcript.open()
    transcript.add("assistant", "আসসালামু আলাইকুম")
    transcript.finish()
    assert transcript.conversation_id is None
    monkeypatch.undo()
    buffer.retry()
    _conversations.append(transcript.conversation_id)
    assert transcript.conversation_id is not None
    assert [r[1] for r in message_rows(transcript.conversation_id)] == ["assistant"]
    assert conversation_row(transcript.conversation_id).status == "ended"


def test_mark_answered_then_completed():
    client_id, entry_id = make_lead()
    _clients.append(client_id)
    assert mark_answered(entry_id)
    entry = schedule_row(entry_id)
    assert entry.answered_at is not None and entry.status == "in_progress"
    mark_completed(entry_id, "disconnect")
    entry = schedule_row(entry_id)
    assert entry.status == "completed" and entry.completed_at is not None
    assert entry.outcome == "call ended (disconnect)"


def test_mark_completed_keeps_a_tool_outcome():
    client_id, entry_id = make_lead()
    _clients.append(client_id)
    mark_answered(entry_id)
    db = SessionLocal()
    try:
        call_schedule_repo.update_fields(db, call_schedule_repo.get(db, entry_id),
                                         {"outcome": "not interested: busy", "status": CallStatus.completed})
    finally:
        db.close()
    mark_completed(entry_id, "end_call")
    entry = schedule_row(entry_id)
    assert entry.outcome == "not interested: busy" and entry.completed_at is not None
