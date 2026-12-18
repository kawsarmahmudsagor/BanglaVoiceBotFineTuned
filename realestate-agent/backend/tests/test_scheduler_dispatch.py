import asyncio
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from reapp.config import get_settings
from reapp.db.session import SessionLocal
from reapp.models.call_schedule import CallStatus
from reapp.repositories import call_schedule_repo, client_repo
from reapp.scheduler import jobs

TEST_EMAIL = "pytest.scheduler.dispatch@example.invalid"


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    db = SessionLocal()
    try:
        db.execute(
            text("delete from call_schedule where client_id in (select id from clients where email = :e)"),
            {"e": TEST_EMAIL},
        )
        db.execute(text("delete from clients where email = :e"), {"e": TEST_EMAIL})
        db.commit()
    finally:
        db.close()


def _entry(*, scheduled_ago=timedelta(minutes=1), **fields) -> uuid.UUID:
    db = SessionLocal()
    try:
        client = client_repo.get_or_create_by_email(
            db, full_name="Pytest Dispatch", email=TEST_EMAIL, phone=None
        )
        entry = call_schedule_repo.create(
            db, client_id=client.id, scheduled_at=datetime.now(timezone.utc) - scheduled_ago
        )
        if fields:
            call_schedule_repo.update_fields(db, entry, fields)
        return entry.id
    finally:
        db.close()


def _get(entry_id: uuid.UUID):
    db = SessionLocal()
    try:
        return call_schedule_repo.get(db, entry_id)
    finally:
        db.close()


def test_due_call_marked_dispatched_without_room():
    entry_id = _entry()
    # poll claims at most 5 rows per run; other due rows (seed, other tests) may
    # go first, so poll until this one is claimed.
    for _ in range(50):
        asyncio.run(jobs.poll_due_calls())
        if _get(entry_id).status == CallStatus.dispatched:
            break
    entry = _get(entry_id)
    assert entry.status == CallStatus.dispatched
    assert entry.dispatched_at is not None
    assert entry.livekit_room_name is None


def test_unanswered_dispatched_call_is_marked_missed_after_the_ring_timeout():
    now = datetime.now(timezone.utc)
    ring = timedelta(seconds=get_settings().coldcall_ring_timeout_s)
    stale = _entry(status=CallStatus.dispatched, dispatched_at=now - ring - timedelta(seconds=60))
    fresh = _entry(status=CallStatus.dispatched, dispatched_at=now)
    answered = _entry(
        status=CallStatus.dispatched,
        dispatched_at=now - ring - timedelta(seconds=60),
        answered_at=now - ring,
    )
    asyncio.run(jobs.sweep_unanswered_calls())

    missed = _get(stale)
    assert missed.status == CallStatus.missed
    assert missed.outcome == "not answered"
    assert missed.completed_at is not None
    assert _get(fresh).status == CallStatus.dispatched
    assert _get(answered).status == CallStatus.dispatched
