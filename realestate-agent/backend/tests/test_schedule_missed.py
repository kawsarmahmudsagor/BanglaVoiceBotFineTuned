import uuid
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from reapp.api.deps import get_current_admin
from reapp.db.session import SessionLocal
from reapp.main import app
from reapp.models.call_schedule import CallStatus
from reapp.repositories import call_schedule_repo, client_repo

TEST_EMAIL = "pytest.missed@example.invalid"


@pytest.fixture
def api():
    app.dependency_overrides[get_current_admin] = lambda: "pytest"
    yield TestClient(app)
    app.dependency_overrides.pop(get_current_admin, None)


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    db = SessionLocal()
    try:
        ids = "(select id from clients where email = :e)"
        p = {"e": TEST_EMAIL}
        db.execute(text(f"delete from call_schedule where client_id in {ids}"), p)
        db.execute(text("delete from clients where email = :e"), p)
        db.commit()
    finally:
        db.close()


def _entry(status: CallStatus, *, answered: bool = False) -> uuid.UUID:
    db = SessionLocal()
    try:
        client = client_repo.get_or_create_by_email(
            db, full_name="Pytest Missed", email=TEST_EMAIL, phone=None
        )
        entry = call_schedule_repo.create(
            db, client_id=client.id, scheduled_at=datetime.now(timezone.utc)
        )
        call_schedule_repo.update_fields(
            db,
            entry,
            {
                "status": status,
                "answered_at": datetime.now(timezone.utc) if answered else None,
            },
        )
        return entry.id
    finally:
        db.close()


def _status(entry_id: uuid.UUID) -> CallStatus:
    db = SessionLocal()
    try:
        return call_schedule_repo.get(db, entry_id).status
    finally:
        db.close()


def test_missed_from_dispatched(api):
    entry_id = _entry(CallStatus.dispatched)
    res = api.post(f"/api/schedule/{entry_id}/missed", json={"reason": "no free voice slot"})
    assert res.status_code == 200
    assert res.json()["status"] == "missed"
    assert res.json()["outcome"] == "no free voice slot"
    assert _status(entry_id) == CallStatus.missed


def test_missed_from_in_progress_409(api):
    entry_id = _entry(CallStatus.in_progress)
    res = api.post(f"/api/schedule/{entry_id}/missed", json={"reason": "no free voice slot"})
    assert res.status_code == 409
    assert _status(entry_id) == CallStatus.in_progress


def test_missed_unknown_call_404(api):
    res = api.post(f"/api/schedule/{uuid.uuid4()}/missed", json={"reason": "x"})
    assert res.status_code == 404
