import uuid
from datetime import datetime, timezone

import pytest
from jose import jwt
from sqlalchemy import text

from reapp.config import get_settings
from reapp.db.session import SessionLocal
from reapp.models.call_schedule import CallStatus
from reapp.repositories import call_schedule_repo, client_repo
from reapp.services.voice_ticket import issue_ticket

TEST_EMAIL = "pytest.voice.ticket@example.invalid"


def _decode(ticket: str) -> dict:
    return jwt.decode(ticket, get_settings().jwt_secret, algorithms=["HS256"], audience="voice")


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


def _entry(status: CallStatus) -> uuid.UUID:
    db = SessionLocal()
    try:
        client = client_repo.get_or_create_by_email(
            db, full_name="Pytest Ticket", email=TEST_EMAIL, phone=None
        )
        entry = call_schedule_repo.create(
            db, client_id=client.id, scheduled_at=datetime.now(timezone.utc)
        )
        return call_schedule_repo.update_fields(db, entry, {"status": status}).id
    finally:
        db.close()


def test_ticket_roundtrip():
    visitor, call = uuid.uuid4(), uuid.uuid4()
    claims = _decode(issue_ticket("followup", visitor_id=visitor, call_schedule_id=call))
    assert claims["aud"] == "voice"
    assert claims["exp"] - claims["iat"] == 60
    assert claims["channel"] == "followup"
    assert claims["visitor_id"] == str(visitor)
    assert claims["call_schedule_id"] == str(call)


def test_each_ticket_has_its_own_jti():
    # The voice service accepts a ticket once: it remembers the jti until the ticket expires.
    first, second = _decode(issue_ticket("inbound")), _decode(issue_ticket("inbound"))
    assert first["jti"] and second["jti"] and first["jti"] != second["jti"]


def test_ticket_leaves_out_ids_not_given_and_takes_a_ttl():
    claims = _decode(issue_ticket("inbound", ttl_s=5))
    assert claims["exp"] - claims["iat"] == 5
    assert "visitor_id" not in claims
    assert "call_schedule_id" not in claims


def test_ticket_is_rejected_for_another_audience():
    from jose import JWTError

    ticket = issue_ticket("inbound")
    with pytest.raises(JWTError):
        jwt.decode(ticket, get_settings().jwt_secret, algorithms=["HS256"], audience="other")


def test_inbound_ticket_is_public_and_needs_a_visitor(anon_api):
    visitor = uuid.uuid4()
    response = anon_api.post("/api/voice/ticket", json={"channel": "inbound", "visitor_id": str(visitor)})
    assert response.status_code == 200, response.text
    claims = _decode(response.json()["ticket"])
    assert claims["channel"] == "inbound"
    assert claims["visitor_id"] == str(visitor)


def test_the_mic_keeps_its_levels_for_speaker_isolation(api):
    body = {"channel": "inbound", "visitor_id": str(uuid.uuid4())}
    before = api.get("/api/agent-config").json()["speaker_filter"]
    try:
        for choice, auto_gain in (("isolation", False), ("diarization", True), ("off", True)):
            api.patch("/api/agent-config", json={"speaker_filter": choice})
            assert api.post("/api/voice/ticket", json=body).json()["auto_gain"] is auto_gain
    finally:
        api.patch("/api/agent-config", json={"speaker_filter": before})


def test_inbound_ticket_public_requires_visitor(anon_api):
    assert anon_api.post("/api/voice/ticket", json={"channel": "inbound"}).status_code == 422


def test_coldcall_ticket_needs_admin_and_live_row(api):
    live = _entry(CallStatus.dispatched)
    body = {"channel": "coldcall", "call_schedule_id": str(live)}

    response = api.post("/api/voice/ticket", json=body)
    assert response.status_code == 200, response.text
    claims = _decode(response.json()["ticket"])
    assert claims["channel"] == "coldcall"
    assert claims["call_schedule_id"] == str(live)

    in_progress = _entry(CallStatus.in_progress)
    assert (
        api.post(
            "/api/voice/ticket", json={"channel": "followup", "call_schedule_id": str(in_progress)}
        ).status_code
        == 200
    )

    scheduled = _entry(CallStatus.pending)
    response = api.post(
        "/api/voice/ticket", json={"channel": "coldcall", "call_schedule_id": str(scheduled)}
    )
    assert response.status_code == 409


def test_outbound_ticket_needs_a_known_schedule_row(api):
    assert api.post("/api/voice/ticket", json={"channel": "coldcall"}).status_code == 422
    missing = {"channel": "coldcall", "call_schedule_id": str(uuid.uuid4())}
    assert api.post("/api/voice/ticket", json=missing).status_code == 404


def test_outbound_ticket_without_a_session_is_401(anon_api):
    live = _entry(CallStatus.dispatched)
    for channel in ("coldcall", "followup"):
        body = {"channel": channel, "call_schedule_id": str(live)}
        assert anon_api.post("/api/voice/ticket", json=body).status_code == 401


def test_followup_ticket_rejected_for_a_non_live_row(api):
    for status in (CallStatus.pending, CallStatus.completed, CallStatus.missed):
        entry = _entry(status)
        response = api.post(
            "/api/voice/ticket", json={"channel": "followup", "call_schedule_id": str(entry)}
        )
        assert response.status_code == 409, status
