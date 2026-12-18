import time
import uuid

import pytest
from jose import jwt

from revoice.auth import Ticket, TicketError, UsedTickets, verify_ticket


def _token(secret, *, aud="voice", exp_in=60, **claims):
    now = int(time.time())
    body = {"aud": aud, "iat": now, "exp": now + exp_in, "channel": "inbound", "jti": uuid.uuid4().hex, **claims}
    return jwt.encode(body, secret, algorithm="HS256")


def test_verify_valid(secret):
    visitor, schedule = uuid.uuid4(), uuid.uuid4()
    token = _token(secret, channel="coldcall", visitor_id=str(visitor), call_schedule_id=str(schedule))
    assert verify_ticket(token, secret) == Ticket("coldcall", visitor, schedule)


def test_verify_without_ids(secret):
    assert verify_ticket(_token(secret), secret) == Ticket("inbound", None, None)


def test_verify_expired(secret):
    with pytest.raises(TicketError):
        verify_ticket(_token(secret, exp_in=-10), secret)


def test_verify_wrong_aud(secret):
    with pytest.raises(TicketError):
        verify_ticket(_token(secret, aud="other"), secret)


def test_verify_bad_signature(secret):
    with pytest.raises(TicketError):
        verify_ticket(_token("another-secret"), secret)


def test_verify_garbage(secret):
    with pytest.raises(TicketError):
        verify_ticket("not-a-jwt", secret)


def test_verify_bad_channel(secret):
    with pytest.raises(TicketError):
        verify_ticket(_token(secret, channel="sms"), secret)


def test_verify_bad_uuid(secret):
    with pytest.raises(TicketError):
        verify_ticket(_token(secret, visitor_id="nope"), secret)


def test_verify_needs_a_jti(secret):
    with pytest.raises(TicketError):
        verify_ticket(_token(secret, jti=None), secret)
    ticket = verify_ticket(_token(secret, jti="abc", exp_in=30), secret)
    assert ticket.jti == "abc" and ticket.expires_at > time.time()


def test_used_tickets_accept_a_jti_once_until_it_expires():
    now = [1000.0]
    used = UsedTickets(clock=lambda: now[0])
    assert used.claim("a", 1060.0) is True
    assert used.claim("a", 1060.0) is False
    assert used.claim("b", 1060.0) is True
    now[0] = 1061.0   # expired: forgotten (an expired ticket fails verify_ticket anyway)
    assert used.claim("a", 1120.0) is True


def test_backend_ticket_roundtrip():
    from reapp.config import get_settings
    from reapp.services.voice_ticket import issue_ticket

    visitor = uuid.uuid4()
    token = issue_ticket("inbound", visitor_id=visitor)
    ticket = verify_ticket(token, get_settings().jwt_secret)
    assert ticket == Ticket("inbound", visitor, None) and ticket.jti
    assert verify_ticket(issue_ticket("inbound", visitor_id=visitor), get_settings().jwt_secret).jti != ticket.jti
