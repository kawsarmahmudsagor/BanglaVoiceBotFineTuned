"""Verifies the short-lived ticket the browser presents to /ws (issued by the backend, HS256, audience "voice")."""

import uuid
from dataclasses import dataclass

from jose import JWTError, jwt

TICKET_AUDIENCE = "voice"
TICKET_ALGORITHM = "HS256"
CHANNELS = frozenset({"inbound", "coldcall", "followup"})


class TicketError(Exception):
    """The ticket is missing, expired, forged or malformed."""


@dataclass(frozen=True)
class Ticket:
    channel: str
    visitor_id: uuid.UUID | None
    call_schedule_id: uuid.UUID | None


def _optional_uuid(claims: dict, key: str) -> uuid.UUID | None:
    value = claims.get(key)
    if value is None:
        return None
    try:
        return uuid.UUID(str(value))
    except ValueError as exc:
        raise TicketError(f"bad {key} claim") from exc


def verify_ticket(token: str, secret: str) -> Ticket:
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=[TICKET_ALGORITHM],
            audience=TICKET_AUDIENCE,
            options={"require_exp": True, "require_aud": True},
        )
    except JWTError as exc:
        raise TicketError(str(exc)) from exc
    channel = claims.get("channel")
    if channel not in CHANNELS:
        raise TicketError("bad channel claim")
    return Ticket(
        channel=channel,
        visitor_id=_optional_uuid(claims, "visitor_id"),
        call_schedule_id=_optional_uuid(claims, "call_schedule_id"),
    )
