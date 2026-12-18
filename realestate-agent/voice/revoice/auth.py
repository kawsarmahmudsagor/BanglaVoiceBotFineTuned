"""Verifies the short-lived ticket the browser presents to /ws (issued by the backend, HS256, audience "voice").
Each ticket opens one call: its jti is remembered until it expires (UsedTickets)."""

import threading
import time
import uuid
from dataclasses import dataclass, field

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
    # Single use (UsedTickets); not part of what the call is about, so not compared.
    jti: str = field(default="", compare=False)
    expires_at: float = field(default=0.0, compare=False)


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
    jti = claims.get("jti")
    if not isinstance(jti, str) or not jti:
        raise TicketError("missing jti claim")
    return Ticket(
        channel=channel,
        visitor_id=_optional_uuid(claims, "visitor_id"),
        call_schedule_id=_optional_uuid(claims, "call_schedule_id"),
        jti=jti,
        expires_at=float(claims["exp"]),
    )


class UsedTickets:
    """The jti of every ticket that opened a call, kept until the ticket expires (in memory: a restart forgets them,
    and tickets live a minute). Thread-safe."""

    def __init__(self, clock=time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._used: dict[str, float] = {}

    def claim(self, jti: str, expires_at: float) -> bool:
        """True the first time a jti is presented; False for a reuse."""
        now = self._clock()
        with self._lock:
            for old in [j for j, exp in self._used.items() if exp < now]:
                del self._used[old]
            if jti in self._used:
                return False
            self._used[jti] = expires_at
            return True
