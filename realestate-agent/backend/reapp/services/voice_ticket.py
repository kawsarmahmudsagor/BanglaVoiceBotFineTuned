"""Short-lived tickets the browser presents to the voice service's /ws.

The voice service verifies them with the same JWT_SECRET (HS256, audience "voice") and accepts each one once:
it remembers the jti until the ticket expires."""

import time
import uuid
from typing import Literal

from jose import jwt

from reapp.config import get_settings

TICKET_AUDIENCE = "voice"
TICKET_ALGORITHM = "HS256"
TICKET_TTL_S = 60

Channel = Literal["inbound", "coldcall", "followup"]


def issue_ticket(
    channel: Channel,
    *,
    visitor_id: uuid.UUID | None = None,
    call_schedule_id: uuid.UUID | None = None,
    ttl_s: int = TICKET_TTL_S,
) -> str:
    issued_at = int(time.time())
    claims: dict = {
        "aud": TICKET_AUDIENCE,
        "channel": channel,
        "iat": issued_at,
        "exp": issued_at + ttl_s,
        "jti": uuid.uuid4().hex,
    }
    if visitor_id is not None:
        claims["visitor_id"] = str(visitor_id)
    if call_schedule_id is not None:
        claims["call_schedule_id"] = str(call_schedule_id)
    return jwt.encode(claims, get_settings().jwt_secret, algorithm=TICKET_ALGORITHM)
