import logging
from datetime import datetime, timezone
from uuid import UUID

from reapp.agent import client_history
from reapp.agent.userdata import Channel, SessionUserdata, UpcomingViewing
from reapp.db.session import SessionLocal
from reapp.repositories import booking_repo, call_schedule_repo, client_repo

logger = logging.getLogger("agent.session_context")

# The ticket's channel names (what the browser asks for) -> the agent's Channel.
_TICKET_CHANNELS = {
    "inbound": Channel.inbound_chat,
    "coldcall": Channel.outbound_coldcall,
    "followup": Channel.outbound_followup,
}


def resolve_call(
    ticket_channel: str | None,
    visitor_id: str | UUID | None = None,
    call_schedule_id: str | UUID | None = None,
) -> SessionUserdata:
    """Builds the SessionUserdata of a call from its ticket. A cold call or
    follow-up names a call_schedule row, which names the lead. No channel is an
    anonymous inbound chat. Raises ValueError for an unknown channel or an
    outbound call without a valid call_schedule_id, and LookupError when that
    row doesn't exist."""
    if ticket_channel is None:
        channel = Channel.inbound_chat
    elif ticket_channel in _TICKET_CHANNELS:
        channel = _TICKET_CHANNELS[ticket_channel]
    else:
        raise ValueError(f"unknown ticket channel {ticket_channel!r}")
    schedule_id = parse_uuid(call_schedule_id) if channel.is_outbound else None
    if channel.is_outbound and schedule_id is None:
        raise ValueError(f"a {ticket_channel} call needs a valid call_schedule_id")

    client = None
    history: client_history.ClientHistory | None = None
    upcoming: UpcomingViewing | None = None
    if schedule_id is not None:
        db = SessionLocal()
        try:
            entry = call_schedule_repo.get(db, schedule_id)
            if entry is None:
                raise LookupError(f"no call_schedule row {schedule_id}")
            client = client_repo.get(db, entry.client_id)
            if client is not None:
                db.expunge(client)  # detach so it's usable after the session closes
                try:
                    history = client_history.load(db, client.id)
                except Exception:
                    # The call goes ahead without memory rather than not at all.
                    logger.exception("could not load conversation history of client %s", client.id)
                # A lead with a booked viewing gets the follow-up opening and can
                # move it, whichever outbound channel the call was scheduled as.
                upcoming = _upcoming_viewing(db, client.id)
        finally:
            db.close()

    return SessionUserdata(
        channel=channel,
        client=client,
        client_id=client.id if client is not None else None,
        call_schedule_id=schedule_id,
        history=history,
        visitor_id=parse_uuid(visitor_id) if channel == Channel.inbound_chat else None,
        upcoming_viewing=upcoming,
    )


def _upcoming_viewing(db, client_id: UUID) -> UpcomingViewing | None:
    """The viewing a cold call follows up; None if there is none or it can't
    be read (the call then runs as a plain cold call)."""
    try:
        row = booking_repo.next_upcoming_for_client(db, client_id, datetime.now(timezone.utc))
    except Exception:
        logger.exception("could not load the upcoming viewing of client %s", client_id)
        return None
    if row is None:
        return None
    booking, prop = row
    return UpcomingViewing(
        booking_id=booking.id,
        when=booking.proposed_datetime,
        property_title=prop.title if prop is not None else None,
    )


def parse_uuid(raw: object) -> UUID | None:
    """A UUID from a UUID or a well-formed UUID string, else None (a bad
    visitor id just means the conversation isn't listed in the browser's history)."""
    if isinstance(raw, UUID):
        return raw
    if not isinstance(raw, str) or len(raw) > 64:
        return None
    try:
        return UUID(raw)
    except ValueError:
        return None
