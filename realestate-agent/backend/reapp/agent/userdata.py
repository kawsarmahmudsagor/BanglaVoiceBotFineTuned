from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING
from uuid import UUID

from reapp.models.client import Client

if TYPE_CHECKING:
    from reapp.agent.client_history import ClientHistory


class Channel(str, Enum):
    inbound_chat = "inbound_chat"
    outbound_coldcall = "outbound_coldcall"
    # A call to a lead who already has a booked viewing: confirms or moves it.
    outbound_followup = "outbound_followup"

    @property
    def is_outbound(self) -> bool:
        return self is not Channel.inbound_chat


class BookingState(str, Enum):
    collecting = "collecting"
    review = "review"  # complete; read back to the customer, awaiting their yes
    booking = "booking"  # confirm_booking is running
    booked = "booked"


@dataclass
class PendingBooking:
    """The viewing booking form (reapp.agent.booking). Filled by voice through
    update_booking_form and by the browser's form (booking.submit_form); booked from
    these values, never from anything the LLM re-types."""

    form_id: str
    state: BookingState = BookingState.collecting
    property_id: UUID | None = None
    property_title: str | None = None
    # ISO 8601 with the agency offset, as parse_future_local returned it.
    proposed_datetime: str | None = None
    full_name: str | None = None
    # E.164 ("+8801711234567"), as normalize_bd_mobile returned it.
    phone: str | None = None
    # Bumped on every change, so the browser can tell rounds of review apart.
    revision: int = 0
    # book_appointment's output once booked.
    summary: str | None = None


@dataclass
class UpcomingViewing:
    """A cold-called lead's soonest booked viewing appointment (not the listing
    open on the website; that is viewing_property_id). reschedule_viewing moves
    it."""

    booking_id: UUID
    when: datetime
    property_title: str | None = None


def _no_emit(event: dict) -> None:
    """The default emit: nobody is listening."""


@dataclass
class SessionUserdata:
    channel: Channel
    # Sends a UI event (shortlist, listing_focus, booking_form, end_call) to the
    # browser; the voice service sets it to forward them over the websocket.
    emit: Callable[[dict], None] = _no_emit
    client: Client | None = None
    call_schedule_id: UUID | None = None
    # Every listing shown this session, by a #number that stays fixed across
    # searches -- update_booking_form resolves the LLM's listing_number through
    # this, so the LLM never handles raw property UUIDs.
    shown_listings: dict[int, dict] = field(default_factory=dict)
    # The #number of the single listing card on screen (reapp.agent.listing_focus);
    # None while a search's shortlist is what's shown.
    focused_listing: int | None = None
    # The lead this session is about: a cold call's client, or the client
    # a booking created/found during a browser chat. The transcript
    # recorder links the conversation to it on close.
    client_id: UUID | None = None
    # The client's bookings and earlier conversations
    # (reapp.agent.client_history.ClientHistory), for the system prompt. None for
    # an unknown customer.
    history: "ClientHistory | None" = None
    # This session's `conversations` row, once the transcript recorder made it.
    conversation_id: UUID | None = None
    # Normalized criteria of this session's latest search_apartments call;
    # written back onto the client file when the session ends.
    last_search: dict | None = None
    # The listing the customer has open on the website's property page (see
    # viewing_context). None when they aren't on one.
    viewing_property_id: UUID | None = None
    # The viewing being booked (reapp.agent.booking); None until the first
    # update_booking_form call.
    pending_booking: PendingBooking | None = None
    # reapp.agent.booking_consent: the form's details as last read back to the customer
    # (booking_consent.snapshot), and the last thing the customer said since then.
    read_back: tuple | None = None
    last_said: str | None = None
    # A viewing was booked in this conversation.
    booked: bool = False
    # The browser's anonymous visitor id, stored on the conversation row so the
    # chat widget can list this browser's earlier conversations. None for cold calls.
    visitor_id: UUID | None = None
    # Cold calls only: the viewing this call follows up (session_context).
    upcoming_viewing: UpcomingViewing | None = None
    # Name given by the customer in conversation or on the booking form
    customer_name: str | None = None
    # end_call has been asked for; a second one does nothing.
    ending: bool = False
