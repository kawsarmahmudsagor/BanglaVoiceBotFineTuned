"""Tells the agent which listing the customer has open on the website.

The property page sends the id of the listing it shows (and '' when it leaves).
The listing is loaded, numbered into `shown_listings` exactly like a search
result (so "book this one" resolves through the same listing_number), and
`set_viewing` returns a short note for the caller to append to the prompt it
built the conversation with (never to the current one, so notes don't stack).
"""

import logging
import uuid
from collections.abc import Callable

from reapp.agent.tools.search_apartments import _assign_listing_numbers, listing_card
from reapp.agent.userdata import SessionUserdata
from reapp.db.session import SessionLocal
from reapp.repositories import property_repo
from reapp.services.taka import format_taka

logger = logging.getLogger("agent.viewing_context")


def _load_card(property_id: uuid.UUID) -> dict | None:
    db = SessionLocal()
    try:
        prop = property_repo.get_active(db, property_id)
        return listing_card(prop) if prop is not None else None
    finally:
        db.close()


def viewing_note(number: int, card: dict) -> str:
    area = card["neighborhood"] or card["city"]
    price = format_taka(card["price"], sale=card["listing_type"] == "sale")
    return (
        f"\n\nThe user is currently viewing listing #{number}: {card['title']}, {area}, "
        f"{price} ({card['listing_type']}), on the website. When they say "
        f'"this one", "this flat" or similar, they mean it: pass listing_number {number} '
        "to update_booking_form when booking it. Refer to it aloud by title or area, never by "
        "#number."
    )


def set_viewing(
    userdata: SessionUserdata,
    value: str,
    load_card: Callable[[uuid.UUID], dict | None] = _load_card,
) -> str:
    """Records the listing the customer has open (`value` is its id, '' for none)
    and returns the note to append to the base prompt: '' when they aren't on a
    listing, or it is malformed or gone."""
    card = None
    property_id = None
    if value:
        try:
            property_id = uuid.UUID(value)
        except ValueError:
            logger.warning("ignoring malformed viewing_property_id %r", value)
        else:
            try:
                card = load_card(property_id)
            except Exception:
                logger.exception("could not load the viewed listing %s", property_id)

    if card is None:
        # Left the page, or a listing that's gone: drop the note.
        userdata.viewing_property_id = None
        return ""

    (number,) = _assign_listing_numbers(userdata.shown_listings, [card])
    userdata.viewing_property_id = property_id
    return viewing_note(number, card)
