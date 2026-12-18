"""The property page's listing id -> the note appended to the agent's prompt.
Listings come from a stub loader."""

import uuid

from reapp.agent.userdata import Channel, SessionUserdata
from reapp.agent.viewing_context import set_viewing


def _card(property_id: uuid.UUID, title: str) -> dict:
    return {
        "id": str(property_id),
        "title": title,
        "address_line": "Road 1",
        "city": "Dhaka",
        "neighborhood": "Gulshan",
        "price": 45000.0,
        "listing_type": "rent",
        "property_type": "apartment",
        "bedrooms": 3,
        "bathrooms": 2.0,
        "sqft": 1400,
        "amenities": ["lift"],
        "image_url": None,
        "images": None,
    }


def _userdata() -> SessionUserdata:
    return SessionUserdata(channel=Channel.inbound_chat)


def test_viewed_listing_gets_a_number_and_a_note():
    pid = uuid.uuid4()
    userdata = _userdata()
    note = set_viewing(userdata, str(pid), {pid: _card(pid, "Lakeview Flat")}.get)

    assert userdata.viewing_property_id == pid
    assert userdata.shown_listings[1]["id"] == str(pid)
    assert "viewing listing #1: Lakeview Flat, Gulshan, 45,000 taka" in note


def test_already_shown_listing_keeps_its_number():
    shown, viewed = uuid.uuid4(), uuid.uuid4()
    listings = {shown: _card(shown, "First"), viewed: _card(viewed, "Second")}
    userdata = _userdata()
    userdata.shown_listings[1] = listings[shown]
    userdata.shown_listings[2] = listings[viewed]

    assert "listing #2: Second" in set_viewing(userdata, str(viewed), listings.get)
    assert len(userdata.shown_listings) == 2


def test_empty_value_drops_the_note():
    pid = uuid.uuid4()
    userdata = _userdata()
    assert set_viewing(userdata, str(pid), {pid: _card(pid, "Lakeview Flat")}.get)
    assert set_viewing(userdata, "") == ""
    assert userdata.viewing_property_id is None


def test_switching_pages_replaces_the_note_instead_of_stacking():
    a, b = uuid.uuid4(), uuid.uuid4()
    listings = {a: _card(a, "Alpha"), b: _card(b, "Bravo")}
    userdata = _userdata()
    set_viewing(userdata, str(a), listings.get)
    note = set_viewing(userdata, str(b), listings.get)
    assert "Alpha" not in note
    assert note.count("currently viewing") == 1
    assert userdata.viewing_property_id == b


def test_unknown_malformed_or_failing_listing_clears_the_note():
    userdata = _userdata()
    assert set_viewing(userdata, str(uuid.uuid4()), {}.get) == ""
    assert set_viewing(userdata, "not-a-uuid") == ""

    def broken(_pid):
        raise RuntimeError("db down")

    assert set_viewing(userdata, str(uuid.uuid4()), broken) == ""
    assert userdata.shown_listings == {}
    assert userdata.viewing_property_id is None
