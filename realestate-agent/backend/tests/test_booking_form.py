"""The booking form: update_booking_form, submit_form (the browser form) and the
booking_form UI events. Bookings hit the database with test numbers from
reserved_phone and are cleaned up by the client ids created."""

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from reserved_phone import delete_clients, unused_test_phone
from sqlalchemy import text

from reapp.agent import booking
from reapp.agent.booking import BookingNotReady
from reapp.agent.tools.book_appointment import book_appointment
from reapp.agent.tools.booking_form import update_booking_form
from reapp.agent.tools.errors import ToolFailure
from reapp.agent.userdata import BookingState, Channel, SessionUserdata
from reapp.db.session import SessionLocal

_created: list = []


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    delete_clients(_created)
    _created.clear()


def _future() -> str:
    # Midday local, inside live viewing hours whenever the tests run.
    day = datetime.now(timezone.utc) + timedelta(days=3)
    return day.strftime("%Y-%m-%dT11:00:00")


def _card() -> dict:
    db = SessionLocal()
    try:
        row = db.execute(
            text("select id, title from properties where is_active order by price limit 1")
        ).one()
        return {"id": str(row.id), "title": row.title}
    finally:
        db.close()


def _setup(*, client=None, channel=Channel.inbound_chat):
    events: list[dict] = []
    userdata = SessionUserdata(channel=channel, client=client, emit=events.append)
    return SimpleNamespace(userdata=userdata, events=events)


def _forms(t) -> list[dict]:
    return [e["form"] for e in t.events if e["type"] == "booking_form"]


def _open_form(t, **fields) -> str:
    t.userdata.shown_listings[1] = _card()
    return update_booking_form(t.userdata, listing_number=1, **fields)


def _bookings(client_id) -> int:
    db = SessionLocal()
    try:
        return db.scalar(text("select count(*) from bookings where client_id = :c"), {"c": client_id})
    finally:
        db.close()


# ---- update_booking_form ----


def test_the_form_needs_a_time_before_review():
    t = _setup()
    out = _open_form(t, full_name="Pytest Form", phone=unused_test_phone())
    pending = t.userdata.pending_booking
    assert pending.state == BookingState.collecting
    assert "which day and time" in out
    # The form isn't shown until the time is settled.
    assert _forms(t) == []

    out = update_booking_form(t.userdata, proposed_datetime=_future())
    assert pending.state == BookingState.review
    assert "Read back the name, the phone number" in out
    assert [form["state"] for form in _forms(t)] == ["review"]
    assert _forms(t)[-1]["form_id"] == pending.form_id


def test_a_time_outside_viewing_hours_is_refused_politely():
    t = _setup()
    _open_form(t, full_name="Pytest Form", phone=unused_test_phone())
    late = _future().replace("T11:00:00", "T19:30:00")
    with pytest.raises(ToolFailure) as exc:
        update_booking_form(t.userdata, proposed_datetime=late)
    message = exc.value.message
    assert "8 AM to 6 PM" in message
    assert "অন্য কোনো দিন" in message
    pending = t.userdata.pending_booking
    assert pending.proposed_datetime is None
    assert pending.state == BookingState.collecting

    update_booking_form(t.userdata, proposed_datetime=_future().replace("T11:00:00", "T17:00:00"))
    assert pending.state == BookingState.review


def test_the_day_and_time_come_first_then_the_form_appears():
    t = _setup()
    out = _open_form(t)
    assert "which day and time" in out
    assert "Don't ask for their name or number yet" in out
    assert _forms(t) == []

    out = update_booking_form(t.userdata, proposed_datetime=_future())
    assert "their name, their mobile number" in out
    assert "the booking form is now on screen" in out
    assert "Never ask for an email address" in out
    assert [form["state"] for form in _forms(t)] == ["collecting"]


def test_pushed_state_shows_the_local_phone_and_listing():
    t = _setup()
    _open_form(t, proposed_datetime=_future(), full_name="  Pytest   Form ", phone="+৮৮০ ১৩৯৯-৯৯৯০০০")
    form = _forms(t)[-1]
    assert form["phone"] == "01399999000"
    assert form["full_name"] == "Pytest Form"
    assert form["property_title"] == t.userdata.shown_listings[1]["title"]
    assert form["state"] == "review"
    assert form["errors"] == {}


def test_an_invalid_field_is_named_and_the_rest_kept():
    t = _setup()
    with pytest.raises(ToolFailure, match="phone"):
        _open_form(t, proposed_datetime=_future(), full_name="Pytest Form", phone="12345")
    pending = t.userdata.pending_booking
    assert pending.full_name == "Pytest Form"
    assert pending.phone is None
    assert _forms(t)[-1]["errors"] == {"phone": booking.PHONE_ERROR}


def test_this_one_on_a_property_page_fills_the_property():
    t = _setup()
    card = _card()
    t.userdata.shown_listings[4] = card
    t.userdata.viewing_property_id = uuid.UUID(card["id"])
    update_booking_form(t.userdata, proposed_datetime=_future())
    assert t.userdata.pending_booking.property_title == card["title"]


@pytest.mark.parametrize("channel", [Channel.outbound_coldcall, Channel.outbound_followup])
def test_outbound_call_prefills_name_and_phone_from_the_lead(channel):
    lead = SimpleNamespace(id=uuid.uuid4(), full_name="Pytest Lead", phone="01711-234567", email=None)
    t = _setup(client=lead, channel=channel)
    _open_form(t, proposed_datetime=_future())
    pending = t.userdata.pending_booking
    assert pending.full_name == "Pytest Lead"
    assert pending.phone == "+8801711234567"
    assert pending.state == BookingState.review


# ---- submit_form ----


def _submit(t, values: dict):
    """submit_form as the browser calls it: with the form_id it is looking at."""
    return booking.submit_form(t.userdata, {"form_id": t.userdata.pending_booking.form_id, **values})


def test_submit_without_a_form_is_out_of_date():
    ok, errors = booking.submit_form(_setup().userdata, {"full_name": "X", "phone": "01711234567"})
    assert (ok, errors) == (False, {"form": booking.FORM_OUT_OF_DATE})


def test_submit_for_a_stale_form_id_is_refused():
    t = _setup()
    _open_form(t, proposed_datetime=_future())
    values = {"form_id": "old", "full_name": "X", "phone": "01711234567"}
    assert booking.submit_form(t.userdata, values) == (False, {"form": booking.FORM_OUT_OF_DATE})
    assert t.userdata.pending_booking.full_name is None
    assert booking.submit_form(t.userdata, {"full_name": "X"}) == (False, {"form": booking.FORM_OUT_OF_DATE})


def test_submit_with_bad_values_returns_field_errors():
    t = _setup()
    _open_form(t, proposed_datetime=_future())
    ok, errors = _submit(t, {"full_name": " ", "phone": "0171"})
    assert ok is False
    assert set(errors) == {"full_name", "phone"}
    assert t.userdata.pending_booking.state == BookingState.collecting
    assert _forms(t)[-1]["errors"] == errors


def test_submit_completes_the_form():
    t = _setup()
    _open_form(t, proposed_datetime=_future())
    ok, errors = _submit(t, {"full_name": "Pytest Form", "phone": "01711234567"})
    assert (ok, errors) == (True, {})
    pending = t.userdata.pending_booking
    assert pending.state == BookingState.review
    assert (pending.full_name, pending.phone) == ("Pytest Form", "+8801711234567")
    assert _forms(t)[-1]["state"] == "review"


def test_submit_without_a_time_keeps_collecting():
    t = _setup()
    _open_form(t)
    ok, _ = _submit(t, {"full_name": "Pytest Form", "phone": "01711234567"})
    assert ok is True
    assert t.userdata.pending_booking.state == BookingState.collecting
    assert booking.missing_fields(t.userdata.pending_booking) == ["the date and time"]


def test_submit_after_booking_is_refused():
    t = _setup()
    _open_form(t, proposed_datetime=_future(), full_name="Pytest Form", phone=unused_test_phone())
    book_appointment(t.userdata)
    _created.append(t.userdata.client_id)
    ok, errors = _submit(t, {"full_name": "Other", "phone": "01711234567"})
    assert (ok, errors) == (False, {"form": booking.ALREADY_BOOKED})
    assert t.userdata.pending_booking.full_name == "Pytest Form"


def test_submit_while_booking_is_refused():
    t = _setup()
    _open_form(t, proposed_datetime=_future(), full_name="Pytest Form", phone=unused_test_phone())
    t.userdata.pending_booking.state = BookingState.booking
    ok, errors = _submit(t, {"full_name": "Other", "phone": "01711234567"})
    assert (ok, errors) == (False, {"form": booking.ALREADY_BOOKED})


# ---- booking ----


def test_a_spoken_yes_is_refused_until_the_form_is_in_review():
    t = _setup()
    _open_form(t, proposed_datetime=_future(), full_name="Pytest Form", phone=unused_test_phone())
    t.userdata.pending_booking.state = BookingState.collecting  # the customer is editing
    with pytest.raises(BookingNotReady):
        book_appointment(t.userdata)
    assert t.userdata.client_id is None


def test_booking_emits_the_booked_form():
    t = _setup()
    _open_form(t, proposed_datetime=_future(), full_name="Pytest Form", phone=unused_test_phone())
    summary = book_appointment(t.userdata)
    _created.append(t.userdata.client_id)

    assert summary.startswith("Booked a viewing")
    assert t.userdata.pending_booking.state == BookingState.booked
    assert _bookings(t.userdata.client_id) == 1
    assert _forms(t)[-1]["state"] == "booked"
    with pytest.raises(BookingNotReady, match="ইতিমধ্যে বুক"):
        book_appointment(t.userdata)
    assert _bookings(t.userdata.client_id) == 1


def test_a_booking_that_fails_goes_back_to_review_and_shows_the_error(monkeypatch):
    t = _setup()
    _open_form(t, proposed_datetime=_future(), full_name="Pytest Form", phone=unused_test_phone())

    def broken(*_args):
        raise RuntimeError("db down")

    monkeypatch.setattr(booking, "_book", broken)
    with pytest.raises(RuntimeError):
        book_appointment(t.userdata)
    assert t.userdata.pending_booking.state == BookingState.review
    assert list(_forms(t)[-1]["errors"]) == ["form"]


def test_a_new_form_after_booking_keeps_name_and_phone():
    t = _setup()
    phone = unused_test_phone()
    _open_form(t, proposed_datetime=_future(), full_name="Pytest Form", phone=phone)
    book_appointment(t.userdata)
    _created.append(t.userdata.client_id)
    first = t.userdata.pending_booking
    update_booking_form(t.userdata, listing_number=1)
    second = t.userdata.pending_booking
    assert second.form_id != first.form_id
    assert (second.full_name, second.phone) == (first.full_name, first.phone)
    assert second.proposed_datetime is None


def test_missing_name_and_phone_asks_politely_in_one_sentence():
    t = _setup()
    out = _open_form(t, proposed_datetime=_future())
    assert "আপনার নাম আর মোবাইল নম্বরটা বলবেন?" in out
    assert "Never as two questions back to back" in out
    assert "চাইলে স্ক্রিনের ফর্মেও লিখে দিতে পারেন।" in out


def test_missing_time_is_asked_in_one_short_question_with_the_viewing_hours():
    out = _open_form(_setup())
    assert "সকাল ৮টা থেকে সন্ধ্যা ৬টার মধ্যে কোন দিন, কয়টার দিকে আসতে চান?" in out
    assert "If they have heard the hours already, leave them out" in out


def test_no_form_text_uses_the_stiff_wording():
    for out in (_open_form(_setup()), _open_form(_setup(), proposed_datetime=_future())):
        assert "অনুগ্রহ করে" not in out and "চাচ্ছিলেন" not in out and "live viewing" not in out


def test_when_name_is_collected_should_not_ask_for_name_again():
    out = _open_form(_setup(), proposed_datetime=_future(), full_name="এমডি ইজাজুল হক")
    assert "DO NOT ask for their name again" in out
    assert "The customer's name is ALREADY collected and saved as \"এমডি ইজাজুল হক\"" in out
    assert "আপনার মোবাইল নম্বরটা বলবেন?" in out
    assert "আপনার নাম আর মোবাইল নম্বরটা বলবেন" not in out
    assert "আপনার নামটা বলবেন" not in out


def test_tool_error_reminds_name_already_saved():
    with pytest.raises(ToolFailure) as exc:
        _open_form(_setup(), proposed_datetime=_future(), full_name="এমডি ইজাজুল হক", phone="0177777777")
    assert "আবার নাম জিজ্ঞেস করবেন না" in exc.value.message
    assert 'ইতিমধ্যে "এমডি ইজাজুল হক" হিসেবে' in exc.value.message


def test_extract_customer_name():
    from reapp.agent.booking import extract_customer_name

    assert extract_customer_name("আমার নাম এমডি ইজাজুল হক") == "এমডি ইজাজুল হক"
    assert extract_customer_name("জি আমার নাম তানভীর আহমেদ, আমি উত্তরায় বাসা খুঁজছি") == "তানভীর আহমেদ"
    assert extract_customer_name("আমি সাকিব বলছি") == "সাকিব"
    assert extract_customer_name("My name is John Doe") == "John Doe"
    assert extract_customer_name("আমি উত্তরায় বাসা খুঁজছিলাম") is None
    assert extract_customer_name("আমি বাসা খুঁজছি") is None
    assert extract_customer_name("আমি মিরপুর থেকে বলছি") is None
