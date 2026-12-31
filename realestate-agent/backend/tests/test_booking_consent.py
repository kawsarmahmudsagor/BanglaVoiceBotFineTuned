"""A spoken booking needs a read-back the customer heard, then a clear yes (reapp.agent.booking_consent)."""

import uuid
from datetime import datetime, timedelta

import pytest

from reapp.agent import booking
from reapp.agent.booking import BookingNotReady, book_by_voice
from reapp.agent.booking_consent import is_yes, note_customer, note_reply, reads_back
from reapp.agent.tools._datetime import agency_tz
from reapp.agent.userdata import BookingState, Channel, PendingBooking, SessionUserdata

READ_BACK = "রহিম, শুক্রবার সকাল ১১টায় বসিলার ২ বেডরুমের ফ্ল্যাটটা দেখতে আসছেন। আপনার নম্বর 01712345678, সব ঠিক আছে তো?"


def form(**changes) -> PendingBooking:
    values = dict(form_id="f", state=BookingState.review, property_id=uuid.UUID(int=1), property_title="Flat",
                  proposed_datetime="2030-01-04T11:00:00+06:00", full_name="রহিম", phone="+8801712345678")
    return PendingBooking(**{**values, **changes})


@pytest.fixture
def call(monkeypatch) -> SessionUserdata:
    userdata = SessionUserdata(channel=Channel.inbound_chat, pending_booking=form())
    userdata.made = []
    monkeypatch.setattr(booking, "_book", lambda ud, pending, when: userdata.made.append(when) or uuid.uuid4())
    return userdata


def test_no_booking_in_the_reply_that_fills_the_form(call):
    note_customer(call, "আমার নাম রহিম, নম্বর 01712345678")
    with pytest.raises(BookingNotReady, match="শোনানো হয়নি"):
        book_by_voice(call)
    assert call.made == [] and call.pending_booking.state == BookingState.review


def test_a_read_back_and_a_yes_book(call):
    note_reply(call, READ_BACK)
    note_customer(call, "জি ঠিক আছে")
    assert book_by_voice(call).startswith("Booked a viewing")
    assert len(call.made) == 1 and call.booked


def test_a_read_back_alone_does_not_book(call):
    note_customer(call, "হ্যাঁ")   # before the read-back: a yes to something else
    note_reply(call, READ_BACK)
    with pytest.raises(BookingNotReady, match="হ্যাঁ বলেননি"):
        book_by_voice(call)


def test_a_question_after_the_read_back_is_no_yes_but_a_later_yes_is(call):
    note_reply(call, READ_BACK)
    note_customer(call, "আচ্ছা এই ফ্ল্যাটে পার্কিং আছে?")
    with pytest.raises(BookingNotReady):
        book_by_voice(call)
    note_reply(call, "জি, পার্কিং আছে। তাহলে ভিউয়িংটা বুক করে দেবো?")
    note_customer(call, "হ্যাঁ দেন")
    book_by_voice(call)
    assert len(call.made) == 1


def test_an_interrupted_read_back_does_not_count(call):
    note_reply(call, "রহিম, শুক্রবার সকাল ১১টায়")
    note_customer(call, "হ্যাঁ")
    with pytest.raises(BookingNotReady, match="শোনানো হয়নি"):
        book_by_voice(call)


def test_a_changed_detail_needs_a_new_read_back(call):
    note_reply(call, READ_BACK)
    call.pending_booking.proposed_datetime = "2030-01-04T15:00:00+06:00"
    note_customer(call, "হ্যাঁ")
    with pytest.raises(BookingNotReady, match="শোনানো হয়নি"):
        book_by_voice(call)


@pytest.mark.parametrize("text, expected", [
    (READ_BACK, True),
    ("রহিম, শুক্রবার বেলা এগারোটায় আসছেন, নম্বর 0171-234 5678, ঠিক আছে?", True),
    ("রহিম, শুক্রবার সকাল ১০টায় আসছেন, নম্বর 01712345678, ঠিক আছে?", False),   # not the form's time
    ("রহিম, শুক্রবার সকাল ১১টায় আসছেন, নম্বর 01712345679, ঠিক আছে?", False),   # not the form's number
    ("সব ঠিক আছে তো?", False),
])
def test_reads_back(text, expected):
    assert reads_back(form(), text) is expected


@pytest.mark.parametrize("when, spoken", [("14:30", "আড়াইটায়"), ("13:30", "দেড়টায়"), ("11:45", "পৌনে ১২টায়"), ("15:00", "৩টায়")])
def test_reads_back_times_said_in_other_ways(when, spoken):
    assert reads_back(form(proposed_datetime=f"2030-01-04T{when}:00+06:00"), f"{spoken}, 01712345678")


@pytest.mark.parametrize("said", [
    "হ্যাঁ", "জি", "জ্বি", "হুম", "হ্যাঁ ঠিক আছে", "জি নম্বর ঠিক আছে, কনফার্ম করেন", "ঠিক আছে বুক করুন", "ok", "yes confirm",
    "হ্যাঁ, কোনো সমস্যা নেই", "করে দেন", "হ্যাঁ, পার্কিং আছে?", "জি সকাল ১১টায় ঠিক আছে", "হ্যাঁ 01712345678", "ji thik ache",
])
def test_clear_yes(said):
    assert is_yes(form(), said)


@pytest.mark.parametrize("said", [
    "", "না", "না না, ভুল", "পার্কিং আছে?", "জি, কত টাকা লাগবে?", "ঠিক কত টাকা?", "হ্যাঁ কিন্তু সময়টা বদলান", "হ্যাঁ ১২টায় করেন",
    "একটু পরে জানাচ্ছি", "ঠিক নেই", "নম্বরটা 01812345678 হবে", "আমার নাম করিম", "থাক লাগবে না", "হ্যালো",
])
def test_not_a_clear_yes(said):
    assert not is_yes(form(), said)


@pytest.mark.parametrize(("days", "day", "ok"), [
    (1, "আগামীকাল", True), (1, "আগামী কাল", True), (1, "কাল", True), (2, "পরশু", True), (0, "আজ", True), (2, "আগামীকাল", False),
    (30, "পরশু", False), (1, "আজকে", False), (3, "সকাল", True),
])
def test_the_day_read_back_must_be_the_forms(days, day, ok):
    when = (datetime.now(agency_tz()) + timedelta(days=days)).replace(hour=11, minute=0, second=0, microsecond=0)
    pending = form(proposed_datetime=when.isoformat())
    assert reads_back(pending, f"রহিম, {day} ১১টায় দেখতে আসছেন। আপনার নম্বর 01712345678, ঠিক আছে তো?") is ok


@pytest.mark.parametrize(("day", "ok"), [
    ("শুক্রবার", True), ("মঙ্গলবার", False), ("৪ জানুয়ারি", True), ("৪ঠা জানুয়ারি", True), ("৪ ফেব্রুয়ারি", False),
])
def test_a_weekday_or_month_read_back_must_be_the_forms(day, ok):
    assert reads_back(form(), f"রহিম, {day} সকাল ১১টায় আসছেন। আপনার নম্বর 01712345678, ঠিক আছে তো?") is ok
