"""A reply can't say a viewing is booked when it isn't, or name a price nobody gave it (revoice.reply_guard)."""

import uuid

import pytest

from reapp.agent.tools.registry import ToolSpec
from reapp.agent.userdata import BookingState, Channel, PendingBooking, SessionUserdata
from revoice.reply_filter import ListingFocusFilter
from revoice.reply_guard import PRICE_LINE
from revoice.tools import RealEstateTools


class Recorder:
    def add(self, *a, **kw) -> None:
        pass


def make(result="ok", **fields):
    userdata = SessionUserdata(channel=Channel.inbound_chat, **fields)
    specs = [ToolSpec(n, {"type": "function", "function": {"name": n}}, lambda ud, a: result, frozenset(Channel))
             for n in ("search_apartments", "book_appointment", "end_call")]
    return userdata, RealEstateTools(userdata, specs, Recorder())


def say(userdata, tools, *chunks):
    f = ListingFocusFilter(userdata, tools)
    return "".join([f.feed(c) for c in chunks] + [f.finish()])


def form(state, **changes):
    values = dict(property_id=uuid.UUID(int=1), property_title="Flat", proposed_datetime="2030-01-04T11:00:00+06:00",
                  full_name="রহিম", phone="+8801712345678")
    return PendingBooking(form_id="f", state=state, **{**values, **changes})


@pytest.mark.parametrize("claim", [
    "আপনার ভিউয়িং বুক হয়ে গেছে।", "আপনার ভিউয়িংটা বুক করে দিয়েছি।", "বুকিং সম্পন্ন হয়েছে।", "ভিউয়িং কনফার্ম হয়েছে।", "বুক করা হয়েছে।",
])
def test_a_false_booking_claim_is_replaced(claim):
    userdata, tools = make(pending_booking=form(BookingState.review))
    out = say(userdata, tools, "জি রহিম, ", claim, " আমাদের টিম যোগাযোগ করবে।")
    assert out.startswith("জি রহিম,") and claim not in out and "টিম" not in out and out.endswith("ঠিক আছে তো?")


def test_the_replacement_asks_for_what_is_missing():
    userdata, tools = make()
    assert "কোন ফ্ল্যাটটা" in say(userdata, tools, "বুক হয়ে গেছে।")
    userdata.pending_booking = form(BookingState.collecting, phone=None)
    assert say(userdata, tools, "বুক হয়ে গেছে।").strip() == "ভিউয়িংটা বুক করতে আপনার মোবাইল নম্বরটা বলবেন?"


def test_a_true_booking_claim_is_kept():
    userdata, tools = make(pending_booking=form(BookingState.booked), booked=True)
    text = "আপনার ভিউয়িং বুক হয়ে গেছে। আমাদের টিম যোগাযোগ করবে।"
    assert say(userdata, tools, text) == text


def test_a_claim_said_just_before_the_booking_goes_through_is_picked_up_again():
    userdata, tools = make(pending_booking=form(BookingState.review))
    f = ListingFocusFilter(userdata, tools)
    assert f.feed("বুক হয়ে গেছে।") == ""
    userdata.pending_booking.state = BookingState.booked
    assert f.feed("শুক্রবার ১১টায় দেখা হবে।") + f.finish() == "শুক্রবার ১১টায় দেখা হবে।"


@pytest.mark.parametrize("text", [
    "ভিউয়িংটা এখনো বুক হয়নি।", "তাহলে বুক করে দেবো?", "ভিউয়িং বুক হয়ে গেছে কি?", "বুক হয়ে গেলে টিম যোগাযোগ করবে।", "বুক করে দিচ্ছি।",
    "ঠিক হয়েছে, এলাকাটা মিরপুর।",
])
def test_other_talk_of_booking_is_kept(text):
    userdata, tools = make(pending_booking=form(BookingState.review))
    assert say(userdata, tools, text) == text


def test_an_invented_price_is_replaced_and_a_looked_up_one_kept():
    userdata, tools = make(result="#1 Mirpur flat, 22,000 taka a month; #2 Uttara, 1 crore 83 lakh")
    assert say(userdata, tools, "মিরপুরের ফ্ল্যাটটার ভাড়া ৯,৯৯৯ টাকা।").strip() == PRICE_LINE
    tools.call("search_apartments", {})
    good = "মিরপুরেরটা ২২,০০০ টাকা, উত্তরারটা ১ কোটি ৮৩ লাখ টাকা।"
    assert say(userdata, tools, good) == good
    assert PRICE_LINE in say(userdata, tools, "উত্তরারটা ১ কোটি ২০ লাখ টাকা।")


def test_prices_worked_out_from_known_ones_are_kept():
    userdata, tools = make()
    userdata.shown_listings = {1: {"id": "a", "price": 22000.0}, 2: {"id": "b", "price": 25000.0}}
    for text in ("প্রথমটা ৩,০০০ টাকা কম।", "দুই মাসের অগ্রিম মোট ৪৪,০০০ টাকা।", "ভাড়া প্রায় ২৪ হাজার টাকা।", "সাড়ে ২২ হাজার টাকার মতো।"):
        assert say(userdata, tools, text) == text


def test_budgets_counts_and_questions_are_not_prices():
    userdata, tools = make()
    for text in ("৩০,০০০ টাকার মধ্যে দেখছি।", "৩০,০০০ টাকায় দেখবেন?", "১,২০০ বর্গফুটের ফ্ল্যাট।", "নম্বর 01712345678।", "৫০% ছাড়।"):
        assert say(userdata, tools, text) == text


def test_text_streams_clause_by_clause():
    userdata, tools = make()
    f = ListingFocusFilter(userdata, tools)
    assert f.feed("জি, এক") == "জি,"
    assert f.feed(" মিনিট। আ") == " এক মিনিট।"


def test_a_wrong_price_of_the_only_listing_shown_becomes_the_real_one():
    userdata, tools = make()
    userdata.shown_listings[1] = {"title": "Office", "price": 650000.0, "sqft": 6500, "listing_type": "rent"}
    out = say(userdata, tools, "গুলশানে একটা অফিস আছে, যার ভাড়া ৬৫,০০০ টাকা।")
    assert out == "গুলশানে একটা অফিস আছে, ভাড়া ৬,৫০,০০০ টাকা।"
    userdata.shown_listings[2] = {"title": "Other", "price": 25000.0, "listing_type": "rent"}
    assert say(userdata, tools, "ভাড়া ৬৫,০০০ টাকা।").strip() == PRICE_LINE


@pytest.mark.parametrize(("said", "reply"), [
    ("বনানীতে দশ হাজার টাকায় ফ্ল্যাট হবে?", "বনানীতে ১০,০০০ টাকায় ফ্ল্যাট পাওয়া কঠিন হবে।"),
    ("আমার কাছে পঁচিশ হাজার আছে", "২৫,০০০ টাকায় দেখি।"), ("দেড় কোটি টাকা", "১ কোটি ৫০ লাখ টাকায় দেখি।"),
    ("সাড়ে আঠারো হাজার", "১৮,৫০০ টাকায় দেখি।"), ("বত্রিশ লাখ", "৩২ লাখ টাকায় দেখি।"), ("উনত্রিশ হাজার", "২৯,০০০ টাকায় দেখি।"),
])
def test_an_amount_the_customer_said_in_words_may_be_repeated(said, reply):
    userdata, tools = make()
    assert say(userdata, tools, reply) != reply
    tools.facts.add(said)
    assert say(userdata, tools, reply) == reply
