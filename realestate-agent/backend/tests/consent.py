"""Booking by voice in the tests: the customer hears the form read back and says yes first."""

from datetime import datetime

from reapp.agent.booking_consent import note_customer, note_reply
from reapp.agent.tools.book_appointment import book_appointment
from reapp.agent.userdata import BookingState, SessionUserdata
from reapp.services.phone_numbers import bd_mobile_local


def agree(userdata: SessionUserdata) -> None:
    pending = userdata.pending_booking
    if pending is not None and pending.state == BookingState.review:
        hour = datetime.fromisoformat(pending.proposed_datetime).hour % 12 or 12
        note_reply(userdata, f"{pending.full_name}, {hour}টায় আসছেন। আপনার নম্বর {bd_mobile_local(pending.phone)}, ঠিক আছে তো?")
        note_customer(userdata, "হ্যাঁ, ঠিক আছে")


def yes_and_book(userdata: SessionUserdata) -> str:
    agree(userdata)
    return book_appointment(userdata)
