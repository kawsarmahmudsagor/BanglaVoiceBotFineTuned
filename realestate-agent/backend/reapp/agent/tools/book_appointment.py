from reapp.agent import booking
from reapp.agent.userdata import SessionUserdata


def book_appointment(userdata: SessionUserdata) -> str:
    """Books the viewing on the booking form, as it was last read back."""
    return booking.confirm_booking(userdata)
