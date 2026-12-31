from reapp.agent import booking
from reapp.agent.userdata import SessionUserdata


def book_appointment(userdata: SessionUserdata) -> str:
    """Books the viewing on the booking form, once it was read back and the customer said yes."""
    return booking.book_by_voice(userdata)
