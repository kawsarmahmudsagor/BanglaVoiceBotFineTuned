from reapp.agent import booking
from reapp.agent.tools.errors import ToolFailure
from reapp.agent.userdata import SessionUserdata


def update_booking_form(
    userdata: SessionUserdata,
    listing_number: int | None = None,
    proposed_datetime: str | None = None,
    full_name: str | None = None,
    phone: str | None = None,
) -> str:
    """Fills in the viewing booking form with what the customer just said."""
    pending = booking.open_form(userdata)
    errors = booking.merge(
        userdata,
        pending,
        listing_number=listing_number,
        proposed_datetime=proposed_datetime,
        full_name=full_name,
        phone=phone,
    )
    booking.push_state(userdata, pending, errors)
    if errors:
        problems = " ".join(f"{field}: {message}" for field, message in errors.items())
        name_note = (
            f" গ্রাহকের নাম ইতিমধ্যে \"{pending.full_name}\" হিসেবে সংগ্রহ ও সংরক্ষণ করা হয়েছে; আবার নাম জিজ্ঞেস করবেন না।"
            if pending.full_name
            else ""
        )
        raise ToolFailure(
            f"সংরক্ষণ হয়নি -- {problems}.{name_note} বাকি সব তথ্য সংরক্ষিত হয়েছে। বাতিল হওয়া তথ্যটি "
            "গ্রাহকের কাছে আবার জেনে নিয়ে update_booking_form আবার কল করুন।"
        )
    return booking.next_step(pending)
