from datetime import datetime

from reapp.agent.tools._datetime import check_viewing_hours, parse_future_local, spoken_local
from reapp.agent.tools.errors import ToolFailure
from reapp.agent.userdata import SessionUserdata
from reapp.config import get_settings
from reapp.db.session import SessionLocal
from reapp.repositories import booking_repo, call_schedule_repo, client_repo
from reapp.services import mock_email_service


def _move(userdata: SessionUserdata, when: datetime) -> None:
    """The database part."""
    viewing = userdata.upcoming_viewing
    db = SessionLocal()
    try:
        moved = booking_repo.update_time(db, viewing.booking_id, when)
        if moved is None:
            raise ToolFailure(
                "ওই ভিউয়িং বাতিল হয়ে গেছে, তাই সরানো যাবে না। গ্রাহককে জানান এবং নতুন একটি "
                "ভিউয়িং বুক করার প্রস্তাব দিন।"
            )
        booking, old_when = moved
        client = client_repo.get(db, booking.client_id)
        try:
            mock_email_service.send_invite(
                db,
                booking_id=booking.id,
                client_name=client.full_name if client is not None else "the customer",
                client_email=client.email if client is not None else None,
                client_phone=client.phone if client is not None else None,
                ceo_email=get_settings().ceo_email,
                property_title=viewing.property_title,
                when=when,
                rescheduled_from=old_when,
            )
        except Exception:
            pass
        entry = call_schedule_repo.get(db, userdata.call_schedule_id)
        if entry is not None:
            call_schedule_repo.update_fields(
                db, entry, {"outcome": f"viewing moved to {spoken_local(when)}"}
            )
    finally:
        db.close()


def reschedule_viewing(userdata: SessionUserdata, new_datetime: str) -> str:
    """Moves the lead's booked viewing to `new_datetime` (viewing follow-up calls only)."""
    if userdata.upcoming_viewing is None or userdata.call_schedule_id is None:
        raise ToolFailure("reschedule_viewing শুধু ভিউয়িং ফলো-আপ কলে ব্যবহার করা যায়।")
    when = parse_future_local(new_datetime, "new_datetime")
    check_viewing_hours(when, "new_datetime")
    _move(userdata, when)
    userdata.upcoming_viewing.when = when
    return (
        f"Viewing moved to {spoken_local(when)}. Tell the customer the new day and time, "
        'speaking to them as "you".'
    )
