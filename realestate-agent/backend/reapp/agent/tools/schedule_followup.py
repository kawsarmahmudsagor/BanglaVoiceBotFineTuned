from reapp.agent.tools._datetime import parse_future_local
from reapp.agent.tools.errors import ToolFailure
from reapp.agent.userdata import SessionUserdata
from reapp.db.session import SessionLocal
from reapp.models.call_schedule import CallStatus
from reapp.repositories import call_schedule_repo


def schedule_followup(userdata: SessionUserdata, follow_up_date: str, note: str) -> str:
    """Schedules a new cold call at `follow_up_date` and closes this one's entry."""
    if userdata.client is None or userdata.call_schedule_id is None:
        raise ToolFailure("schedule_followup শুধু আউটবাউন্ড কোল্ড-কল সেশনে ব্যবহার করা যায়।")

    when = parse_future_local(follow_up_date, "follow_up_date")

    db = SessionLocal()
    try:
        entry = call_schedule_repo.get(db, userdata.call_schedule_id)
        # A follow-up to a phone call rings the same phone.
        call_schedule_repo.create(
            db,
            client_id=userdata.client.id,
            scheduled_at=when,
            dial_number=entry.dial_number if entry is not None else None,
        )
        if entry is not None:
            call_schedule_repo.update_fields(
                db, entry, {"outcome": f"follow-up requested: {note}", "status": CallStatus.completed}
            )
    finally:
        db.close()

    return f"Follow-up scheduled for {when.isoformat()}. Wrap up the call politely."
