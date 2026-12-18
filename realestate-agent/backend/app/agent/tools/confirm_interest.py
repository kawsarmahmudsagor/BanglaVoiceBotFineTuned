from app.agent.tools.errors import ToolFailure
from app.agent.userdata import SessionUserdata
from app.db.session import SessionLocal
from app.models.call_schedule import CallStatus
from app.repositories import call_schedule_repo


def confirm_interest(
    userdata: SessionUserdata,
    still_interested: bool,
    reason_if_not: str | None = None,
) -> str:
    """Records whether the called lead still wants to hear about listings."""
    if userdata.call_schedule_id is None:
        raise ToolFailure("confirm_interest শুধু আউটবাউন্ড কোল্ড-কল সেশনে ব্যবহার করা যায়।")

    db = SessionLocal()
    try:
        entry = call_schedule_repo.get(db, userdata.call_schedule_id)
        if entry is None:
            raise ToolFailure("এই সেশনের কল শিডিউল এন্ট্রি খুঁজে পাওয়া যায়নি।")
        outcome = "interested" if still_interested else f"not interested: {reason_if_not or 'no reason given'}"
        call_schedule_repo.update_fields(
            db,
            entry,
            {
                "outcome": outcome,
                "status": CallStatus.completed if not still_interested else None,
            },
        )
    finally:
        db.close()

    return "Recorded." if still_interested else "Recorded — wrap up the call politely."
