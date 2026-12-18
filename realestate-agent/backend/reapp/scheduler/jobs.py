import asyncio
import logging
from datetime import datetime, timedelta, timezone

from psycopg.errors import UndefinedTable
from sqlalchemy.exc import ProgrammingError

from reapp.config import get_settings
from reapp.db.session import SessionLocal
from reapp.rag import jobs as rag_jobs
from reapp.repositories import call_schedule_repo, conversation_repo

logger = logging.getLogger("scheduler")


async def poll_due_calls() -> None:
    """Marks due call_schedule rows 'dispatched' (dispatched_at set), which makes
    the dashboard's incoming-call page ring them in the browser. The claim itself
    is the whole dispatch: there is no room to create. Runs on an interval via
    APScheduler (see worker.py)."""
    db = SessionLocal()
    try:
        due_entries = call_schedule_repo.claim_due_entries(db, limit=5)
    finally:
        db.close()

    for entry in due_entries:
        logger.info("dispatched cold call for call_schedule=%s", entry.id)


async def sweep_unanswered_calls() -> None:
    """Marks dispatched cold calls nobody answered within coldcall_ring_timeout_s
    as missed (no dashboard tab open, or nobody picked up). Runs on an interval
    via APScheduler (see worker.py)."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=get_settings().coldcall_ring_timeout_s)

    def _sweep() -> list:
        db = SessionLocal()
        try:
            return call_schedule_repo.mark_unanswered_missed(db, dispatched_before=cutoff)
        finally:
            db.close()

    for entry_id in await asyncio.to_thread(_sweep):
        logger.info("cold call call_schedule=%s not answered, marked missed", entry_id)


# A conversation still "active" this long after its last message lost its agent
# worker (crash/kill) before the shutdown callback could close it.
STALE_CONVERSATION_IDLE = timedelta(hours=2)


def _sweep_stale_conversations() -> int:
    db = SessionLocal()
    try:
        return conversation_repo.end_stale(db, idle_for=STALE_CONVERSATION_IDLE)
    finally:
        db.close()


async def sweep_stale_conversations() -> None:
    """Marks conversations left `active` by a crashed worker as ended. Runs on
    an interval via APScheduler (see worker.py)."""
    ended = await asyncio.to_thread(_sweep_stale_conversations)
    if ended:
        logger.info("ended %d stale conversation(s)", ended)


# Orphaned `processing` jobs are reset once, before this process runs any job.
# Done lazily on the first tick rather than at startup, and retried every tick
# until it works: in Docker the scheduler can start before the api container
# has run the migrations, so embedding_jobs may not exist yet.
_orphans_reset = False
_waiting_for_table_logged = False


def _process_embedding_jobs() -> int:
    global _orphans_reset, _waiting_for_table_logged
    db = SessionLocal()
    try:
        if not _orphans_reset:
            rag_jobs.reset_orphaned_jobs(db)
            _orphans_reset = True
    except ProgrammingError as exc:
        db.rollback()
        if isinstance(exc.orig, UndefinedTable):
            if not _waiting_for_table_logged:
                logger.warning("embedding_jobs table missing (migrations not run yet?); will retry")
                _waiting_for_table_logged = True
            return 0
        raise
    finally:
        db.close()
    return rag_jobs.process_pending_jobs()


async def process_embedding_jobs() -> None:
    """Runs pending knowledge-base embedding jobs. The whole batch runs in a
    worker thread so poll_due_calls is never held up by an embedding call;
    APScheduler's max_instances=1 keeps it to one batch at a time."""
    try:
        processed = await asyncio.to_thread(_process_embedding_jobs)
    except Exception:
        logger.exception("embedding job processing failed")
        return
    if processed:
        logger.info("processed %d embedding job(s)", processed)
