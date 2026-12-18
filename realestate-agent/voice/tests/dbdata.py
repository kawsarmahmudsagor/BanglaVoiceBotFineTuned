"""Rows for tests against the real-estate test Postgres (the backend's DATABASE_URL), cleaned up by the ids created.

Phone numbers come from the backend tests' reserved range (0139999xxxx), checked unused, so a test never books onto or
deletes a real client."""

import random
import uuid
from datetime import datetime, timezone

from sqlalchemy import text

from reapp.db.session import SessionLocal
from reapp.models.call_schedule import CallStatus
from reapp.repositories import call_schedule_repo, client_repo, conversation_repo
from reapp.services.phone_numbers import normalize_bd_mobile

TEST_PHONE_PREFIX = "0139999"


def unused_test_phone() -> str:
    db = SessionLocal()
    try:
        for _ in range(50):
            local = f"{TEST_PHONE_PREFIX}{random.randrange(10_000):04d}"
            if client_repo.find_by_phone(db, normalize_bd_mobile(local)) is None:
                return local
    finally:
        db.close()
    raise RuntimeError("no unused test phone number left")


def make_lead(full_name: str = "রহিম") -> tuple[uuid.UUID, uuid.UUID]:
    """A client with a dispatched call_schedule row: (client_id, call_schedule_id)."""
    db = SessionLocal()
    try:
        client = client_repo.create(db, {"full_name": full_name, "phone": normalize_bd_mobile(unused_test_phone())})
        entry = call_schedule_repo.create(db, client_id=client.id, scheduled_at=datetime.now(timezone.utc))
        call_schedule_repo.update_fields(db, entry, {"status": CallStatus.dispatched,
                                                     "dispatched_at": datetime.now(timezone.utc)})
        return client.id, entry.id
    finally:
        db.close()


def first_property() -> dict:
    db = SessionLocal()
    try:
        row = db.execute(text("select id, title from properties where is_active order by price limit 1")).one()
        return {"id": str(row.id), "title": row.title}
    finally:
        db.close()


def schedule_row(entry_id: uuid.UUID):
    db = SessionLocal()
    try:
        entry = call_schedule_repo.get(db, entry_id)
        db.expunge(entry)
        return entry
    finally:
        db.close()


def client_row(client_id: uuid.UUID):
    db = SessionLocal()
    try:
        client = client_repo.get(db, client_id)
        db.expunge(client)
        return client
    finally:
        db.close()


def conversation_row(conversation_id: uuid.UUID):
    db = SessionLocal()
    try:
        conversation = conversation_repo.get(db, conversation_id)
        db.expunge(conversation)
        return conversation
    finally:
        db.close()


def message_rows(conversation_id: uuid.UUID) -> list[tuple]:
    db = SessionLocal()
    try:
        return [(m.seq, m.role, m.text, m.tool_name) for m in conversation_repo.list_messages(db, conversation_id)]
    finally:
        db.close()


def booking_count(client_id: uuid.UUID) -> int:
    db = SessionLocal()
    try:
        return db.execute(text("select count(*) from bookings where client_id = :c"), {"c": client_id}).scalar()
    finally:
        db.close()


def delete_rows(conversation_ids, client_ids) -> None:
    """Deletes these conversations (with their messages) and clients (with their bookings, invites and schedule)."""
    conversations = [str(i) for i in conversation_ids if i is not None]
    clients = [str(i) for i in client_ids if i is not None]
    db = SessionLocal()
    try:
        if conversations:
            db.execute(text("delete from conversations where id::text = any(:ids)"), {"ids": conversations})
        if clients:
            p = {"ids": clients}
            db.execute(text("delete from conversations where client_id::text = any(:ids)"), p)
            db.execute(text("delete from meeting_invites where booking_id in "
                            "(select id from bookings where client_id::text = any(:ids))"), p)
            db.execute(text("delete from bookings where client_id::text = any(:ids)"), p)
            db.execute(text("delete from clients where id::text = any(:ids)"), p)
        db.commit()
    finally:
        db.close()
