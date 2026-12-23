"""Saves the conversations in the database that have no readable copy in logs/conversations/ yet.

    python -m revoice.export_conversations
"""

from sqlalchemy import select

from reapp.config import get_settings
from reapp.db.session import SessionLocal
from reapp.models.conversation import Conversation
from reapp.repositories import conversation_repo
from voicebot.conversation_files import ConversationFile, tool_line


def export(folder) -> int:
    saved = 0
    db = SessionLocal()
    try:
        for c in db.scalars(select(Conversation).where(Conversation.status == "ended").order_by(Conversation.started_at)):
            if any(folder.glob(f"*_{c.id}.txt")):
                continue
            copy = ConversationFile(folder, c.channel, str(c.id))
            for m in conversation_repo.list_messages(db, c.id):
                copy.add(m.role, tool_line(m.tool_name, m.tool_args) if m.role == "tool" else m.text, m.created_at)
            saved += copy.path is not None
    finally:
        db.close()
    return saved


if __name__ == "__main__":
    target = get_settings().logs_path / "conversations"
    print(f"{export(target)} conversations saved in {target}")
