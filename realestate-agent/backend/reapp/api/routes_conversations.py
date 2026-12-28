import logging
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from reapp.api.deps import get_current_admin, get_db
from reapp.config import get_settings
from reapp.models.conversation import ConversationStatus
from reapp.repositories import client_repo, conversation_repo
from reapp.schemas.conversation import (
    BulkDeleteRequest,
    BulkDeleteResult,
    ConversationDetail,
    ConversationListItem,
    ConversationMessageOut,
    ConversationOut,
    ConversationPage,
)

log = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/conversations",
    tags=["conversations"],
    dependencies=[Depends(get_current_admin)],
)

PREVIEW_MAX_CHARS = 140
# reapp.agent.userdata.Channel values (not imported, to keep the API process free of the agent package).
ChannelLiteral = Literal["inbound_chat", "outbound_coldcall", "outbound_followup"]


def _preview(text: str | None) -> str | None:
    if text is None or len(text) <= PREVIEW_MAX_CHARS:
        return text
    return text[: PREVIEW_MAX_CHARS - 1] + "…"


def list_items(rows) -> list[ConversationListItem]:
    return [
        ConversationListItem(
            **ConversationOut.model_validate(conversation).model_dump(),
            client_name=client_name,
            preview=_preview(first_message),
        )
        for conversation, client_name, first_message in rows
    ]


@router.get("", response_model=ConversationPage)
def list_conversations(
    db: Session = Depends(get_db),
    channel: ChannelLiteral | None = None,
    conversation_status: ConversationStatus | None = Query(default=None, alias="status"),
    client_id: uuid.UUID | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> ConversationPage:
    rows, total = conversation_repo.list_page(
        db,
        channel=channel,
        status=conversation_status.value if conversation_status else None,
        client_id=client_id,
        limit=limit,
        offset=offset,
    )
    return ConversationPage(items=list_items(rows), total=total, limit=limit, offset=offset)


def _audio_file(conversation_id: uuid.UUID) -> Path | None:
    """The call's recording, saved by the voice service when the call ends."""
    return next(iter(get_settings().conversations_path.glob(f"*_{conversation_id}.flac")), None)


@router.get("/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: uuid.UUID, db: Session = Depends(get_db)) -> ConversationDetail:
    conversation = conversation_repo.get(db, conversation_id)
    if conversation is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    client = client_repo.get(db, conversation.client_id) if conversation.client_id else None
    messages = conversation_repo.list_messages(db, conversation_id)
    return ConversationDetail(
        **ConversationOut.model_validate(conversation).model_dump(),
        client_name=client.full_name if client else None,
        client_email=client.email if client else None,
        client_phone=client.phone if client else None,
        has_audio=_audio_file(conversation_id) is not None,
        messages=[ConversationMessageOut.model_validate(message) for message in messages],
    )


@router.get("/{conversation_id}/audio")
def get_conversation_audio(conversation_id: uuid.UUID, download: bool = False) -> FileResponse:
    """The call's sound (FLAC, the customer left and the agent right), to play or to save."""
    path = _audio_file(conversation_id)
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This conversation has no recording")
    return FileResponse(
        path,
        media_type="audio/flac",
        filename=path.name,
        content_disposition_type="attachment" if download else "inline",
        headers={"Cache-Control": "private, no-store"},
    )


def _delete_copies(ids: list[uuid.UUID]) -> None:
    """The readable copies and recordings in logs/conversations/ go with the conversations."""
    folder = get_settings().conversations_path
    for conversation_id in ids:
        for path in [*folder.glob(f"*_{conversation_id}.txt"), *folder.glob(f"*_{conversation_id}.flac")]:
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                log.warning("the local copy %s could not be deleted: %s", path.name, exc)


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(conversation_id: uuid.UUID, db: Session = Depends(get_db)) -> Response:
    if not conversation_repo.delete_many(db, [conversation_id]):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    _delete_copies([conversation_id])
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/bulk-delete", response_model=BulkDeleteResult)
def bulk_delete_conversations(
    payload: BulkDeleteRequest, db: Session = Depends(get_db)
) -> BulkDeleteResult:
    ids = list(set(payload.ids))
    deleted = conversation_repo.delete_many(db, ids)
    _delete_copies(ids)
    return BulkDeleteResult(deleted=deleted)
