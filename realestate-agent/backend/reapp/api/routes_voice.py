"""Voice: the ticket the browser opens /voice/ws with, and the admin proxy to the voice
service's internal API (catalog, reference voices, status, preview)."""

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from reapp.api.deps import get_current_admin, get_db, get_optional_admin, get_voice_internal
from reapp.models.call_schedule import CallStatus
from reapp.repositories import call_schedule_repo
from reapp.services import agent_config_service
from reapp.services.voice_internal import VoiceBusy, VoiceError, VoiceInternal, VoiceUnavailable
from reapp.services.voice_ticket import issue_ticket

router = APIRouter(prefix="/api/voice", tags=["voice"])

_LIVE_CALL = (CallStatus.dispatched, CallStatus.in_progress)


class TicketRequest(BaseModel):
    channel: Literal["inbound", "coldcall", "followup"]
    visitor_id: uuid.UUID | None = None
    call_schedule_id: uuid.UUID | None = None


class TicketOut(BaseModel):
    ticket: str
    # Speaker isolation goes by loudness: the browser must not even the mic's levels out.
    auto_gain: bool = True


class PreviewRequest(BaseModel):
    text: str | None = None
    # Unsaved model/ref/fast/steps/sh-voices the dashboard wants to hear.
    draft: dict = {}


@router.post("/ticket", response_model=TicketOut)
def create_ticket(
    payload: TicketRequest,
    admin: str | None = Depends(get_optional_admin),
    db: Session = Depends(get_db),
) -> TicketOut:
    """Inbound is public (the visitor id is the browser's anonymous id). A cold call
    or follow-up is answered by the admin on a call_schedule row that is live."""
    auto_gain = agent_config_service.load().speaker_filter != "isolation"
    if payload.channel == "inbound":
        if payload.visitor_id is None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "visitor_id is required")
        return TicketOut(
            ticket=issue_ticket("inbound", visitor_id=payload.visitor_id), auto_gain=auto_gain
        )

    if admin is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    if payload.call_schedule_id is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "call_schedule_id is required")
    entry = call_schedule_repo.get(db, payload.call_schedule_id)
    if entry is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Call not found")
    if entry.status not in _LIVE_CALL:
        raise HTTPException(status.HTTP_409_CONFLICT, "This call is not ringing or in progress")
    return TicketOut(
        ticket=issue_ticket(payload.channel, call_schedule_id=payload.call_schedule_id),
        auto_gain=auto_gain,
    )


def _voice_errors(call, *args):
    """Runs a VoiceInternal call, mapping its failures to HTTP errors."""
    try:
        return call(*args)
    except VoiceUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Voice service is not running") from exc
    except VoiceBusy as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except VoiceError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Voice service error: {exc}") from exc


@router.get("/catalog", dependencies=[Depends(get_current_admin)])
def get_catalog(voice: VoiceInternal = Depends(get_voice_internal)) -> list[dict]:
    return _voice_errors(voice.catalog)


@router.get("/refs", dependencies=[Depends(get_current_admin)])
def get_refs(model: str, voice: VoiceInternal = Depends(get_voice_internal)) -> list[dict]:
    return _voice_errors(voice.refs, model)


@router.post("/rescan", dependencies=[Depends(get_current_admin)])
def rescan(voice: VoiceInternal = Depends(get_voice_internal)) -> list[dict]:
    return _voice_errors(voice.rescan)


@router.get("/status", dependencies=[Depends(get_current_admin)])
def get_status(voice: VoiceInternal = Depends(get_voice_internal)) -> dict:
    return _voice_errors(voice.status)


@router.post("/preview", dependencies=[Depends(get_current_admin)])
def preview(payload: PreviewRequest, voice: VoiceInternal = Depends(get_voice_internal)) -> Response:
    wav = _voice_errors(voice.preview, payload.text, payload.draft)
    return Response(content=wav, media_type="audio/wav")
