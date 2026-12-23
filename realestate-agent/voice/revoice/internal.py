"""The voice service's internal API (spec §6): /internal/* for the real-estate backend only. Every request carries
X-Internal-Token equal to INTERNAL_TOKEN (an unset token refuses all); __main__ binds the service to 127.0.0.1."""

import hmac
import logging
from typing import Callable

from fastapi import APIRouter, Depends, Header, HTTPException, Response, status
from pydantic import BaseModel

from revoice.settings_apply import Applier, SlotsBusy

log = logging.getLogger(__name__)


class PreviewRequest(BaseModel):
    text: str | None = None
    draft: dict = {}


def create_internal_router(token: str, get_applier: Callable[[], Applier | None]) -> APIRouter:
    def check_token(x_internal_token: str | None = Header(default=None)) -> None:
        if not token or x_internal_token is None or not hmac.compare_digest(x_internal_token.encode(),
                                                                            token.encode()):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid internal token")

    def applier() -> Applier:
        found = get_applier()
        if found is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The voice service is starting")
        return found

    router = APIRouter(prefix="/internal", dependencies=[Depends(check_token)])

    @router.get("/catalog")
    def catalog(a: Applier = Depends(applier)) -> list[dict]:
        return a.catalog()

    @router.get("/tts/refs")
    def tts_refs(model: str, a: Applier = Depends(applier)) -> list[dict]:
        refs = a.refs(model)
        if refs is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown TTS model {model!r}")
        return refs

    @router.post("/rescan")
    def rescan(a: Applier = Depends(applier)) -> list[dict]:
        return a.rescan()

    @router.post("/apply")
    def apply(a: Applier = Depends(applier)) -> dict:
        try:
            return a.apply()
        except Exception as exc:
            log.exception("could not apply the saved settings")
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"Could not apply the settings: {exc}")

    @router.post("/learn-words", status_code=status.HTTP_202_ACCEPTED)
    def learn_words(a: Applier = Depends(applier)) -> dict:
        a.learn_words()
        return {"started": True}

    @router.get("/status")
    def get_status(a: Applier = Depends(applier)) -> dict:
        return a.status()

    @router.post("/preview")
    def preview(body: PreviewRequest, a: Applier = Depends(applier)) -> Response:
        try:
            wav = a.preview(body.text, body.draft)
        except SlotsBusy as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc))
        except Exception as exc:
            log.exception("preview failed")
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Preview failed: {exc}")
        return Response(content=wav, media_type="audio/wav")

    return router
