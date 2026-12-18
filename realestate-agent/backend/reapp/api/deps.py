from fastapi import HTTPException, Request, status

from reapp.db.session import get_db
from reapp.services.auth_service import decode_access_token
from reapp.services.voice_internal import VoiceInternal, shared_voice_internal

__all__ = ["get_db", "get_current_admin", "get_optional_admin", "get_voice_internal"]


def get_current_admin(request: Request) -> str:
    token = request.cookies.get("session")
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    username = decode_access_token(token)
    if not username:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired session")
    return username


def get_optional_admin(request: Request) -> str | None:
    """The admin's username, or None when there is no valid session (for routes
    that are public for some requests and admin-only for others)."""
    try:
        return get_current_admin(request)
    except HTTPException:
        return None


def get_voice_internal() -> VoiceInternal:
    return shared_voice_internal()
