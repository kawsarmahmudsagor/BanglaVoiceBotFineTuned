"""Client for the voice service's /internal/* API (127.0.0.1 only, shared token)."""

import logging
from functools import lru_cache

import httpx

from reapp.config import get_settings

log = logging.getLogger(__name__)

_TIMEOUT_S = 10.0
# A preview synthesises speech, which can take a while on a cold worker.
_PREVIEW_TIMEOUT_S = 60.0


class VoiceUnavailable(Exception):
    """The voice service can't be reached."""


class VoiceBusy(Exception):
    """The voice service answered 409 (e.g. every slot is in a call); str() is its message."""


class VoiceError(Exception):
    """Any other non-2xx answer from the voice service."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return detail if isinstance(detail, str) and detail else response.text or response.reason_phrase


class VoiceInternal:
    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        settings = get_settings()
        self._client = httpx.Client(
            base_url=base_url or settings.voice_internal_url,
            headers={"X-Internal-Token": settings.internal_token if token is None else token},
            timeout=_TIMEOUT_S,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.TransportError as exc:  # connect refused, timeout, reset
            raise VoiceUnavailable(str(exc)) from exc
        if response.status_code == 409:
            raise VoiceBusy(_detail(response))
        if response.status_code >= 400:
            raise VoiceError(response.status_code, _detail(response))
        return response

    def catalog(self) -> list[dict]:
        return self._request("GET", "/internal/catalog").json()

    def refs(self, model: str) -> list[dict]:
        return self._request("GET", "/internal/tts/refs", params={"model": model}).json()

    def rescan(self) -> list[dict]:
        return self._request("POST", "/internal/rescan").json()

    def apply(self) -> dict:
        return self._request("POST", "/internal/apply").json()

    def status(self) -> dict:
        return self._request("GET", "/internal/status").json()

    def learn_words(self) -> None:
        """New listing, offer or agency text is saved: the voice learns to say its English words. Never raises (the
        voice service also looks when it starts)."""
        try:
            self._request("POST", "/internal/learn-words")
        except Exception as exc:
            log.warning("could not tell the voice service about new words: %s", exc)

    def preview(self, text: str | None, draft: dict) -> bytes:
        """WAV bytes of a Bangla sample (text None = the voice service's default
        sentence) in the saved voice settings with `draft` laid over them."""
        body = {"text": text, "draft": draft}
        return self._request("POST", "/internal/preview", json=body, timeout=_PREVIEW_TIMEOUT_S).content


@lru_cache
def shared_voice_internal() -> VoiceInternal:
    """The one client the app reuses across requests (one connection pool)."""
    return VoiceInternal()


def close_shared_voice_internal() -> None:
    """Closes the shared client if one was made; the next use makes a new one."""
    if shared_voice_internal.cache_info().currsize:
        shared_voice_internal().close()
        shared_voice_internal.cache_clear()
