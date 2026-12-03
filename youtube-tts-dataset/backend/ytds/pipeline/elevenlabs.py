"""ElevenLabs Scribe batch speech-to-text with key rotation (spec 2026-12-03 ElevenLabs §4).

Keys are used in order. A key out of credits (402, or 401 about quota) is marked exhausted and the next key
retries the same audio; any other 401 marks the key dead. 429, 5xx and network errors retry the same key after
1, 2 and 4 s. Key values never appear in errors, logs or status()."""
from __future__ import annotations

import logging
import threading
import time

import httpx

URL = "https://api.elevenlabs.io/v1/speech-to-text"
RETRY_WAITS = (1.0, 2.0, 4.0)
log = logging.getLogger(__name__)


class ElevenLabsExhausted(RuntimeError):
    """Every key is out of credits or invalid."""


class ElevenLabsFailed(RuntimeError):
    """This request failed for a reason other than credits."""


def _detail(resp: httpx.Response) -> tuple[str, str]:
    """(code, message) from an error body; either may be empty."""
    try:
        d = resp.json().get("detail")
    except (ValueError, AttributeError):
        return "", resp.text[:200]
    if isinstance(d, dict):
        return str(d.get("code") or d.get("status") or ""), str(d.get("message") or "")
    return "", str(d or "")


class ElevenLabsClient:
    def __init__(self, keys: list[str], model_id: str = "scribe_v3", transport: httpx.BaseTransport | None = None,
                 sleep=time.sleep, timeout: float = 600.0):
        self._keys = list(keys)
        self._model = model_id
        self._sleep = sleep
        self._http = httpx.Client(transport=transport, timeout=timeout)
        self._lock = threading.Lock()
        self._exhausted: set[int] = set()
        self._dead: set[int] = set()

    def _next_key(self) -> int | None:
        with self._lock:
            for i in range(len(self._keys)):
                if i not in self._exhausted and i not in self._dead:
                    return i
        return None

    @property
    def available(self) -> bool:
        return self._next_key() is not None

    def status(self) -> dict:
        with self._lock:
            return {"keys": len(self._keys), "exhausted": len(self._exhausted), "dead": len(self._dead),
                    "model": self._model}

    def _redact(self, text: str) -> str:
        for k in self._keys:
            if k:
                text = text.replace(k, "***")
        return text

    def _post(self, key: str, flac: bytes) -> httpx.Response | None:
        """One request with retries on 429/5xx/network errors; None when retries ran out."""
        data = {"model_id": self._model, "language_code": "ben", "timestamps_granularity": "word",
                "tag_audio_events": "false", "diarize": "false"}
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                r = self._http.post(URL, headers={"xi-api-key": key}, data=data,
                                    files={"file": ("audio.flac", flac, "audio/flac")})
                if r.status_code != 429 and r.status_code < 500:
                    return r
                why = f"HTTP {r.status_code}"
            except httpx.HTTPError as e:
                why = type(e).__name__
            if attempt < len(RETRY_WAITS):
                log.warning("ElevenLabs %s, retrying in %.0f s", why, RETRY_WAITS[attempt])
                self._sleep(RETRY_WAITS[attempt])
        raise ElevenLabsFailed(f"ElevenLabs request failed after retries ({why})")

    def transcribe(self, flac: bytes) -> list[dict]:
        """Word entries ({type: "word", text, start, end}) for one audio file, in seconds from its start."""
        while True:
            i = self._next_key()
            if i is None:
                raise ElevenLabsExhausted("all ElevenLabs keys are out of credits or invalid")
            r = self._post(self._keys[i], flac)
            if r.status_code == 200:
                return [w for w in r.json().get("words") or [] if w.get("type") == "word"]
            code, msg = _detail(r)
            if r.status_code == 402 or (r.status_code == 401 and "quota" in f"{code} {msg}".lower()):
                with self._lock:
                    self._exhausted.add(i)
                log.warning("ElevenLabs key %d of %d is out of credits", i + 1, len(self._keys))
                continue
            if r.status_code == 401:
                with self._lock:
                    self._dead.add(i)
                log.warning("ElevenLabs key %d of %d was rejected (%s)", i + 1, len(self._keys), self._redact(code))
                continue
            raise ElevenLabsFailed(self._redact(f"ElevenLabs HTTP {r.status_code}: {msg or code}"))
