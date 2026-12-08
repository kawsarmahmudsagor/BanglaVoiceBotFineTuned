"""ElevenLabs text-to-speech client for cloned-voice batches (spec 2026-12-08 ElevenLabs TTS datasets).

One key. 401 about quota and 402 mean out of credits; any other 401 means the key is rejected. 429, 5xx and
network errors retry after 1, 2, 4 and 8 s, except that a text-to-speech POST is not retried once it was sent
(read timeout, dropped connection): it raises TtsMaybeCharged, since the audio may already be billed. Output is raw 24 kHz PCM, with mp3 as a fallback when the account
refuses it. The key never appears in errors or logs.

Context field checked 2026-12-08 against
https://elevenlabs.io/docs/api-reference/text-to-speech/convert : the body takes `previous_text` (text spoken
before this request) and `next_text`; the page states no length limit, so CONTEXT_MAX is our own cap."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import httpx

from ytds.pipeline.elevenlabs import _detail

BASE_URL = "https://api.elevenlabs.io"
RETRY_WAITS = (1.0, 2.0, 4.0, 8.0)
FORMATS = ("pcm_24000", "mp3_44100_128")
CONTEXT_FIELD = "previous_text"
CONTEXT_MAX = 500  # characters kept from the end of the preceding text
SIMILARITY_BOOST = 0.75
log = logging.getLogger(__name__)


class TtsOutOfCredits(RuntimeError):
    """The key has no characters left."""


class TtsKeyRejected(RuntimeError):
    """ElevenLabs refused the key."""


class TtsFailed(RuntimeError):
    """This request failed for a reason other than credits or the key."""


MAYBE_CHARGED = "Request timed out after sending; ElevenLabs may have charged for it."


class TtsMaybeCharged(TtsFailed):
    """A text-to-speech request failed after it was sent (read timeout, dropped connection): ElevenLabs may have
    generated and billed the audio, so it is not sent again and its characters count as spent."""


@dataclass
class TtsResult:
    audio: bytes
    fmt: str
    cost: int


class TtsClient:
    def __init__(self, key: str, base_url: str = BASE_URL, transport: httpx.BaseTransport | None = None,
                 sleep=time.sleep, timeout: float = 120.0):
        self._key = key
        self._base = base_url.rstrip("/")
        self._sleep = sleep
        self._http = httpx.Client(transport=transport, timeout=timeout)
        self.context_ok = True
        self.fmt = FORMATS[0]

    @property
    def available(self) -> bool:
        return bool(self._key)

    def close(self) -> None:
        """Close the HTTP connections (the runner makes one client per batch run)."""
        self._http.close()

    def _redact(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key else text

    def _send(self, method: str, path: str, *, paid: bool = False, **kw) -> httpx.Response:
        """One request with retries on 429/5xx/network errors; returns the first other response. A paid request
        (text-to-speech) retries only errors raised before it was sent (connect error or timeout): after a read
        timeout or a dropped connection the audio may already be billed, so it raises TtsMaybeCharged."""
        why = ""
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                r = self._http.request(method, self._base + path, headers={"xi-api-key": self._key}, **kw)
                if r.status_code != 429 and r.status_code < 500:
                    return r
                why = f"HTTP {r.status_code}"
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                why = type(e).__name__
            except httpx.HTTPError as e:
                if paid:
                    log.warning("ElevenLabs TTS %s after sending; not retried", type(e).__name__)
                    raise TtsMaybeCharged(MAYBE_CHARGED) from None
                why = type(e).__name__
            if attempt < len(RETRY_WAITS):
                log.warning("ElevenLabs TTS %s, retrying in %.0f s", why, RETRY_WAITS[attempt])
                self._sleep(RETRY_WAITS[attempt])
        raise TtsFailed(f"ElevenLabs request failed after retries ({why})")

    def _check(self, r: httpx.Response) -> tuple[str, str]:
        """Raise for credit and key errors; return (code, message) of any other error body."""
        code, msg = _detail(r)
        if r.status_code == 402 or (r.status_code == 401 and "quota" in f"{code} {msg}".lower()):
            raise TtsOutOfCredits("ElevenLabs key is out of credits")
        if r.status_code == 401:
            raise TtsKeyRejected("ElevenLabs rejected the key")
        return code, msg

    def voices(self) -> list[dict]:
        r = self._send("GET", "/v2/voices", params={"page_size": 100})
        if r.status_code != 200:
            code, msg = self._check(r)
            raise TtsFailed(self._redact(f"ElevenLabs HTTP {r.status_code}: {msg or code}"))
        out = []
        for v in r.json().get("voices") or []:
            if v.get("category") not in ("cloned", "generated"):
                continue
            langs = [str(x.get("language") or x.get("language_id") or "")
                     for x in v.get("verified_languages") or [] if isinstance(x, dict)]
            out.append({"id": v.get("voice_id"), "name": v.get("name") or "", "category": v["category"],
                        "languages": [x for x in langs if x]})
        out.sort(key=lambda v: (v["category"] != "cloned", v["name"].lower()))
        return out

    def subscription(self) -> dict:
        r = self._send("GET", "/v1/user/subscription")
        if r.status_code != 200:
            code, msg = self._check(r)
            raise TtsFailed(self._redact(f"ElevenLabs HTTP {r.status_code}: {msg or code}"))
        d = r.json()
        limit, used = int(d.get("character_limit") or 0), int(d.get("character_count") or 0)
        return {"remaining": limit - used, "limit": limit, "used": used,
                "reset_unix": d.get("next_character_count_reset_unix"), "tier": d.get("tier")}

    def speak(self, text: str, *, voice_id: str, model_id: str, seed: int, stability: float,
              context: str | None = None) -> TtsResult:
        body = {"text": text, "model_id": model_id, "language_code": "bn", "seed": seed,
                "voice_settings": {"stability": stability, "similarity_boost": SIMILARITY_BOOST}}
        if context and self.context_ok:
            body[CONTEXT_FIELD] = context[-CONTEXT_MAX:]
        path = f"/v1/text-to-speech/{voice_id}"
        for _ in range(3):  # at most one context fallback and one format fallback
            r = self._send("POST", path, paid=True, params={"output_format": self.fmt}, json=body)
            if r.status_code == 200:
                try:
                    cost = int(r.headers.get("character-cost", ""))
                except ValueError:
                    cost = len(text)
                return TtsResult(r.content, self.fmt, cost)
            code, msg = self._check(r)
            low = f"{code} {msg}".lower()
            if CONTEXT_FIELD in body and CONTEXT_FIELD in low:
                del body[CONTEXT_FIELD]
                self.context_ok = False
                log.warning("ElevenLabs rejected %s; sending no context from now on", CONTEXT_FIELD)
                continue
            if self.fmt == FORMATS[0] and r.status_code in (400, 403, 422) and (
                    "output_format" in low or "pcm" in low or "format" in low):
                self.fmt = FORMATS[1]
                log.warning("ElevenLabs refused %s; using %s", FORMATS[0], FORMATS[1])
                continue
            raise TtsFailed(self._redact(f"ElevenLabs HTTP {r.status_code}: {msg or code}"))
        raise TtsFailed("ElevenLabs request failed after fallbacks")
