"""Cloud STT through OpenRouter's transcription API (POST /api/v1/audio/transcriptions), e.g.
fish-audio/transcribe-2-pro:free.

OpenRouterSTTEngine is a RealtimeSTT transcription engine: register() adds it to RealtimeSTT's engine factory as
"openrouter", so a catalog entry with engine = "openrouter" builds an AudioToTextRecorder like the local models (VAD,
turn end, the P7 chunked decode and the turn records are unchanged; every decode is one HTTP request). voicebot.stt
calls register() at import, so the transcription worker (a thread on Linux, a spawned process on Windows that
re-imports voicebot.stt) has it too. The API key is read from the settings (OPENROUTER_API_KEY in .env) in the
worker itself, never from the catalog. Stdlib only (urllib, wave)."""
from __future__ import annotations

import base64
import io
import json
import logging
import time
import urllib.error
import urllib.request
import wave
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

ENGINE_NAME = "openrouter"
TRANSCRIBE_URL = "https://openrouter.ai/api/v1/audio/transcriptions"
SAMPLE_RATE = 16000                 # RealtimeSTT hands the engine float32 mono audio at 16 kHz
RETRY_STATUSES = (429, 502, 503, 504)


def register() -> bool:
    """Add the engine to RealtimeSTT's factory (idempotent). False when RealtimeSTT is not installed."""
    try:
        from RealtimeSTT.transcription_engines import factory
    except ImportError:
        return False
    # import_module ignores the package for an absolute module name, so the factory loads this module by path.
    factory.ENGINE_CLASS_PATHS.setdefault(ENGINE_NAME, (__name__, "OpenRouterSTTEngine"))
    return True


def wav_bytes(audio) -> bytes:
    """float32 [-1, 1] (or int16) mono 16 kHz samples as a 16-bit PCM WAV file."""
    a = np.asarray(audio)
    if a.dtype != np.int16:
        a = (np.clip(a.astype(np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(a.tobytes())
    return buf.getvalue()


def _http_error(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
        msg = json.loads(body).get("error", {}).get("message") or body
    except Exception:  # noqa: BLE001 - a non-JSON error body: the status is enough
        msg = exc.reason
    return f"OpenRouter STT HTTP {exc.code}: {str(msg)[:300]}"


def transcribe_wav(model: str, api_key: str, wav: bytes, *, language: str | None = None, prompt: str | None = None,
                   timeout_s: float = 60.0, url: str = TRANSCRIBE_URL, opener: Callable = urllib.request.urlopen,
                   retry_wait_s: float = 1.5, provider_sort: str = "") -> dict:
    """One transcription request (JSON with base64 audio); the parsed response ({"text": ..., "usage": ...}).
    A rate limit or upstream failure is retried once. RuntimeError on failure."""
    body: dict = {"model": model, "input_audio": {"data": base64.b64encode(wav).decode("ascii"), "format": "wav"}}
    if language:
        body["language"] = language
    if prompt:
        body["prompt"] = prompt
    if provider_sort:
        body["provider"] = {"sort": provider_sort}
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Authorization": f"Bearer {api_key}",
                                              "Content-Type": "application/json"})
    for attempt in (1, 2):
        try:
            with opener(request, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if attempt == 1 and exc.code in RETRY_STATUSES:
                log.warning("%s; retrying once", _http_error(exc))
                time.sleep(retry_wait_s)
                continue
            raise RuntimeError(_http_error(exc)) from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise RuntimeError(f"OpenRouter STT request failed: {exc}") from None
    raise AssertionError("unreachable")


def _api_key() -> str:
    from voicebot.config import Settings

    return Settings.load().openrouter_api_key


def _provider_sort() -> str:
    from voicebot.config import Settings

    return Settings.load().openrouter_provider_sort


try:
    from RealtimeSTT.transcription_engines.base import (BaseTranscriptionEngine, TranscriptionEngineError,
                                                        TranscriptionInfo, TranscriptionResult)
except ImportError:  # the server venv without the runtime extra: register() returns False, nothing builds the engine
    BaseTranscriptionEngine = object  # type: ignore[assignment,misc]
else:
    class OpenRouterSTTEngine(BaseTranscriptionEngine):
        """config.model: the OpenRouter model id. engine_options: timeout_s, prompt (context words), url."""

        engine_name = ENGINE_NAME
        supports_streaming = False

        def __init__(self, config, *, api_key: str | None = None, opener: Callable = urllib.request.urlopen):
            super().__init__(config)
            opts = dict(config.engine_options or {})
            self.api_key = _api_key() if api_key is None else api_key
            if not self.api_key:
                raise TranscriptionEngineError("OPENROUTER_API_KEY is not set (voice-agent/.env); the OpenRouter "
                                               "STT cannot run")
            self.timeout_s = float(opts.get("timeout_s", 60.0))
            self.prompt = opts.get("prompt") or None
            self.url = opts.get("url", TRANSCRIBE_URL)
            self.provider_sort = opts["provider_sort"] if "provider_sort" in opts else _provider_sort()
            self._open = opener

        def warmup(self, audio) -> None:
            """No warm-up request: nothing loads locally, and it would spend a free-tier request on English."""

        def transcribe(self, audio, language=None, use_prompt=True, **kwargs) -> TranscriptionResult:
            audio = self._normalize_audio(audio)
            try:
                out = transcribe_wav(self.config.model, self.api_key, wav_bytes(audio), language=language or None,
                                     prompt=self.prompt if use_prompt else None, timeout_s=self.timeout_s,
                                     url=self.url, opener=self._open, provider_sort=self.provider_sort)
            except RuntimeError as exc:
                raise TranscriptionEngineError(str(exc)) from None
            text = (out.get("text") or "").strip()
            return TranscriptionResult(text=text, info=TranscriptionInfo(language=out.get("language") or language,
                                                                         language_probability=1.0),
                                       metadata={"usage": out.get("usage")})
