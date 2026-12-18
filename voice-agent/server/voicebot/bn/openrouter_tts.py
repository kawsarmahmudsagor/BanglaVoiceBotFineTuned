"""Cloud TTS through OpenRouter's speech API (POST /api/v1/audio/speech), e.g. fish-audio/s3-pro:free.

OpenRouterClient has the interface of tts-playground's WorkerClient (load / alive / synth / close, sample_rate), so the
catalog entry (engine = "openrouter") runs through the same BanglaWorkerEngine and WorkerStream as the local models:
bn_normalize, the স -> শ respelling, per-sentence timings, crash handling and the reference voice picker all apply.

A reference clip is sent as input_references (voice cloning: the clip, base64, plus its transcript); the "builtin"
reference sends none, so the provider's default voice speaks (or options.voice, a provider voice id, when set).
Audio is requested as raw PCM (16-bit little-endian mono) and streamed to RealtimeTTS as it arrives.
Stdlib only (urllib)."""
from __future__ import annotations

import base64
import json
import logging
import mimetypes
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

from voicebot.bn.playground import WorkerError

log = logging.getLogger(__name__)

SPEECH_URL = "https://openrouter.ai/api/v1/audio/speech"
CHUNK_BYTES = 4096
RETRY_STATUSES = (429, 502, 503)   # rate limited (free endpoints) / upstream failure: one retry after a pause
REF_MAX_BYTES = 15 * 1024 * 1024   # OpenRouter's limit for a decoded inline reference
# Standard types, not mimetypes' guess (Linux says audio/x-wav for .wav).
AUDIO_MIME = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg", ".m4a": "audio/mp4"}


def _http_error(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
        msg = json.loads(body).get("error", {}).get("message") or body
    except Exception:  # noqa: BLE001 - a non-JSON error body: the status is enough
        msg = exc.reason
    return f"OpenRouter TTS HTTP {exc.code}: {str(msg)[:300]}"


class OpenRouterClient:
    """WorkerClient look-alike that synthesizes each request with one HTTP call.

    synth(req) yields ("A", pcm bytes) chunks, then ("J", {"ev": "done", ...}) or ("J", {"ev": "error", ...}). An
    HTTP or network failure is a sentence error (the next sentence is tried); the client never "dies" except by
    close(), so the reply goes on."""

    def __init__(self, model: str, api_key: str, *, sample_rate: int = 44100, speed: float = 1.0,
                 voice: str | None = None, timeout_s: float = 60.0, url: str = SPEECH_URL,
                 opener: Callable = urllib.request.urlopen, retry_wait_s: float = 1.5,
                 provider_sort: str = ""):
        self.model, self.api_key, self.speed, self.voice = model, api_key, speed, voice
        self.provider_sort = provider_sort
        self.timeout_s, self.url, self._open, self.retry_wait_s = timeout_s, url, opener, retry_wait_s
        self.sample_rate: int | None = None
        self._rate = int(sample_rate)
        self._alive = False
        self._ref_cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def alive(self) -> bool:
        return self._alive

    def load(self, ckpt: str = "", device: str = "") -> dict:
        if not self.api_key:
            raise WorkerError("OPENROUTER_API_KEY is not set (voice-agent/.env); the OpenRouter TTS cannot run")
        self.sample_rate, self._alive = self._rate, True
        return {"ev": "loaded", "sample_rate": self._rate}

    def close(self) -> None:
        self._alive = False

    # ---------- request ----------

    def _ref_data_url(self, wav: str) -> str:
        with self._lock:
            hit = self._ref_cache.get(wav)
        if hit is not None:
            return hit
        data = Path(wav).read_bytes()
        if len(data) > REF_MAX_BYTES:
            raise WorkerError(f"reference clip {wav} is over 15 MB; OpenRouter refuses it")
        mime = AUDIO_MIME.get(Path(wav).suffix.lower()) or mimetypes.guess_type(wav)[0] or "audio/wav"
        url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        with self._lock:
            self._ref_cache[wav] = url
        return url

    def body(self, req: dict) -> dict:
        body: dict = {"model": self.model, "input": req["text"], "response_format": "pcm"}
        if self.speed != 1.0:
            body["speed"] = self.speed
        ref_wav, ref_text = req.get("ref_wav") or "", (req.get("ref_text") or "").strip()
        if ref_wav:
            refs: list[dict] = [{"type": "input_audio", "input_audio": {"data": self._ref_data_url(ref_wav)}}]
            if ref_text:
                refs.append({"type": "text", "text": ref_text})
            body["input_references"] = refs
        elif self.voice:
            body["voice"] = self.voice
        if self.provider_sort:
            body["provider"] = {"sort": self.provider_sort}
        return body

    def _post(self, body: dict):
        request = urllib.request.Request(self.url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                         method="POST", headers={"Authorization": f"Bearer {self.api_key}",
                                                                 "Content-Type": "application/json"})
        for attempt in (1, 2):
            try:
                return self._open(request, timeout=self.timeout_s)
            except urllib.error.HTTPError as exc:
                if attempt == 1 and exc.code in RETRY_STATUSES:
                    log.warning("%s; retrying once", _http_error(exc))
                    time.sleep(self.retry_wait_s)
                    continue
                raise WorkerError(_http_error(exc)) from None
            except (urllib.error.URLError, OSError) as exc:
                raise WorkerError(f"OpenRouter TTS request failed: {exc}") from None
        raise AssertionError("unreachable")

    def synth(self, req: dict) -> Iterator[tuple[str, dict | bytes]]:
        if not self._alive:
            raise WorkerError("OpenRouter TTS client is closed")
        start = time.perf_counter()
        try:
            resp = self._post(self.body(req))
        except (WorkerError, OSError) as exc:
            yield "J", {"ev": "error", "message": str(exc)}
            return
        total, carry = 0, b""
        try:
            with resp:
                ctype = (resp.headers.get("Content-Type") or "") if getattr(resp, "headers", None) else ""
                if "json" in ctype:   # an error reported with a 200
                    raise WorkerError(f"OpenRouter TTS returned JSON, not audio: {resp.read()[:300]!r}")
                while self._alive:
                    chunk = resp.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    chunk, carry = carry + chunk, b""
                    if len(chunk) % 2:   # 16-bit samples: keep an odd byte for the next chunk
                        chunk, carry = chunk[:-1], chunk[-1:]
                    if chunk:
                        total += len(chunk)
                        yield "A", chunk
        except (WorkerError, OSError, ValueError) as exc:
            yield "J", {"ev": "error", "message": str(exc)}
            return
        if total == 0:
            yield "J", {"ev": "error", "message": "OpenRouter TTS returned no audio"}
            return
        yield "J", {"ev": "done", "synth_s": time.perf_counter() - start, "audio_s": total / 2 / self._rate}


def make_openrouter_stream(entry, settings, *, opener: Callable = urllib.request.urlopen):
    """The WorkerStream for an engine = "openrouter" catalog entry (voicebot.tts.make_tts)."""
    from voicebot.bn.tts_worker import make_worker_stream

    opts = entry.options or {}
    client = OpenRouterClient(entry.model, getattr(settings, "openrouter_api_key", ""),
                              sample_rate=int(opts.get("sample_rate", getattr(settings, "openrouter_tts_sample_rate",
                                                                              44100))),
                              speed=float(opts.get("speed", getattr(settings, "openrouter_tts_speed", 1.0))),
                              voice=opts.get("voice") or entry.voice, opener=opener,
                              provider_sort=getattr(settings, "openrouter_provider_sort", ""))
    return make_worker_stream(entry, settings, spawn=lambda family: client)
