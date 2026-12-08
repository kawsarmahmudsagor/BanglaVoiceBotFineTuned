"""ElevenLabs Scribe batch speech-to-text with key rotation (spec 2026-12-03 ElevenLabs §4).

Keys are used in order. A key out of credits (402, or 401 about quota) is marked exhausted and the next key
retries the same audio; any other 401 marks the key dead. 429, 5xx and network errors retry the same key after
1, 2 and 4 s. Key values never appear in errors, logs or status()."""
from __future__ import annotations

import io
import logging
import threading
import time
from pathlib import Path
from typing import Callable

import httpx
import soundfile as sf

from ytds.pipeline.audio16k import SR, load_16k

BASE_URL = "https://api.elevenlabs.io"
RETRY_WAITS = (1.0, 2.0, 4.0)
PAD_S = 0.1  # chunk audio runs this far past its first and last piece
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
                 sleep=time.sleep, timeout: float = 600.0, base_url: str = BASE_URL):
        self._url = f"{base_url.rstrip('/')}/v1/speech-to-text"
        self._keys = list(keys)
        self._model = self.model_id = model_id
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
    def key_number(self) -> int | None:
        """1-based number of the key in use (the first usable one), for log lines; never the key itself."""
        i = self._next_key()
        return None if i is None else i + 1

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
                r = self._http.post(self._url, headers={"xi-api-key": key}, data=data,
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


def plan_chunks(pieces: list[dict], max_s: float = 300.0) -> list[list[dict]]:
    """Consecutive pieces of one range, in start order, grouped so a chunk spans at most max_s (a lone longer
    piece is its own chunk). A full chunk closes at its largest gap among the boundaries that leave it at
    least max_s - 60 s long, else before the piece that does not fit."""
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    for p in sorted(pieces, key=lambda p: (p["range_idx"], p["start_s"])):
        if cur and cur[0]["range_idx"] != p["range_idx"]:
            chunks.append(cur)
            cur = []
        while cur and p["end_s"] - cur[0]["start_s"] > max_s:
            nxt = cur[1:] + [p]
            ok = [j for j in range(len(cur)) if cur[j]["end_s"] - cur[0]["start_s"] >= max_s - 60.0]
            j = max(ok, key=lambda j: nxt[j]["start_s"] - cur[j]["end_s"]) if ok else len(cur) - 1
            chunks.append(cur[:j + 1])
            cur = cur[j + 1:]
        cur.append(p)
    if cur:
        chunks.append(cur)
    return chunks


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def assign_words(words: list[dict], pieces: list[dict], offset_s: float) -> list[list[dict]]:
    """One word list per piece: {text, start, end} with absolute times (Scribe time + offset_s, rounded to ms).
    Each word goes to the piece holding its midpoint, else to the nearest piece. A word without numeric times
    takes the time of the word before it (the chunk start for the first)."""
    out: list[list[dict]] = [[] for _ in pieces]
    prev = offset_s
    for w in words:
        text = str(w.get("text", "")).strip()
        s, e = _num(w.get("start")), _num(w.get("end"))
        if s is None or e is None:
            s = e = prev
        else:
            s, e = s + offset_s, e + offset_s
        prev = e
        if not text:
            continue
        t = (s + e) / 2
        k = min(range(len(pieces)),
                key=lambda i: max(pieces[i]["start_s"] - t, t - pieces[i]["end_s"], 0.0))
        out[k].append({"text": text, "start": round(s, 3), "end": round(e, 3)})
    return out


def words_text(words: list[dict]) -> str:
    return " ".join(w["text"] for w in words)


def _flac(audio, start_s: float, end_s: float) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio[max(int(start_s * SR), 0):int(end_s * SR)], SR, format="FLAC")
    return buf.getvalue()


def transcribe_pieces_el(pieces: list[dict], vocals_wav: Path, client,
                         on_progress: Callable[[int, int], None]) -> list[dict | None]:
    """One result per piece, in the order given: {text, words} from Scribe, or None when ElevenLabs did not
    transcribe it (the chunk failed, or every key is out of credits). After exhaustion no more requests are made."""
    pos = {id(p): i for i, p in enumerate(pieces)}
    out: list[dict | None] = [None] * len(pieces)
    audio = load_16k(vocals_wav)
    done, exhausted = 0, False
    chunks = plan_chunks(pieces)
    n_keys = getattr(client, "status", lambda: {})().get("keys")
    for k, chunk in enumerate(chunks, 1):
        if not exhausted:
            start = max(chunk[0]["start_s"] - PAD_S, 0.0)
            try:
                words = client.transcribe(_flac(audio, start, chunk[-1]["end_s"] + PAD_S))
                for p, ws in zip(chunk, assign_words(words, chunk, start)):
                    out[pos[id(p)]] = {"text": words_text(ws), "words": ws}
                log.info("ElevenLabs chunk %d/%d done (key %s of %s)", k, len(chunks),
                         getattr(client, "key_number", "?"), n_keys or "?")
            except ElevenLabsExhausted:
                exhausted = True
            except ElevenLabsFailed as e:
                log.warning("ElevenLabs chunk %.1f-%.1f s failed: %s", start, chunk[-1]["end_s"], e)
        done += len(chunk)
        on_progress(done, len(pieces))
    return out
