"""Minimal Ollama client (local daemon or ollama.com cloud) with retry/backoff and a circuit breaker."""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import httpx
from urllib.parse import urlsplit

PUNCT_SYSTEM = (
    "You add punctuation to Bangla transcripts of speech. Return the same words in the same order. "
    "Only add or change punctuation marks (। ? , ! and quotes). Do not fix spelling, do not translate, "
    "do not add or remove words. "
    "The text may contain the mark ‖ where the speaker paused. Put a sentence end (। ? !) only directly "
    "before a ‖. Where there is no ‖ the speaker did not stop: use a comma or no mark. "
    "Never write ... or …. Keep every ‖ where it is. Output only the text."
)

TRANSLIT_SYSTEM = (
    "You edit Bangla transcripts of speech. Some English words are written in Latin letters. Write each of "
    "them in Bangla script, the way a Bangla speaker says it (Facebook -> ফেসবুক, Marketing -> মার্কেটিং, "
    "Course-এ -> কোর্সে). Do not translate them. Keep every Bangla word, every punctuation mark and the word "
    "order exactly as they are. Each input line is one piece: return the same number of lines, in the same "
    "order. Output only the text."
)

UNLOAD_TIMEOUT_S = 5.0

log = logging.getLogger(__name__)

BACKOFF = (1, 2, 4)
BREAKER_THRESHOLD = 3      # consecutive LlmUnavailable calls that open the circuit
BREAKER_COOLDOWN_S = 60.0  # while open, chat() fails at once without a network call


class LlmUnavailable(RuntimeError):
    pass


def is_local_host(host: str) -> bool:
    """True when the Ollama host is this machine."""
    name = urlsplit(host if "://" in host else f"http://{host}").hostname or ""
    return name in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or name.startswith("127.")


class OllamaClient:
    def __init__(self, host: str, model: str, api_key: str | None,
                 transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep, timeout: float = 120.0,
                 clock: Callable[[], float] = time.monotonic):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model = model
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()  # chat() is called from the pool threads and the GPU thread
        self._failures = 0
        self._open_until = 0.0
        self._http = httpx.Client(base_url=host.rstrip("/"), headers=headers, transport=transport, timeout=timeout)
        # False when Ollama runs on another machine (e.g. the RTX 5090 VM) or in Ollama cloud: then it shares
        # no VRAM with this PC's torch models, and the runner neither frees the GPU for it nor unloads it.
        self.local = is_local_host(host) and not model.endswith("-cloud")

    def show(self) -> bool:
        try:
            return self._http.post("/api/show", json={"model": self.model}).status_code == 200
        except httpx.HTTPError:
            return False

    def unload(self) -> None:
        """Ask a local Ollama to drop the model from VRAM now (keep_alive 0), so a torch/CT2 model can load next.
        Cloud models (`*-cloud`) run remotely and are skipped. Errors are logged and ignored."""
        if self.model.endswith("-cloud"):
            return
        try:
            r = self._http.post("/api/generate", json={"model": self.model, "keep_alive": 0},
                                timeout=UNLOAD_TIMEOUT_S)
            if r.status_code != 200:
                log.warning("ollama unload of %s: HTTP %s", self.model, r.status_code)
        except httpx.HTTPError as exc:
            log.warning("ollama unload of %s failed: %r", self.model, exc)

    def chat(self, system: str, user: str) -> str:
        """After BREAKER_THRESHOLD consecutive failures the circuit opens: for BREAKER_COOLDOWN_S every call
        raises LlmUnavailable at once, so a whole video falls back to no_punct / pending_llm quickly. After the
        cooldown one call probes again; a failure reopens the circuit, a success closes it."""
        with self._lock:
            if self._clock() < self._open_until:
                raise LlmUnavailable("circuit open: LLM failed repeatedly, retrying later")
        try:
            out = self._chat(system, user)
        except LlmUnavailable:
            with self._lock:
                self._failures += 1
                if self._failures >= BREAKER_THRESHOLD:
                    self._open_until = self._clock() + BREAKER_COOLDOWN_S
            raise
        with self._lock:
            self._failures, self._open_until = 0, 0.0
        return out

    def _chat(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,  # gemma4 would otherwise think for up to 32k tokens per call
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        last = "no response"
        for attempt in range(len(BACKOFF) + 1):
            if attempt:
                self._sleep(BACKOFF[attempt - 1])
            try:
                r = self._http.post("/api/chat", json=payload)
            except httpx.TransportError as exc:
                last = f"transport error: {exc!r}"
                continue
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                continue
            if r.status_code != 200:
                raise LlmUnavailable(f"HTTP {r.status_code}")
            try:
                return r.json()["message"]["content"].strip()
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise LlmUnavailable(f"malformed response: {exc!r}") from exc
        raise LlmUnavailable(last)
