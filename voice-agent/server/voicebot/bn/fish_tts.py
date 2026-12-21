"""Fish Audio S2 Pro (open weights, fishaudio/s2-pro) through fish-speech's own API server.

The catalog entry (engine = "fish") names the checkpoint directory (model) and the fish-speech checkout
(options.server_dir: its .venv and tools/api_server.py, branch s2-sft). FishServerClient has the interface of
tts-playground's WorkerClient, so the entry runs through the same BanglaWorkerEngine and WorkerStream as the local
models (bn_normalize, স -> শ respelling, timings, crash handling, the reference picker, Start call greeting).

load() starts the API server on 127.0.0.1:<port> in its own process group (unless one already answers there) and
waits for /v1/health; close() stops it, so switching to another TTS frees its VRAM. Each sentence is one
POST /v1/tts with the reference clip inline (use_memory_cache keeps its encoded tokens on the server) and
streaming on: the server sends raw 16-bit mono PCM at the codec's 44.1 kHz. Stdlib only."""
from __future__ import annotations

import base64
import json
import logging
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

from voicebot.bn.playground import WorkerError

log = logging.getLogger(__name__)

DEFAULT_PORT = 8097
SAMPLE_RATE = 44100          # fish-speech modded_dac_vq codec
CHUNK_BYTES = 4096
WAV_HEADER = 44


class FishServerClient:
    """WorkerClient look-alike over a fish-speech API server it starts and stops itself."""

    def __init__(self, server_dir: str, checkpoint: str, log_path: Path, *, port: int = DEFAULT_PORT,
                 start_timeout_s: float = 900.0, timeout_s: float = 120.0, compile: bool = False,
                 gen: dict | None = None, opener: Callable = urllib.request.urlopen,
                 popen: Callable = subprocess.Popen):
        self.server_dir, self.checkpoint, self.log_path = Path(server_dir), str(checkpoint), Path(log_path)
        self.port, self.start_timeout_s, self.timeout_s, self.compile = int(port), start_timeout_s, timeout_s, compile
        self.url = f"http://127.0.0.1:{self.port}"
        self.gen = {"chunk_length": 200, "temperature": 0.8, "top_p": 0.8, "repetition_penalty": 1.1,
                    "max_new_tokens": 1024, **(gen or {})}
        self._open, self._popen = opener, popen
        self.sample_rate: int | None = None
        self._proc = None
        self._external = False   # a server that was already running: used, never stopped
        self._ref_cache: dict[str, str] = {}
        self._lock = threading.Lock()

    # ---------- process ----------

    def command(self) -> list[str]:
        cmd = [str(self.server_dir / ".venv" / "bin" / "python"), "tools/api_server.py",
               "--listen", f"127.0.0.1:{self.port}", "--llama-checkpoint-path", self.checkpoint,
               "--decoder-checkpoint-path", str(Path(self.checkpoint) / "codec.pth")]
        return cmd + (["--compile"] if self.compile else [])

    def _healthy(self) -> bool:
        try:
            with self._open(urllib.request.Request(self.url + "/v1/health"), timeout=2) as resp:
                return resp.status == 200
        except Exception:  # noqa: BLE001 - refused, timed out, not up yet
            return False

    def alive(self) -> bool:
        if self._external:
            return True
        return self._proc is not None and self._proc.poll() is None

    def load(self, ckpt: str = "", device: str = "") -> dict:
        if self.alive():
            self.sample_rate = SAMPLE_RATE
            return {"ev": "loaded", "sample_rate": SAMPLE_RATE}
        if self._healthy():
            log.info("using the fish-speech server already running at %s", self.url)
            self._external = True
        else:
            if not (self.server_dir / "tools" / "api_server.py").is_file():
                raise WorkerError(f"fish-speech not found at {self.server_dir} (options.server_dir)")
            if not Path(self.checkpoint, "codec.pth").is_file():
                raise WorkerError(f"S2 Pro checkpoint not found at {self.checkpoint} (no codec.pth)")
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_start = self.log_path.stat().st_size if self.log_path.exists() else 0
            log_file = open(self.log_path, "ab")
            try:
                self._proc = self._popen(self.command(), cwd=str(self.server_dir), stdout=log_file,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            finally:
                log_file.close()
            deadline = time.monotonic() + self.start_timeout_s
            while not self._healthy():
                if self._proc.poll() is not None:
                    raise WorkerError(f"the fish-speech server exited during startup (code {self._proc.returncode})"
                                      f"; see {self.log_path}")
                if self._ran_out_of_memory(log_start):
                    self.close()
                    raise WorkerError(f"the fish-speech server ran out of GPU memory while starting; see {self.log_path}")
                if time.monotonic() > deadline:
                    self.close()
                    raise WorkerError(f"the fish-speech server did not answer within {self.start_timeout_s:g} s; "
                                      f"see {self.log_path}")
                time.sleep(1.0)
        self.sample_rate = SAMPLE_RATE
        return {"ev": "loaded", "sample_rate": SAMPLE_RATE}

    def _ran_out_of_memory(self, log_start: int) -> bool:
        """Whether this start's server log reports a CUDA OOM: its model worker thread then dies while the process
        stays up and never answers /v1/health."""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(log_start if f.tell() >= log_start else 0)   # a log truncated meanwhile: read it all
                tail = f.read()
        except OSError:
            return False
        # Fatal only with a traceback: torch's autotuning can log a recoverable "out of memory" and go on.
        return b"Traceback" in tail and (b"OutOfMemoryError" in tail or b"CUDA out of memory" in tail)

    def close(self) -> None:
        proc, self._proc, self._external = self._proc, None, False
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (OSError, AttributeError):
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (OSError, AttributeError):
                proc.kill()
            proc.wait()

    # ---------- synthesis ----------

    def _ref_b64(self, wav: str) -> str:
        with self._lock:
            hit = self._ref_cache.get(wav)
        if hit is None:
            hit = base64.b64encode(Path(wav).read_bytes()).decode("ascii")
            with self._lock:
                self._ref_cache[wav] = hit
        return hit

    def body(self, req: dict) -> dict:
        body = {"text": req["text"], "format": "wav", "streaming": True, "normalize": False,
                "use_memory_cache": "on", **self.gen}
        if req.get("seed") is not None:
            body["seed"] = int(req["seed"])
        ref_wav, ref_text = req.get("ref_wav") or "", (req.get("ref_text") or "").strip()
        if ref_wav:
            body["references"] = [{"audio": self._ref_b64(ref_wav), "text": ref_text}]
        return body

    def synth(self, req: dict) -> Iterator[tuple[str, dict | bytes]]:
        if not self.alive():
            raise WorkerError("the fish-speech server is not running")
        start = time.perf_counter()
        try:
            body = json.dumps(self.body(req), ensure_ascii=False).encode("utf-8")
            request = urllib.request.Request(self.url + "/v1/tts", data=body, method="POST",
                                             headers={"Content-Type": "application/json"})
            resp = self._open(request, timeout=self.timeout_s)
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:300].decode("utf-8", errors="replace")
            yield "J", {"ev": "error", "message": f"fish-speech HTTP {exc.code}: {detail}"}
            return
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if not self.alive():
                raise WorkerError(f"the fish-speech server died: {exc}") from None
            yield "J", {"ev": "error", "message": f"fish-speech request failed: {exc}"}
            return
        total, carry, head = 0, b"", b""
        try:
            with resp:
                while True:
                    chunk = resp.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    if total == 0 and len(head) < WAV_HEADER:   # a WAV header first (fish-speech normally drops it)
                        head += chunk
                        if len(head) < 4 or (head[:4] == b"RIFF" and len(head) < WAV_HEADER):
                            continue
                        chunk, head = (head[WAV_HEADER:] if head[:4] == b"RIFF" else head), b"\xff" * WAV_HEADER
                    chunk, carry = carry + chunk, b""
                    if len(chunk) % 2:
                        chunk, carry = chunk[:-1], chunk[-1:]
                    if chunk:
                        total += len(chunk)
                        yield "A", chunk
        except OSError as exc:
            yield "J", {"ev": "error", "message": f"fish-speech stream failed: {exc}"}
            return
        if total == 0:
            yield "J", {"ev": "error", "message": "fish-speech returned no audio"}
            return
        yield "J", {"ev": "done", "synth_s": time.perf_counter() - start, "audio_s": total / 2 / SAMPLE_RATE}


def make_fish_stream(entry, settings, *, client: FishServerClient | None = None):
    """The WorkerStream for an engine = "fish" catalog entry (voicebot.tts.make_tts)."""
    from voicebot.bn.tts_worker import LOGS, make_worker_stream

    opts = entry.options or {}
    if client is None:
        gen = {k: opts[k] for k in ("chunk_length", "temperature", "top_p", "repetition_penalty", "max_new_tokens")
               if k in opts}
        client = FishServerClient(opts.get("server_dir", "/srv/mlops/models/fish-speech"), entry.model,
                                  LOGS / "tts-fish-server.log", port=int(opts.get("port", DEFAULT_PORT)),
                                  compile=bool(opts.get("compile", False)), gen=gen)
    return make_worker_stream(entry, settings, spawn=lambda family: client)
