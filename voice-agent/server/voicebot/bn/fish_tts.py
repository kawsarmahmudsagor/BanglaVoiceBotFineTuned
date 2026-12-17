"""Fish Audio S2 Pro (open weights, fishaudio/s2-pro) through fish-speech's own API server.

The catalog entry (engine = "fish") names the checkpoint directory (model) and the fish-speech checkout
(options.server_dir: its .venv and tools/api_server.py, branch s2-sft). FishServerClient has the interface of
tts-playground's WorkerClient, so the entry runs through the same BanglaWorkerEngine and WorkerStream as the local
models (bn_normalize, স -> শ respelling, timings, crash handling, the reference picker, Start call greeting).

load() starts the API server on 127.0.0.1:<port> in its own process group and waits for /v1/health; close() stops
it, so switching to another TTS frees its VRAM. The checkpoint is the S2 Pro weights or a platform fish-dir run's
export (voicebot.bn.runs), so a server found on the port may serve another model: a started server is recorded in a
state file (logs/tts-fish-server.json: pid, checkpoint, port). load() reuses a healthy server only when that file
names the same checkpoint and port and its pid is alive; a server recorded for another checkpoint is stopped first;
a server on the port that the file does not account for is an error (stop it by hand). close() removes the file. Each sentence is one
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
                 popen: Callable = subprocess.Popen, state_path: Path | None = None,
                 pid_alive: Callable[[int], bool] | None = None, kill: Callable[[int, int], None] | None = None):
        self.server_dir, self.checkpoint, self.log_path = Path(server_dir), str(checkpoint), Path(log_path)
        self.port, self.start_timeout_s, self.timeout_s, self.compile = int(port), start_timeout_s, timeout_s, compile
        self.url = f"http://127.0.0.1:{self.port}"
        self.gen = {"chunk_length": 200, "temperature": 0.8, "top_p": 0.8, "repetition_penalty": 1.1,
                    "max_new_tokens": 1024, **(gen or {})}
        self._open, self._popen = opener, popen
        self.state_path = Path(state_path) if state_path is not None else self.log_path.with_suffix(".json")
        self._pid_alive = pid_alive or _pid_alive
        self._kill = kill or _kill_group
        self.sample_rate: int | None = None
        self._proc = None
        self._adopted: int | None = None   # pid of a server started earlier for this checkpoint (state file)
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
        if self._adopted is not None:
            return self._pid_alive(self._adopted)
        return self._proc is not None and self._proc.poll() is None

    # ---------- state file ----------

    def _read_state(self) -> dict | None:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and isinstance(data.get("pid"), int) else None

    def _write_state(self, pid: int) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        tmp.write_text(json.dumps({"pid": pid, "checkpoint": self.checkpoint, "port": self.port}), encoding="utf-8")
        tmp.replace(self.state_path)

    def _drop_state(self, pid: int | None) -> None:
        """Remove the state file if it records pid (another client may have replaced it since)."""
        state = self._read_state()
        if state is None or pid is None or state.get("pid") == pid:
            try:
                self.state_path.unlink()
            except OSError:
                pass

    def _stop_pid(self, pid: int) -> None:
        """Stop a server this agent started earlier (its own process group): SIGTERM, then SIGKILL after 15 s."""
        for sig, wait_s in ((signal.SIGTERM, 15.0), (getattr(signal, "SIGKILL", signal.SIGTERM), 5.0)):
            try:
                self._kill(pid, sig)
            except OSError:
                pass
            deadline = time.monotonic() + wait_s
            while self._pid_alive(pid):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.5)
            else:
                return
        raise WorkerError(f"could not stop the old fish-speech server (pid {pid}); stop it by hand")

    def _take_over_port(self) -> bool:
        """Apply the server-reuse rule. True: a healthy server for this checkpoint was adopted."""
        state = self._read_state()
        own = state is not None and self._pid_alive(state["pid"])
        if self._healthy():
            if own and state.get("checkpoint") == self.checkpoint and int(state.get("port", -1)) == self.port:
                log.info("using the fish-speech server for %s already running at %s (pid %s)", self.checkpoint,
                         self.url, state["pid"])
                self._adopted = state["pid"]
                return True
            if not own:
                raise WorkerError(f"port {self.port} is in use by another fish server; stop it")
        if own:   # a server started earlier for another checkpoint (or one that stopped answering)
            log.info("stopping the fish-speech server for %s (pid %s)", state.get("checkpoint"), state["pid"])
            self._stop_pid(state["pid"])
            self._drop_state(state["pid"])
            if self._healthy():
                raise WorkerError(f"port {self.port} is in use by another fish server; stop it")
        elif state is not None:   # stale: its server is gone
            self._drop_state(state["pid"])
        return False

    def load(self, ckpt: str = "", device: str = "") -> dict:
        if self.alive():
            self.sample_rate = SAMPLE_RATE
            return {"ev": "loaded", "sample_rate": SAMPLE_RATE}
        if not self._take_over_port():
            if not (self.server_dir / "tools" / "api_server.py").is_file():
                raise WorkerError(f"fish-speech not found at {self.server_dir} (options.server_dir)")
            if not Path(self.checkpoint, "codec.pth").is_file():
                raise WorkerError(f"S2 Pro checkpoint not found at {self.checkpoint} (no codec.pth)")
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = open(self.log_path, "ab")
            try:
                self._proc = self._popen(self.command(), cwd=str(self.server_dir), stdout=log_file,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            finally:
                log_file.close()
            self._write_state(self._proc.pid)
            deadline = time.monotonic() + self.start_timeout_s
            while not self._healthy():
                if self._proc.poll() is not None:
                    self._drop_state(self._proc.pid)
                    raise WorkerError(f"the fish-speech server exited during startup (code {self._proc.returncode})"
                                      f"; see {self.log_path}")
                if time.monotonic() > deadline:
                    self.close()
                    raise WorkerError(f"the fish-speech server did not answer within {self.start_timeout_s:g} s; "
                                      f"see {self.log_path}")
                time.sleep(1.0)
        self.sample_rate = SAMPLE_RATE
        return {"ev": "loaded", "sample_rate": SAMPLE_RATE}

    def close(self) -> None:
        proc, self._proc, adopted, self._adopted = self._proc, None, self._adopted, None
        if adopted is not None:
            try:
                self._stop_pid(adopted)
            except WorkerError as exc:
                log.warning("%s", exc)
            finally:
                self._drop_state(adopted)
            return
        if proc is None:
            return
        self._drop_state(proc.pid)
        if proc.poll() is not None:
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


def _pid_alive(pid: int) -> bool:
    """True while pid runs (a zombie child of this process is reaped and counts as gone). Linux only: elsewhere no
    recorded server is ever treated as running."""
    if os.name != "posix":
        return False
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
        if done == pid:
            return False
    except ChildProcessError:
        pass   # not our child: started by an earlier voice agent process
    except OSError:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:   # a reused pid is not our server
        return b"api_server.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return True


def _kill_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)   # started with start_new_session: its group id is its pid
    except AttributeError:
        os.kill(pid, sig)


def make_fish_stream(entry, settings, *, client: FishServerClient | None = None):
    """The WorkerStream for an engine = "fish" entry (voicebot.tts.make_tts): the S2 Pro catalog entry or a fish-dir
    run (model = the run's export dir, with its own config.json, model.pth and codec.pth)."""
    from voicebot.bn.tts_worker import LOGS, make_worker_stream

    opts = entry.options or {}
    if client is None:
        gen = {k: opts[k] for k in ("chunk_length", "temperature", "top_p", "repetition_penalty", "max_new_tokens")
               if k in opts}
        client = FishServerClient(opts.get("server_dir", "/srv/mlops/models/fish-speech"), entry.model,
                                  LOGS / "tts-fish-server.log", port=int(opts.get("port", DEFAULT_PORT)),
                                  compile=bool(opts.get("compile", False)), gen=gen,
                                  state_path=LOGS / "tts-fish-server.json")
    return make_worker_stream(entry, settings, spawn=lambda family: client)
