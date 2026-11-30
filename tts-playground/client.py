"""UI-side client for a TTS worker process (see worker.py for the other end)."""
from __future__ import annotations

import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import Iterator

from protocol import ProtocolError, read_frame, write_json

TTS_SYNTH_TIMEOUT_S = float(os.environ.get("TTS_SYNTH_TIMEOUT_S", "120"))
TTS_LOAD_TIMEOUT_S = float(os.environ.get("TTS_LOAD_TIMEOUT_S", "1800"))
_HERE = Path(__file__).resolve().parent
_EOF = object()


class WorkerError(Exception):
    pass


def worker_command(family: str, repo: Path) -> list[str]:
    return ["uv", "run", "--frozen", "--project", str(repo / "backend/workers/backends" / family),
            "python", str(repo / "tts-playground/worker.py"), family]


class WorkerClient:
    def __init__(self, cmd: list[str], log_path: Path, timeout_s: float = TTS_SYNTH_TIMEOUT_S,
                 load_timeout_s: float | None = None):
        self.cmd, self.log_path, self.timeout_s = cmd, Path(log_path), timeout_s
        self.load_timeout_s = TTS_LOAD_TIMEOUT_S if load_timeout_s is None else load_timeout_s
        self.sample_rate: int | None = None
        self._frames: queue.Queue = queue.Queue()
        self._proc: subprocess.Popen | None = None

    def _start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "ab") as log:
            self._proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=log, cwd=_HERE)
        threading.Thread(target=self._read, args=(self._proc.stdout, self._frames),
                         daemon=True).start()

    @staticmethod
    def _read(stdout, frames: queue.Queue) -> None:
        try:
            while (frame := read_frame(stdout)) is not None:
                frames.put(frame)
        except (ProtocolError, ValueError, OSError):
            pass
        frames.put(_EOF)

    def _stderr_tail(self) -> str:
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(lines[-20:])

    def _died(self, what: str) -> WorkerError:
        if self._proc is not None:
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        return WorkerError(f"{what}\n{self._stderr_tail()}".rstrip())

    def _send(self, msg: dict) -> None:
        try:
            write_json(self._proc.stdin, msg)
        except (OSError, ValueError) as exc:
            raise self._died(f"worker not accepting requests: {exc}") from exc

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def load(self, ckpt: str, device: str = "cuda") -> dict:
        if not self.alive():
            self._frames = queue.Queue()
            self._start()
        self._send({"op": "load", "ckpt": ckpt, "device": device})
        try:
            frame = self._frames.get(timeout=self.load_timeout_s)
        except queue.Empty:
            self._proc.kill()
            self._proc.wait()
            raise WorkerError(f"no answer to load for {self.load_timeout_s:g} s; worker killed") from None
        if frame is _EOF:
            raise self._died("worker exited during load")
        kind, msg = frame
        if kind != "J" or msg.get("ev") != "loaded":
            detail = msg.get("message") if kind == "J" else "unexpected audio frame"
            raise WorkerError(f"load failed: {detail}")
        self.sample_rate = int(msg["sample_rate"])
        return msg

    def synth(self, req: dict) -> Iterator[tuple[str, dict | bytes]]:
        if not self.alive():
            raise WorkerError("worker is not running")
        self._send(req)
        finished = False
        try:
            while True:
                frame = self._next_frame()
                if frame[0] == "J":
                    finished = True
                yield frame
                if finished:
                    return
        finally:
            if not finished and self.alive():
                # abandoned early: drain to this request's final frame so the next synth is clean
                try:
                    while self._next_frame()[0] != "J":
                        pass
                except WorkerError:
                    pass

    def _next_frame(self) -> tuple[str, dict | bytes]:
        try:
            frame = self._frames.get(timeout=self.timeout_s)
        except queue.Empty:
            self._proc.kill()
            self._proc.wait()
            raise WorkerError(f"no audio for {self.timeout_s:g} s; worker killed") from None
        if frame is _EOF:
            raise self._died("worker exited during synthesis")
        return frame

    def close(self) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            write_json(proc.stdin, {"op": "quit"})
            proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
