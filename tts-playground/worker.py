"""Worker entry point, run inside a backend venv (f5 / cosyvoice / chatterbox).

Top-level imports stay stdlib + numpy + protocol so the module imports in the UI venv too;
model code is imported lazily in main(). stdout carries only frames.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from typing import BinaryIO, Callable, Protocol

import numpy as np

from protocol import float_to_pcm16, read_frame, write_audio, write_json

FAMILIES = ("f5", "cosyvoice", "chatterbox")


class Handler(Protocol):
    def load(self, ckpt: str, device: str) -> dict:
        """Return {"sample_rate": int, "device": str, "gpu": str}."""

    def synth(self, text: str, ref_wav: str, ref_text: str, seed: int, nfe_step: int,
              emit: Callable[[np.ndarray], None], **opts) -> None:
        """Call emit(float audio) any number of times. opts: "fast" (F5 only) when the request has it."""


def serve(handler: Handler, inp: BinaryIO, out: BinaryIO) -> None:
    sample_rate = 0
    while True:
        frame = read_frame(inp)
        if frame is None:
            return
        kind, msg = frame
        if kind != "J":
            continue
        op = msg.get("op")
        if op == "quit":
            return
        msg_id = msg.get("id")
        try:
            if op == "load":
                t0 = time.perf_counter()
                info = handler.load(msg["ckpt"], msg["device"])
                sample_rate = int(info["sample_rate"])
                write_json(out, {"ev": "loaded", "sample_rate": sample_rate,
                                 "load_s": time.perf_counter() - t0,
                                 "device": info.get("device", ""), "gpu": info.get("gpu", "")})
            elif op == "synth":
                samples = 0

                def emit(audio: np.ndarray) -> None:
                    nonlocal samples
                    audio = np.asarray(audio)
                    samples += audio.size
                    write_audio(out, float_to_pcm16(audio))

                t0 = time.perf_counter()
                opts = {"fast": bool(msg["fast"])} if "fast" in msg else {}
                handler.synth(msg["text"], msg["ref_wav"], msg["ref_text"], int(msg["seed"]),
                              int(msg["nfe_step"]), emit, **opts)
                write_json(out, {"ev": "done", "id": msg_id, "synth_s": time.perf_counter() - t0,
                                 "audio_s": samples / sample_rate if sample_rate else 0.0})
            else:
                raise ValueError(f"unknown op {op!r}")
        except Exception as exc:  # the loop must survive a bad request
            write_json(out, {"ev": "error", "id": msg_id, "message": str(exc) or type(exc).__name__,
                             "trace": traceback.format_exc()})


def main(argv: list[str]) -> None:
    family = argv[0] if argv else ""
    if family not in FAMILIES:
        raise SystemExit(f"usage: worker.py {'|'.join(FAMILIES)}")
    # Keep a private dup of the real stdout for frames, then point fd 1 at stderr so native code that
    # writes to fd 1 cannot corrupt the frame stream.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    if family == "f5":
        from worker_f5 import F5Handler as handler_cls
    elif family == "cosyvoice":
        from worker_cosyvoice import CosyVoiceHandler as handler_cls
    else:
        from worker_chatterbox import ChatterboxHandler as handler_cls
    serve(handler_cls(), sys.stdin.buffer, out)


if __name__ == "__main__":
    main(sys.argv[1:])
