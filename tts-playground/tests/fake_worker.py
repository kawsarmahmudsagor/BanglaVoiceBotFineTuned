"""Fake worker for tests: python tests/fake_worker.py [--crash-on T] [--hang-on T] [--fail-on T] [--hang-on-load]."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

SAMPLE_RATE = 16000


class FakeHandler:
    def __init__(self, fail_on: str | None = None, crash_on: str | None = None,
                 hang_on: str | None = None, hang_on_load: bool = False):
        self.fail_on, self.crash_on, self.hang_on = fail_on, crash_on, hang_on
        self.hang_on_load = hang_on_load

    def load(self, ckpt: str, device: str) -> dict:
        if self.hang_on_load:
            time.sleep(3600)
        return {"sample_rate": SAMPLE_RATE, "device": device, "gpu": "fake"}

    def synth(self, text, ref_wav, ref_text, seed, nfe_step, emit, **opts) -> None:
        self.last_opts = opts
        if self.fail_on and self.fail_on in text:
            raise ValueError(f"fail on {text}")
        if self.crash_on and self.crash_on in text:
            os._exit(3)
        if self.hang_on and self.hang_on in text:
            time.sleep(3600)
        n = int(0.1 * SAMPLE_RATE)
        chunk = (0.1 * np.sin(2 * np.pi * 440 * np.arange(n) / SAMPLE_RATE)).astype(np.float32)
        for _ in range(3):
            emit(chunk)


def main() -> None:
    from worker import serve

    ap = argparse.ArgumentParser()
    ap.add_argument("--crash-on")
    ap.add_argument("--hang-on")
    ap.add_argument("--fail-on")
    ap.add_argument("--hang-on-load", action="store_true")
    a = ap.parse_args()
    out = sys.stdout.buffer
    sys.stdout = sys.stderr
    serve(FakeHandler(a.fail_on, a.crash_on, a.hang_on, a.hang_on_load), sys.stdin.buffer, out)


if __name__ == "__main__":
    main()
