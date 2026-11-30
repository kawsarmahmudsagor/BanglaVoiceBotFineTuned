"""Fake worker for tests: python tests/fake_worker.py [--crash-on T] [--hang-on T] [--fail-on T]."""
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
                 hang_on: str | None = None):
        self.fail_on, self.crash_on, self.hang_on = fail_on, crash_on, hang_on

    def load(self, ckpt: str, device: str) -> dict:
        return {"sample_rate": SAMPLE_RATE, "device": device, "gpu": "fake"}

    def synth(self, text, ref_wav, ref_text, seed, nfe_step, emit) -> None:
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
    a = ap.parse_args()
    out = sys.stdout.buffer
    sys.stdout = sys.stderr
    serve(FakeHandler(a.fail_on, a.crash_on, a.hang_on), sys.stdin.buffer, out)


if __name__ == "__main__":
    main()
