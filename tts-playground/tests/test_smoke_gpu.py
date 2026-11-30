"""Needs the backend venvs and a GPU (VM only): TTS_SMOKE_REF=<wav> with a .txt transcript beside it."""
import os
from pathlib import Path

import numpy as np
import pytest

from client import WorkerClient, worker_command

REPO = Path(__file__).resolve().parents[2]
REF = os.environ.get("TTS_SMOKE_REF")

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not REF, reason="TTS_SMOKE_REF not set")]


def _speak(family: str, ckpt: str, tmp_path, text: str, frames: list | None = None,
           builtin: bool = False) -> float:
    client = WorkerClient(worker_command(family, REPO), tmp_path / "w.log")
    try:
        info = client.load(ckpt)
        ref = Path(REF)
        req = {"op": "synth", "id": 1, "text": text, "ref_wav": "" if builtin else str(ref),
               "ref_text": "" if builtin else ref.with_suffix(".txt").read_text(encoding="utf-8").strip(),
               "seed": 0, "nfe_step": 32}
        pcm, done = [], None
        for kind, payload in client.synth(req):
            if kind == "A":
                pcm.append(np.frombuffer(payload, dtype="<i2"))
                if frames is not None:
                    frames.append(len(payload))
            else:
                done = payload
        assert done and done.get("ev") == "done", done
        return sum(len(p) for p in pcm) / info["sample_rate"]
    finally:
        client.close()


def test_f5_base_speaks(tmp_path):
    assert _speak("f5", "ai4bharat/IndicF5", tmp_path, "আমি বাংলায় কথা বলতে পারি।") > 0.5


def test_cosyvoice_base_streams(tmp_path):
    frames: list[int] = []
    secs = _speak("cosyvoice", "kawshikbuet17/bengali-cosyvoice3-tts", tmp_path,
                  "আমি বাংলায় কথা বলতে পারি, এবং আজ আবহাওয়া খুব সুন্দর।", frames)
    assert len(frames) >= 2, frames
    assert secs > 0.5


def test_chatterbox_base_speaks(tmp_path):
    assert _speak("chatterbox", "BosonLab/chatterbox-bangla", tmp_path, "আমি বাংলায় কথা বলতে পারি।") > 0.5


def test_chatterbox_builtin_voice(tmp_path):
    assert _speak("chatterbox", "BosonLab/chatterbox-bangla", tmp_path, "আমি বাংলায় কথা বলতে পারি।",
                  builtin=True) > 0.5
