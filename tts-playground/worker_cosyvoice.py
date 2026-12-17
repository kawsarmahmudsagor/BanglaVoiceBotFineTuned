"""CosyVoice3 worker handler, run in the cosyvoice backend venv.

torch, cosyvoice and mlops_backend are imported inside methods so resolve_cosyvoice stays importable in the UI venv.
Inference needs only the deepspeed stub (cosyvoice's train_utils import chain); use_offline_features is for the
training dataloader and is not called here.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable

import numpy as np


def resolve_cosyvoice(ckpt: str) -> str | None:
    """Local complete model dir -> the dir; a path that does not exist is a hub id -> None."""
    d = Path(ckpt)
    if not d.exists():
        return None
    if (d / "cosyvoice3.yaml").is_file():
        return str(d)
    raise ValueError(f"not a complete CosyVoice model dir (no cosyvoice3.yaml): {d}")


class CosyVoiceHandler:
    def __init__(self) -> None:
        self._model = None

    def load(self, ckpt: str, device: str) -> dict:
        import torch
        from mlops_backend.compat import ensure_deepspeed_stub

        # free the previous model before building the new one (same-family reload)
        self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ensure_deepspeed_stub()
        from cosyvoice.cli.cosyvoice import CosyVoice3

        local = resolve_cosyvoice(ckpt)
        if local is None:
            from mlops_backend.cosyvoice import download_model

            local = str(download_model(ckpt))
        self._model = CosyVoice3(local)  # picks cuda itself; device is informational
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        return {"sample_rate": int(self._model.sample_rate), "device": device, "gpu": gpu}

    def synth(self, text: str, ref_wav: str, ref_text: str, seed: int, nfe_step: int,
              emit: Callable[[np.ndarray], None], **_opts) -> None:
        import torch
        from mlops_backend.prepare.cosyvoice import INSTRUCT

        torch.manual_seed(seed)
        for out in self._model.inference_zero_shot(text, INSTRUCT + ref_text, ref_wav,
                                                   stream=True, text_frontend=False):
            emit(out["tts_speech"].squeeze(0).float().cpu().numpy())
