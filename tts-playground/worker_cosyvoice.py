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
        self._spk: dict[tuple, str] = {}   # (clip, its mtime, transcript) -> the voice's id in the model
        self._hop: int | None = None       # tokens in the first streamed chunk, as the model starts with

    def load(self, ckpt: str, device: str) -> dict:
        import torch
        from mlops_backend.compat import ensure_deepspeed_stub, preload_cuda_libs, skip_wetext

        # free the previous model before building the new one (same-family reload)
        self._model, self._spk = None, {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ensure_deepspeed_stub()
        skip_wetext()
        preload_cuda_libs()   # else onnxruntime reads the reference clip on the CPU
        from cosyvoice.cli.cosyvoice import CosyVoice3

        local = resolve_cosyvoice(ckpt)
        if local is None:
            from mlops_backend.cosyvoice import download_model

            local = str(download_model(ckpt))
        self._model = CosyVoice3(local)  # picks cuda itself; device is informational
        self._hop = getattr(self._model.model, "token_hop_len", None)
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        return {"sample_rate": int(self._model.sample_rate), "device": device, "gpu": gpu}

    def _voice(self, ref_wav: str, ref_text: str) -> str:
        """The id of a reference voice, read from its clip once: upstream reads the clip again for every sentence."""
        from mlops_backend.prepare.cosyvoice import INSTRUCT

        key = (ref_wav, Path(ref_wav).stat().st_mtime_ns, ref_text)
        if key not in self._spk:
            spk = f"ref-{len(self._spk)}"
            self._model.add_zero_shot_spk(INSTRUCT + ref_text, ref_wav, spk)
            self._spk[key] = spk
        return self._spk[key]

    def synth(self, text: str, ref_wav: str, ref_text: str, seed: int, nfe_step: int,
              emit: Callable[[np.ndarray], None], **_opts) -> None:
        import torch

        voice = self._voice(ref_wav, ref_text)
        if self._hop is not None:
            # upstream doubles the chunk size while it streams and keeps it for the next sentence, whose first sound
            # then waits for 4 s of speech
            self._model.model.token_hop_len = self._hop
        torch.manual_seed(seed)
        for out in self._model.inference_zero_shot(text, "", "", zero_shot_spk_id=voice, stream=True,
                                                   text_frontend=False):
            emit(out["tts_speech"].squeeze(0).float().cpu().numpy())
