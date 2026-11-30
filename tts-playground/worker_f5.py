"""F5 (IndicF5) worker handler, run in the f5 backend venv.

torch, f5_tts and mlops_backend are imported inside methods so resolve_f5 stays importable in the UI venv.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable

import numpy as np

_WEIGHTS = ("model.safetensors", "model_last.pt")


def resolve_f5(ckpt: str) -> tuple[str, str] | None:
    """Local checkpoint dir -> (weights, vocab); a path that does not exist is a hub id -> None."""
    d = Path(ckpt)
    if not d.exists():
        return None
    vocab = d / "vocab.txt"
    if vocab.is_file():
        for name in _WEIGHTS:
            if (d / name).is_file():
                return str(d / name), str(vocab)
    raise ValueError(f"no F5 weights (model.safetensors or model_last.pt) with vocab.txt in {d}")


class F5Handler:
    def __init__(self) -> None:
        self._model = None
        self._vocoder = None
        self._device = "cpu"
        self._refs: dict[tuple[str, str], tuple[str, str]] = {}

    def load(self, ckpt: str, device: str) -> dict:
        import torch
        from app.core.backend_kit.hf_access import check_hf_access
        from f5_tts.infer.utils_infer import load_vocoder
        from mlops_backend.tts import (
            SAMPLE_RATE, build_model, hub_files, load_weights, pick_state_dict, read_weights,
        )

        # free the previous model before building the new one (same-family reload)
        self._model = None
        self._vocoder = None
        self._refs = {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        local = resolve_f5(ckpt)
        if local is None:
            check_hf_access(ckpt)
            weights, vocab = hub_files(ckpt)
        else:
            weights, vocab = map(Path, local)
        model = build_model(Path(vocab))
        state = read_weights(Path(weights))
        load_weights(model, pick_state_dict(state))
        del state
        self._model = model.to(device).eval()
        self._vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)
        self._device = device
        self._refs = {}
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        return {"sample_rate": SAMPLE_RATE, "device": device, "gpu": gpu}

    def synth(self, text: str, ref_wav: str, ref_text: str, seed: int, nfe_step: int,
              emit: Callable[[np.ndarray], None]) -> None:
        import torch
        from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text

        def quiet(*_a, **_k) -> None:
            return None

        key = (ref_wav, ref_text)
        if key not in self._refs:
            self._refs[key] = preprocess_ref_audio_text(ref_wav, ref_text, show_info=quiet)
        ref_audio, ref_processed = self._refs[key]
        torch.manual_seed(seed)
        audio, _sr, _spec = infer_process(
            ref_audio, ref_processed, text, self._model, self._vocoder, mel_spec_type="vocos",
            nfe_step=nfe_step, show_info=quiet, device=self._device)
        emit(np.asarray(audio, dtype=np.float32))
