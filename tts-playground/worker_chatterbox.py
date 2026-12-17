"""Chatterbox worker handler (BosonLab/chatterbox-bangla), run in the chatterbox venv (backend/workers/backends/chatterbox).

The model code is BosonLab's copy of gokhaneraslan/chatterbox-finetuning as shipped in their demo Space; its T3 is
built with the 2,530-token Bangla vocabulary, so the model card's patch is not needed. It is downloaded at a pinned
Space revision and imported from there. torch and that code are imported inside functions, so this module imports in
the UI venv too (tests).

Chatterbox clones a voice from the reference audio alone (ref_text is ignored); an empty ref_wav speaks with the
checkpoint's built-in voice (conds.pt), and a ref_wav ending in .pt is one of a run's built-in voices
(voices/<speaker>.pt: saved Conditionals, loaded as they are). It does not stream: one chunk per sentence.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Callable

import numpy as np

BASE_REPO = "BosonLab/chatterbox-bangla"
BASE_REVISION = "025a56f71bef7fddc9ee878c9e9557d2ca559499"
CODE_SPACE = "BosonLab/chatterbox-bangla"
CODE_REVISION = "c684caa312ca154ecbfdf8262e97b1a8ae21e2d9"
WEIGHTS = ("t3_cfg.safetensors", "s3gen.safetensors", "ve.safetensors", "tokenizer.json")
BUILTIN_VOICE = "conds.pt"
# generate() defaults of the demo Space (ChatterboxTTS.generate)
EXAGGERATION, CFG_WEIGHT, TEMPERATURE = 0.5, 0.5, 0.8


def resolve_chatterbox(ckpt: str) -> str | None:
    """Local complete checkpoint dir -> the dir; a path that does not exist is a hub id -> None."""
    d = Path(ckpt)
    if not d.exists():
        return None
    missing = [f for f in WEIGHTS if not (d / f).is_file()]
    if missing:
        raise ValueError(f"not a complete Chatterbox checkpoint dir (missing {', '.join(missing)}): {d}")
    return str(d)


def code_dir() -> Path:
    """BosonLab's chatterbox-finetuning copy (Python files only), downloaded once into the HF cache."""
    from huggingface_hub import snapshot_download

    root = snapshot_download(CODE_SPACE, repo_type="space", revision=CODE_REVISION,
                             allow_patterns=["chatterbox-finetuning/src/**/*.py"])
    return Path(root) / "chatterbox-finetuning"


def _tts_class():
    d = str(code_dir())
    if d not in sys.path:
        sys.path.insert(0, d)
    from src.chatterbox_.tts import ChatterboxTTS

    return ChatterboxTTS


def _download(ckpt: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(ckpt, revision=BASE_REVISION if ckpt == BASE_REPO else None,
                             allow_patterns=[*WEIGHTS, BUILTIN_VOICE])


def _free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _gpu_name() -> str:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _seed(seed: int) -> None:
    import torch

    torch.manual_seed(seed)


def _load_conds(path: str, device: str):
    """A saved voice (Conditionals.save in mlops_backend.voices) on `device`."""
    _tts_class()  # puts BosonLab's code on sys.path
    from src.chatterbox_.tts import Conditionals

    return Conditionals.load(path, map_location=device).to(device)


class ChatterboxHandler:
    def __init__(self, tts_class=None, text_fn: Callable[[str], str] | None = None,
                 conds_loader: Callable[[str, str], object] | None = None) -> None:
        self._tts_class = tts_class  # tests inject a fake; None: BosonLab's ChatterboxTTS
        self._conds_loader = conds_loader or _load_conds
        self._voices: dict[str, object] = {}  # .pt voice path -> its loaded Conditionals
        self._device = "cpu"
        self._text_fn = text_fn  # None: the training text normalisation, imported on first synth
        self._model = None
        self._builtin = None  # the checkpoint's conds.pt conditionals, or None
        self._cond_ref: str | None = None  # ref_wav the model's current conditionals were computed from

    def load(self, ckpt: str, device: str) -> dict:
        # free the previous model before building the new one (same-family reload)
        self._model = self._builtin = self._cond_ref = None
        self._voices = {}
        _free_gpu()
        local = resolve_chatterbox(ckpt) or _download(ckpt)
        cls = self._tts_class or _tts_class()
        self._model = cls.from_local(local, device=device)
        self._builtin = self._model.conds
        self._device = device
        return {"sample_rate": int(self._model.sr), "device": device, "gpu": _gpu_name()}

    def synth(self, text: str, ref_wav: str, ref_text: str, seed: int, nfe_step: int,
              emit: Callable[[np.ndarray], None], **_opts) -> None:
        model = self._model
        if ref_wav.endswith(".pt"):  # a run's built-in voice: saved Conditionals, no clip to encode
            if ref_wav not in self._voices:
                self._voices[ref_wav] = self._conds_loader(ref_wav, self._device)
            model.conds = self._voices[ref_wav]
            self._cond_ref = None
        elif ref_wav:
            if ref_wav != self._cond_ref:  # the voice embedding and prompt tokens are computed once per clip
                model.prepare_conditionals(ref_wav, exaggeration=EXAGGERATION)
                self._cond_ref = ref_wav
        else:
            if self._builtin is None:
                raise ValueError(f"this checkpoint has no built-in voice ({BUILTIN_VOICE}); pick a reference clip")
            model.conds = self._builtin
            self._cond_ref = None
        if self._text_fn is None:  # lazy: mlops_backend is only installed in the chatterbox venv, not the UI venv
            from mlops_backend.text import chatterbox_text

            self._text_fn = chatterbox_text
        _seed(seed)
        wav = model.generate(self._text_fn(text), exaggeration=EXAGGERATION, cfg_weight=CFG_WEIGHT, temperature=TEMPERATURE)
        emit(wav.squeeze(0).float().cpu().numpy())
