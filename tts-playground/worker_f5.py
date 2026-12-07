"""F5 (IndicF5) worker handler, run in the f5 backend venv.

torch, f5_tts and mlops_backend are imported inside methods so resolve_f5 stays importable in the UI venv.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable

import numpy as np

from pacing import clauses

_WEIGHTS = ("model.safetensors", "model_last.pt")
# F5 alone speaks ~20 % faster than the speaker (50 vs 41 bytes/s on r-86c911af, 2026-12-07): speed < 1 gives each
# clause more time. EDGE_KEEP_S: trailing silence kept after a clause; the pause itself comes from pacing.clauses.
PACE_SPEED = 0.83
EDGE_KEEP_S = 0.05


def speak_paced(text: str, synth_one: Callable[[str], np.ndarray], sample_rate: int,
                emit: Callable[[np.ndarray], None]) -> None:
    """Synthesize `text` clause by clause (pacing.clauses) and emit each clause followed by its pause, so playback
    starts after the first clause and every comma and sentence end gets the speaker's pause."""
    for clause, pause in clauses(text):
        audio = np.asarray(synth_one(clause), dtype=np.float32)
        emit(np.concatenate([audio, np.zeros(int(pause * sample_rate), dtype=np.float32)]))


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
        from f5_tts.infer.utils_infer import preprocess_ref_audio_text
        from mlops_backend.tts import SAMPLE_RATE, synth_sentence

        def quiet(*_a, **_k) -> None:
            return None

        key = (ref_wav, ref_text)
        if key not in self._refs:
            self._refs[key] = preprocess_ref_audio_text(ref_wav, ref_text, show_info=quiet)
        ref_audio, ref_processed = self._refs[key]
        torch.manual_seed(seed)

        # Extra length and trimmed tail as in the training eval (mlops_backend.tts.synth_sentence), but per clause,
        # slowed to the speaker's rate, with the pause added here. RealtimeTTS sends one sentence per call and joins
        # them with no pause (sentence_silence_duration 0), so the sentence-end pause rides on the last clause.
        def synth_one(clause: str) -> np.ndarray:
            return synth_sentence(self._model, self._vocoder, ref_audio, ref_processed, clause, self._device,
                                  speed=PACE_SPEED, keep_s=EDGE_KEEP_S, nfe_step=nfe_step, show_info=quiet)

        speak_paced(text, synth_one, SAMPLE_RATE, emit)
