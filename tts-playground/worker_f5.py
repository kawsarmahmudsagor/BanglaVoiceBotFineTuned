"""F5 (IndicF5) worker handler, run in the f5 backend venv.

torch, f5_tts and mlops_backend are imported inside methods so resolve_f5 stays importable in the UI venv.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable

import numpy as np

from pacing import pause_after

_WEIGHTS = ("model.safetensors", "model_last.pt")
# F5 output pace = the reference's text bytes/s (after preprocess_ref_audio_text) x speed (within 3 % on training-20,
# 2026-12-10). A reference with refs/<name>.pace.json (the speaker's real pace) gets speed = real pace / its own pace,
# clamped to SPEED_RANGE; one without keeps the old global PACE_SPEED (0.83, from r-86c911af on 2026-12-07).
# EDGE_KEEP_S: silence kept at each end of a sentence; the pause after it comes from pacing.
PACE_SPEED = 0.83
SPEED_RANGE = (0.6, 1.4)
EDGE_KEEP_S = 0.05


def trim_head(wave: np.ndarray, sr: int, keep_s: float = EDGE_KEEP_S, silence_db: float = -35.0) -> np.ndarray:
    """Cut leading silence down to `keep_s` before the first 20 ms frame louder than `silence_db` below the peak
    (same rule as mlops_backend.tts.trim_tail). F5 starts a clause with ~0.7 s of silence, which would add to
    the planned pause. A wave with less lead than that, or all silence, is returned unchanged."""
    wave = np.asarray(wave, dtype=np.float32)
    win = max(1, int(sr * 0.02))
    n = len(wave) // win
    if n == 0:
        return wave
    rms = np.sqrt((wave[:n * win].reshape(n, win) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-9))
    voiced = np.flatnonzero(db > silence_db)
    if voiced.size == 0:
        return wave
    return wave[max(0, int(voiced[0]) * win - int(keep_s * sr)):]


def pace_speed(ref_audio: str, ref_text: str, target_bps: float | None) -> float:
    """Speed that makes F5 speak at `target_bps` (UTF-8 bytes/s) with this preprocessed reference (`ref_audio` wav,
    `ref_text` as preprocess_ref_audio_text returned them); PACE_SPEED without a target or a readable reference."""
    if not target_bps:
        return PACE_SPEED
    try:
        import soundfile as sf

        info = sf.info(ref_audio)
        seconds = info.frames / info.samplerate
    except Exception:  # noqa: BLE001 - unreadable reference: keep the old default
        return PACE_SPEED
    nbytes = len(ref_text.encode("utf-8"))
    if seconds <= 0 or nbytes == 0:
        return PACE_SPEED
    lo, hi = SPEED_RANGE
    return min(hi, max(lo, target_bps / (nbytes / seconds)))


def speak_sentence(text: str, synth_one: Callable[[str], np.ndarray], sample_rate: int,
                   emit: Callable[[np.ndarray], None]) -> None:
    """Synthesize `text` in one call (F5 places its own comma pauses) and emit it followed by pacing.pause_after."""
    if not text.strip():
        return
    audio = trim_head(synth_one(text.strip()), sample_rate)
    emit(np.concatenate([audio, np.zeros(int(pause_after(text) * sample_rate), dtype=np.float32)]))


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
        self._refs: dict[tuple[str, str], tuple[str, str, float]] = {}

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
            from app.core.tts_refs import read_pace

            audio_path, processed = preprocess_ref_audio_text(ref_wav, ref_text, show_info=quiet)
            self._refs[key] = (audio_path, processed, pace_speed(audio_path, processed, read_pace(ref_wav)))
        ref_audio, ref_processed, speed = self._refs[key]
        torch.manual_seed(seed)

        # Extra length and trimmed tail as in the training eval (mlops_backend.tts.synth_sentence), slowed to the
        # speaker's rate, with the pause after the sentence added here. RealtimeTTS sends one sentence per call and joins
        # them with no pause (sentence_silence_duration 0), so the sentence-end pause rides on the last clause.
        def synth_one(sentence: str) -> np.ndarray:
            return synth_sentence(self._model, self._vocoder, ref_audio, ref_processed, sentence, self._device,
                                  speed=speed, keep_s=EDGE_KEEP_S, nfe_step=nfe_step, show_info=quiet)

        speak_sentence(text, synth_one, SAMPLE_RATE, emit)
