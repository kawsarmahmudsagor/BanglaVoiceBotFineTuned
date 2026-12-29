"""F5 (IndicF5) worker handler, run in the f5 backend venv.

torch, f5_tts and mlops_backend are imported inside methods so resolve_f5 stays importable in the UI venv.
"""
from __future__ import annotations

import gc
import os
import re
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


# Fast path (2026-12-17 benchmark on r-30a9e238, RTX 5090; model-specification/TTS/indicf5-specs.md T9): the DiT runs
# in bf16 under torch.compile, about 2x faster per sentence at the same Whisper CER; the CFM's ODE state and timesteps
# stay fp32 (CFM builds them in its first parameter's dtype, and bf16 timesteps collapse). fp16 overflows (garble) and
# int8 / fp8 quantisation gave nothing on top. F5_FAST=0 skips building it at load. A synth request picks the path
# with "fast" (default on), so the fp32 eager path stays available for A/B.
# Inductor's matmul shape padding adds a guard at 512 frames that recompiles mid-call (minutes); with it off, one
# warm-up over a short and a long text covers every length (0 recompiles for 1-70 words). Warm-up ~55 s, ~8 s with
# the compile cache (TORCHINDUCTOR_CACHE_DIR, default below so a VM reboot keeps it).
FAST_ENV = "F5_FAST"
WARM_TEXTS = ("জি।", "কালো গর্ত মহাকাশের এমন একটি অংশ, যেখানে মাধ্যাকর্ষণ এত বেশি যে আলোও বের হতে পারে না। "
              "বৃহস্পতি আমাদের সৌরজগতের সবচেয়ে বড় গ্রহ, যা পৃথিবীর চেয়ে এগারো গুণেরও বেশি চওড়া।")


# F5_COMMA_PIECES=1 speaks a sentence piece by piece, cut at its commas, each followed by its pause (pacing). In one call
# F5 often runs over a comma in a list ("বর্গফুট, লিফট": 0.12-0.30 s). The real-estate agent turns it on (chosen by
# ear on r-eb369cff, 2026-12-29); it is off elsewhere, where a 2026-12-07 listening test preferred whole sentences.
PIECES_ENV = "F5_COMMA_PIECES"
MIN_PIECE_CHARS = 5   # a shorter piece ("জি,") stays with the next one: F5 says it badly alone
_PIECE_END = re.compile(r"(?<=[,;])\s+")


def pieces_enabled(env=os.environ) -> bool:
    return env.get(PIECES_ENV, "0").strip().lower() in ("1", "true", "on", "yes")


def comma_pieces(text: str) -> list[str]:
    """`text` cut after each comma or semicolon. A semicolon ends its piece like a sentence (।)."""
    out: list[str] = []
    held = ""
    for part in _PIECE_END.split(text.strip()):
        part = f"{held} {part}".strip()
        held = ""
        if len(part) < MIN_PIECE_CHARS:
            held = part
        else:
            out.append(part[:-1] + "।" if part.endswith(";") else part)
    if held:
        out.append(held)
    return out


def fast_enabled(device: str, env=os.environ) -> bool:
    """Build the fast path at load: on for CUDA unless F5_FAST is 0/false/off/no."""
    return device.startswith("cuda") and env.get(FAST_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def fast_transformer(transformer, dtype=None, compile: bool = True):
    """A bf16 (dtype) copy of the F5 DiT behind a wrapper that runs it under autocast and returns fp32, compiled
    with dynamic shapes. The wrapper's only registered parameter is an fp32 anchor, so a CFM holding it still builds its
    ODE state and timesteps in fp32. `transformer` itself is left unchanged."""
    import copy

    import torch

    held = copy.deepcopy(transformer)
    for p in held.parameters():   # parameters only: buffers such as rotary frequencies stay fp32
        p.data = p.data.to(dtype or torch.bfloat16)
    fn = held
    if compile:
        import torch._inductor.config as inductor_config

        inductor_config.shape_padding = False
        fn = torch.compile(held, dynamic=True)

    class FastTransformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._held = (fn, held)  # a tuple, not a submodule: hidden from CFM.parameters()
            device = next(held.parameters()).device
            self.anchor = torch.nn.Parameter(torch.zeros(1, device=device), requires_grad=False)

        @property
        def module(self):
            return self._held[1]

        def forward(self, *args, **kwargs):
            with torch.autocast(self.anchor.device.type, dtype=dtype or torch.bfloat16):
                return self._held[0](*args, **kwargs).float()

        def clear_cache(self) -> None:
            self._held[1].clear_cache()

    return FastTransformer()


def warm_up(model, device: str, steps: int = 4) -> None:
    """Compile the transformer now (a short and a long text, both CFG cache states), not on the first sentence.
    Under inference_mode like f5_tts' infer_process: a no_grad warm-up compiles a graph whose dispatch-key guard
    fails there, and the first real sentence then recompiles (~15-120 s)."""
    import torch

    with torch.inference_mode():
        for text, ref_frames, total in ((WARM_TEXTS[0], 300, 420), (WARM_TEXTS[1], 350, 1500)):
            cond = torch.randn(1, ref_frames, model.num_channels, device=device)
            model.sample(cond=cond, text=[text], duration=total, steps=steps, cfg_strength=2.0,
                         sway_sampling_coef=-1.0)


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
                   emit: Callable[[np.ndarray], None], pieces: bool = False) -> None:
    """Synthesize `text` in one call (F5 places its own comma pauses), or with `pieces` one call per comma_pieces, and
    emit each followed by pacing.pause_after."""
    if not text.strip():
        return
    for part in comma_pieces(text) if pieces else [text.strip()]:
        audio = trim_head(synth_one(part), sample_rate)
        emit(np.concatenate([audio, np.zeros(int(pause_after(part) * sample_rate), dtype=np.float32)]))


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
        self._slow = None  # the fp32 DiT (eager)
        self._fast = None  # fast_transformer(self._slow), built at load or on the first fast request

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
        self._slow = self._fast = None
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
        self._slow = self._model.transformer
        if fast_enabled(device):
            self._build_fast()
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        return {"sample_rate": SAMPLE_RATE, "device": device, "gpu": gpu}

    def _build_fast(self) -> None:
        import sys
        import time

        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path.home() / ".cache" / "torchinductor"))
        t0 = time.perf_counter()
        self._fast = fast_transformer(self._slow)
        self._model.transformer = self._fast
        try:
            warm_up(self._model, self._device)
        finally:
            self._model.transformer = self._slow
        print(f"F5 fast path (bf16 + torch.compile) ready in {time.perf_counter() - t0:.1f} s", file=sys.stderr,
              flush=True)

    def _use_fast(self, fast: bool) -> None:
        if fast and self._device.startswith("cuda"):
            if self._fast is None:
                self._build_fast()
            self._model.transformer = self._fast
        else:
            self._model.transformer = self._slow

    def synth(self, text: str, ref_wav: str, ref_text: str, seed: int, nfe_step: int,
              emit: Callable[[np.ndarray], None], fast: bool = True) -> None:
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
        self._use_fast(fast)

        # Extra length and trimmed tail as in the training eval (mlops_backend.tts.synth_sentence), slowed to the
        # speaker's rate, with the pause after the sentence added here. RealtimeTTS sends one sentence per call and joins
        # them with no pause (sentence_silence_duration 0), so the sentence-end pause rides on the last clause.
        def synth_one(sentence: str) -> np.ndarray:
            torch.manual_seed(seed)   # per piece, so each sounds as it does alone
            return synth_sentence(self._model, self._vocoder, ref_audio, ref_processed, sentence, self._device,
                                  speed=speed, keep_s=EDGE_KEEP_S, nfe_step=nfe_step, show_info=quiet)

        speak_sentence(text, synth_one, SAMPLE_RATE, emit, pieces=pieces_enabled())
