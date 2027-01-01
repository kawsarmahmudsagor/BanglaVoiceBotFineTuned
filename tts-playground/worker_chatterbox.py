"""Chatterbox worker handler (BosonLab/chatterbox-bangla), run in the chatterbox venv (backend/workers/backends/chatterbox).

The model code is BosonLab's copy of gokhaneraslan/chatterbox-finetuning as shipped in their demo Space; its T3 is
built with the 2,530-token Bangla vocabulary, so the model card's patch is not needed. It is downloaded at a pinned
Space revision and imported from there. torch and that code are imported inside functions, so this module imports in
the UI venv too (tests).

Chatterbox clones a voice from the reference audio alone (ref_text is ignored); an empty ref_wav speaks with the
checkpoint's built-in voice (conds.pt), and a ref_wav ending in .pt is one of a run's built-in voices
(voices/<speaker>.pt: saved Conditionals, loaded as they are). It does not stream: one chunk per sentence.

A sentence is spoken as the continuation of a real clip of the voice (speak_on), not from silence. The training kit
leaves the first 3 s of every clip out of the loss and never shows T3 the start-of-speech token, so the model has not
learnt how speech begins: alone, 23 of 42 short sentences came out garbled or with a wrong start, as a continuation 0
of 84 (r-0598e16e, 2026-12-31; model-specification/TTS/chatterbox-specs.md). Without a clip and its text, generate().
"""
from __future__ import annotations

import gc
import logging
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
MIN_P, REPETITION_PENALTY = 0.05, 1.2
SOT, EOT, STOP_SPEECH, SPEECH_TOKENS = 255, 0, 6562, 6561   # T3Config; ids from SPEECH_TOKENS up are not sound
TOKENS_PER_S = 25
# The clip a sentence continues from: longer than the 3 s training leaves out, short enough to stay cheap.
LEAD_MIN_S, LEAD_MAX_S = 3.5, 20.0

log = logging.getLogger(__name__)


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


def lead_clip(ref_wav: str, ref_text: str) -> tuple[str, str] | None:
    """The clip (path, its text) a voice's sentences continue from: the reference clip itself, or for a built-in voice
    voices/<speaker>.pt the export's refs/<speaker>.wav|txt it was made from. None without a clip and its text, or when
    its length does not fit."""
    if ref_wav.endswith(".pt"):
        wav = Path(ref_wav).parent.parent / "refs" / f"{Path(ref_wav).stem}.wav"
        txt = wav.with_suffix(".txt")
        if not (wav.is_file() and txt.is_file()):
            return None
        ref_wav, ref_text = str(wav), txt.read_text(encoding="utf-8")
    if not ref_wav or not ref_text.strip():
        return None
    try:
        import soundfile as sf

        info = sf.info(ref_wav)
        seconds = info.frames / info.samplerate
    except Exception:  # noqa: BLE001 - unreadable: generate() then reports it, or speaks without it
        return None
    return (ref_wav, ref_text.strip()) if LEAD_MIN_S <= seconds <= LEAD_MAX_S else None


def speech_tokens(model, wav: str):
    """The clip's S3 speech tokens, (1, n)."""
    import librosa
    import torch

    audio, _ = librosa.load(wav, sr=16000)
    tokens, _ = model.s3gen.tokenizer(torch.from_numpy(audio).float()[None])
    return tokens.reshape(1, -1).long().to(model.device)


def max_tokens(text: str) -> int:
    """More speech tokens than any reading of the text needs: 6 letters a second, and 2 s on top."""
    return int(TOKENS_PER_S * (len(text) / 6 + 2))


def min_tokens(text: str) -> int:
    """Speech tokens before the sentence may end: no reading is faster than 25 letters a second, and a very short one
    (জি।) now and then ended before it was said."""
    return max(10, len(text))


def speak_on(model, text: str, lead_text: str, lead_tokens) -> np.ndarray:
    """text in model.conds' voice, spoken on from a clip with lead_text and lead_tokens; only text's own sound. T3 gets
    both texts and the clip's tokens as already spoken (from position 0 with no start token, as in training); sampling
    is ChatterboxTTS.generate's."""
    import torch
    import torch.nn.functional as F
    from src.chatterbox_.tts import punc_norm
    from transformers.generation.logits_process import MinPLogitsWarper, RepetitionPenaltyLogitsProcessor

    t3, least, limit = model.t3, min_tokens(text), max_tokens(text)
    min_p, repetition = MinPLogitsWarper(min_p=MIN_P), RepetitionPenaltyLogitsProcessor(penalty=REPETITION_PENALTY)
    with torch.inference_mode():
        tokens = model.tokenizer.text_to_tokens(punc_norm(f"{lead_text} {text}")).to(model.device)
        tokens = F.pad(F.pad(torch.cat([tokens, tokens]), (1, 0), value=SOT), (0, 1), value=EOT)  # second row: no text (CFG)
        embeds, _ = t3.prepare_input_embeds(t3_cond=model.conds.t3, text_tokens=tokens,
                                            speech_tokens=lead_tokens.repeat(2, 1), cfg_weight=CFG_WEIGHT)
        said, past, start = lead_tokens[:, :0], None, lead_tokens.shape[1]
        for i in range(limit):
            out = t3.tfmr(inputs_embeds=embeds, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = t3.speech_head(out.last_hidden_state[:, -1])
            logits = logits[:1] + CFG_WEIGHT * (logits[:1] - logits[1:])
            if i < least:
                logits[:, STOP_SPEECH] = float("-inf")
            if said.shape[1]:
                logits = repetition(said, logits)
            token = torch.multinomial(torch.softmax(min_p(said, logits / TEMPERATURE), dim=-1), num_samples=1)
            if int(token) == STOP_SPEECH:
                break
            said = torch.cat([said, token], dim=1)
            embeds = t3.speech_emb(token) + t3.speech_pos_emb.get_fixed_embedding(start + i)
            embeds = torch.cat([embeds, embeds])
        else:
            log.warning("no end after %d speech tokens, cut there: %r", limit, text)
        said = said[0][said[0] < SPEECH_TOKENS]
        if said.numel() == 0:
            raise RuntimeError(f"no speech for {text!r}")
        wav, _ = model.s3gen.inference(speech_tokens=said, ref_dict=model.conds.gen)
    return model.watermarker.apply_watermark(wav.squeeze(0).float().cpu().numpy(), sample_rate=model.sr)


class ChatterboxHandler:
    def __init__(self, tts_class=None, text_fn: Callable[[str], str] | None = None,
                 conds_loader: Callable[[str, str], object] | None = None, tokens_fn=speech_tokens,
                 speak_fn=speak_on) -> None:
        self._tokens_fn, self._speak_fn = tokens_fn, speak_fn
        self._leads: dict[tuple[str, str], tuple | None] = {}  # (ref_wav, ref_text) -> (clip's text, its speech tokens)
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
        self._voices, self._leads = {}, {}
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
        spoken, lead = self._text_fn(text), self._lead(ref_wav, ref_text)
        _seed(seed)
        if lead is not None:
            emit(np.asarray(self._speak_fn(model, spoken, *lead), dtype=np.float32))
            return
        wav = model.generate(spoken, exaggeration=EXAGGERATION, cfg_weight=CFG_WEIGHT, temperature=TEMPERATURE)
        emit(wav.squeeze(0).float().cpu().numpy())

    def _lead(self, ref_wav: str, ref_text: str) -> tuple | None:
        """(text, speech tokens) of the clip this voice's sentences continue from, worked out once per voice."""
        key = (ref_wav, ref_text)
        if key not in self._leads:
            clip = lead_clip(ref_wav, ref_text)
            self._leads[key] = (self._text_fn(clip[1]), self._tokens_fn(self._model, clip[0])) if clip else None
        return self._leads[key]
