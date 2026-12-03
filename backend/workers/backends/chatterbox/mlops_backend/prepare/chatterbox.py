"""Chatterbox converter. Per split `<split>/<sample_id>.pt` (speech_tokens, speaker_emb, prompt_tokens, text_tokens: the
tensors the kit's preprocess_ljspeech writes) and `<split>/index.json` (list of {sample_id, speaker, text, duration});
one `refs/<speaker>.wav|txt` (24 kHz) per speaker.

Light module: numpy, soundfile and torch load inside functions only; the real extractor (make_extractor) loads the
model and the kit code when it is called, never at import.
"""
from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

from app.core.backend_kit.audio_refs import probe_duration, probed_rows, progress_ticker
from app.core.prepare import BuildResult, PrepSpec, Skip, empty_split_error
from app.core.text import BN_NORMALIZE_VERSION
from app.core.tts_refs import DEFAULT_SPEAKER, pick_reference

from ..code import BASE_REPO, BASE_REVISION, CODE_REVISION, import_kit
from ..text import TEXT_FN_VERSION, chatterbox_text, oov_chars

SAMPLE_RATE = 16000          # the kit's S3_SR: VE and the S3 tokenizer both take 16 kHz
REF_SAMPLE_RATE = 24000      # refs/<speaker>.wav (the playground and eval load the reference at 24 kHz)
MIN_SECONDS = 1.0             # below PROMPT_SECONDS anyway: clips up to 3 s are skipped (no speech target)
DEFAULT_MAX_SECONDS = 40     # hparams.prepare.max_seconds: 40 s ~ 1000 speech tokens + stop (T3 holds 4096)
MAX_SECONDS_LIMIT = 60       # schema maximum: 1500 speech tokens; longer clips cost VRAM and teach little more
PROMPT_SECONDS = 3.0         # the kit's prompt_duration: the clip's own first 3 s
DEFAULT_MAX_TEXT_TOKENS = 1024  # hparams.prepare.max_text_tokens; T3 holds 2048 (the kit's own cap was 254)
REF_MIN_SECONDS = 5.0

# extract(audio16k, normalized_text) -> {"speech_tokens", "speaker_emb", "prompt_tokens", "text_tokens"} tensors
Extractor = Callable[..., dict]


def chatterbox_spec(max_text_tokens: int, max_seconds: float = DEFAULT_MAX_SECONDS) -> PrepSpec:
    return PrepSpec(family="chatterbox", version=1, params={
        "base_model": BASE_REPO,
        "base_revision": BASE_REVISION,
        "code_revision": CODE_REVISION,
        "bn_normalize_version": BN_NORMALIZE_VERSION,
        "text_fn_version": TEXT_FN_VERSION,
        "sample_rate": SAMPLE_RATE,
        "max_seconds": max_seconds,
        "prompt_seconds": PROMPT_SECONDS,
        "max_text_tokens": max_text_tokens,
    })


def make_extractor(model_dir: Path) -> Extractor:
    """The kit's preprocess_ljspeech (src/preprocess_ljspeech.py, Space revision c684caa), per clip, on in-memory audio.
    Loads the engine as the kit does (ChatterboxTTS.from_local) on cuda when available."""
    import numpy as np
    import torch

    kit = import_kit()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = kit.ChatterboxTTS.from_local(Path(model_dir), device)
    engine.ve.to(device)
    engine.s3gen.to(device)
    stop_id = getattr(engine.t3.hp, "stop_speech_token", 6562)  # preprocess_ljspeech: SPEECH_STOP_ID
    prompt_samples = int(PROMPT_SECONDS * kit.S3_SR)

    def extract(audio: np.ndarray, text: str) -> dict:
        wav = torch.from_numpy(np.asarray(audio, dtype="float32")).reshape(1, -1).to(device)
        with torch.no_grad():
            # speaker_emb: VE of the whole clip (preprocess_ljspeech: ve.embeds_from_wavs([wav_np], sample_rate=S3_SR))
            emb = engine.ve.embeds_from_wavs([wav.cpu().squeeze().numpy()], sample_rate=kit.S3_SR)
            speaker_emb = torch.from_numpy(emb[0]).cpu()
            # speech_tokens: S3 tokens of the clip + the stop token (s3gen.tokenizer, then cat SPEECH_STOP_ID)
            s_tokens, _ = engine.s3gen.tokenizer(wav.unsqueeze(0))
            raw = s_tokens.reshape(-1).cpu()
            speech_tokens = torch.cat([raw, torch.tensor([stop_id], dtype=raw.dtype)], dim=0)
            # prompt_tokens: S3 tokens of the clip's first prompt_duration seconds, zero-padded when shorter
            if wav.shape[1] < prompt_samples:
                prompt_wav = torch.nn.functional.pad(wav, (0, prompt_samples - wav.shape[1]))
            else:
                prompt_wav = wav[:, :prompt_samples]
            p_tokens, _ = engine.s3gen.tokenizer(prompt_wav.unsqueeze(0))
            prompt_tokens = p_tokens.reshape(-1).cpu()
        # text_tokens: punc_norm, then the tokenizer (no SOT/EOT: the dataset adds them)
        text_tokens = engine.tokenizer.text_to_tokens(kit.punc_norm(text)).squeeze(0).cpu()
        return {"speech_tokens": speech_tokens, "speaker_emb": speaker_emb, "prompt_tokens": prompt_tokens,
                "text_tokens": text_tokens}

    return extract


def _safe(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]', "_", name) or DEFAULT_SPEAKER


def _check(row: dict, seconds: float, vocab: frozenset[str],
           max_seconds: float = DEFAULT_MAX_SECONDS) -> tuple[str | None, str]:
    """(skip reason | None, normalised text) for the checks that need no audio decode."""
    if seconds < MIN_SECONDS:
        return f"duration {seconds:.1f} s < {MIN_SECONDS:.1f} s", ""
    if seconds > max_seconds:
        return f"duration {seconds:.1f} s > {max_seconds:g} s", ""
    if seconds <= PROMPT_SECONDS:  # the prompt (first 3 s) masks every speech target of the clip
        return f"duration {seconds:.1f} s <= {PROMPT_SECONDS:.1f} s prompt: no speech target", ""
    text = chatterbox_text(row["text"])
    if not text:
        return "empty text", ""
    bad = oov_chars(text, vocab)
    if bad:
        return f"characters not in the Chatterbox vocab: {', '.join(bad)}", ""
    return None, text


def _write_refs(out: Path, recs: list[dict], load: Callable) -> None:
    from app.core.backend_kit.audio import trailing_silence_s, write_wav

    def tail(r: dict) -> float:
        return trailing_silence_s(load(r["audio_path"], REF_SAMPLE_RATE), REF_SAMPLE_RATE)

    for spk, r in pick_reference(recs, tail_s=tail).items():
        if r["duration_s"] < REF_MIN_SECONDS:
            print(f"warning: reference clip for speaker {spk} is {r['duration_s']:.1f} s (< {REF_MIN_SECONDS:.0f} s)",
                  file=sys.stderr)
        name = _safe(spk)
        write_wav(out / "refs" / f"{name}.wav", load(r["audio_path"], REF_SAMPLE_RATE), REF_SAMPLE_RATE)
        (out / "refs" / f"{name}.txt").write_text(r["text"], encoding="utf-8")


def build_chatterbox(vocab: frozenset[str], max_text_tokens: int, model_dir: Path | None = None, rep=None,
                     probe: Callable | None = None, extractor: Extractor | None = None,
                     loader: Callable | None = None, max_seconds: float = DEFAULT_MAX_SECONDS) -> Callable[[dict[str, list[dict]], Path], BuildResult]:
    probe = probe or probe_duration

    def build(rows: dict[str, list[dict]], out: Path) -> BuildResult:
        out.mkdir(parents=True, exist_ok=True)
        load = loader
        if load is None:
            from app.core.backend_kit.audio import load_audio as load
        tick = progress_ticker(rep, sum(len(v) for v in rows.values()))
        ext = extractor
        counts: dict[str, int] = {}
        skipped: list[Skip] = []
        kept: list[dict] = []
        for split, items in rows.items():
            index: list[dict] = []
            (out / split).mkdir(parents=True, exist_ok=True)
            for row, res in probed_rows(items, probe, tick):
                sid = str(row.get("sample_id", ""))
                if isinstance(res, Exception):
                    skipped.append(Skip(sample_id=sid, split=split, reason=f"undecodable audio: {type(res).__name__}"))
                    continue
                seconds = float(res)
                reason, text = _check(row, seconds, vocab, max_seconds)
                feats = None
                if reason is None:
                    try:
                        audio = load(row["audio_path"], SAMPLE_RATE)
                    except Exception as e:  # noqa: BLE001 - becomes a skip of this row
                        reason = f"undecodable audio: {type(e).__name__}"
                if reason is None:
                    ext = ext or make_extractor(model_dir)
                    try:
                        feats = ext(audio, text)
                    except Exception as e:  # noqa: BLE001 - becomes a skip of this row
                        reason = f"feature extraction failed: {type(e).__name__}"
                if reason is None and len(feats["text_tokens"]) > max_text_tokens:
                    reason = f"text is {len(feats['text_tokens'])} tokens > max_text_tokens {max_text_tokens}"
                if reason is not None:
                    skipped.append(Skip(sample_id=sid, split=split, reason=reason))
                    continue
                import torch

                torch.save(feats, out / split / f"{sid}.pt")
                speaker = str(row.get("speaker") or DEFAULT_SPEAKER)
                index.append({"sample_id": sid, "speaker": speaker, "text": text, "duration": round(seconds, 3)})
                kept.append({"sample_id": sid, "speaker": speaker, "audio_path": str(Path(row["audio_path"]).resolve()),
                             "text": text, "duration_s": round(seconds, 3)})
            if not index:
                raise empty_split_error(split, skipped)
            (out / split / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
            counts[split] = len(index)
        _write_refs(out, kept, load)
        files = [f"{s}/index.json" for s in counts]
        return BuildResult(counts=counts, skipped=skipped, files=files)

    return build
