"""Chatterbox eval: `eval_loss` (T3 text + speech cross-entropy on the eval split, as in training) and zero-shot
synthesis of up to 20 sentences with rtf, plus the same metrics (prefix `base/`) for the untouched base model, cached
by baseline_metrics. torch and the kit are imported inside functions only.

ChatterboxTTS.from_local tolerates a missing conds.pt (the exported final/ and the base dir have none): the voice
always comes from prepare_conditionals with a reference clip.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from app.core.backend_kit import eval_opts
from app.core.backend_kit.runutil import eval_ds, eval_rows, free_gpu
from app.core.contract import RunConfig, RunDir
from app.core.evaluation import baseline_metrics, merge_results, run_tts_eval
from app.core.tts_refs import DEFAULT_SPEAKER

from .code import BASE_REVISION, CODE_REVISION, base_dir, import_kit
from .prepare.chatterbox import _safe
from .text import TEXT_FN_VERSION, chatterbox_text
from .train import T3_FILE, collate, load_t3, prepared_dir

EVAL_CAP = 20
GEN = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8}  # same as the playground
SYNTH_SEED = 0
SENTENCE_GAP_S = 0.2
LOSS_BATCH = 8
_MARKS = "।?!"


def split_sentences(text: str) -> list[str]:
    """Split after each danda, question or exclamation mark (kept on its sentence)."""
    out, cur = [], ""
    for c in text:
        cur += c
        if c in _MARKS:
            out.append(cur.strip())
            cur = ""
    if cur.strip():
        out.append(cur.strip())
    return [x for x in out if x]


def pick_ref(refs: Path, speaker: str | None) -> Path:
    """The reference wav of a speaker, else `default`, else the first available."""
    refs = Path(refs)
    for name in (_safe(speaker) if speaker else None, DEFAULT_SPEAKER):
        if name and (refs / f"{name}.wav").is_file():
            return refs / f"{name}.wav"
    found = sorted(refs.glob("*.wav")) if refs.is_dir() else []
    if not found:
        raise FileNotFoundError(f"no reference clips in {refs}")
    return found[0]


def chatterbox_baseline_key(cfg: RunConfig, max_samples: int | None) -> dict:
    return {"backend": "chatterbox", "base_revision": BASE_REVISION, "code_revision": CODE_REVISION, "gen": GEN,
            "text_fn_version": TEXT_FN_VERSION, "seed": SYNTH_SEED, "sentence_gap_s": SENTENCE_GAP_S,
            "max_samples": max_samples}


def _require_final(rd: RunDir) -> Path:
    final = rd.checkpoints_dir / "final"
    if not (final / ".complete").exists():
        raise RuntimeError(f"no completed final checkpoint at {final}")
    return final


# ---- eval loss -----------------------------------------------------------------------------------------------------

def eval_loss(model_dir: Path, split_dirs: list[Path]) -> float:
    """Mean per-item T3 loss (text CE + speech CE, no condition dropout) of the model's t3_cfg.safetensors."""
    import torch
    from torch.utils.data import DataLoader

    from .train import PtDataset, T3Loss

    ds = [PtDataset(d, 0.0, 0) for d in split_dirs]
    model = T3Loss(load_t3(Path(model_dir) / T3_FILE)).cuda().eval()
    total, n = 0.0, 0
    try:
        with torch.inference_mode():
            for d in ds:
                for batch in DataLoader(d, batch_size=LOSS_BATCH, shuffle=False, collate_fn=collate):
                    batch = {k: v.cuda() for k, v in batch.items()}
                    loss, _ = model(**batch)
                    k = batch["text_tokens"].size(0)
                    total += float(loss) * k
                    n += k
    finally:
        del model
        free_gpu()
    if n == 0:
        raise RuntimeError("eval split produced no usable items")
    return total / n


# ---- synthesis -----------------------------------------------------------------------------------------------------

def make_synthesizer(tts, refs: Path):
    """synthesize(text, row) -> (audio, sample_rate): the speaker's reference clip (conditionals computed once per
    clip), one seeded generate() per sentence, joined with 0.2 s of silence."""
    current: list[Path | None] = [None]

    def synthesize(text: str, row: dict):
        import numpy as np
        import torch

        wav = pick_ref(refs, row.get("speaker"))
        if current[0] != wav:
            tts.prepare_conditionals(str(wav), exaggeration=GEN["exaggeration"])
            current[0] = wav
        gap = np.zeros(int(SENTENCE_GAP_S * tts.sr), dtype=np.float32)
        chunks = []
        for sent in split_sentences(text) or [text]:
            torch.manual_seed(SYNTH_SEED)
            out = tts.generate(chatterbox_text(sent), **GEN)
            if chunks:
                chunks.append(gap)
            chunks.append(out.squeeze(0).float().cpu().numpy())
        return np.concatenate(chunks), int(tts.sr)

    return synthesize


def _metrics(rd: RunDir, rep, rows, model_dir: Path, splits: list[Path], refs: Path, prefix: str, cap: int) -> dict:
    loss = eval_loss(model_dir, splits)
    tts = import_kit().ChatterboxTTS.from_local(Path(model_dir), "cuda")
    try:
        return run_tts_eval(rd, rep, rows, make_synthesizer(tts, refs), loss=loss, prefix=prefix, max_samples=cap)
    finally:
        del tts
        free_gpu()


def eval_chatterbox(rd: RunDir, cfg: RunConfig, rep) -> int:
    final = _require_final(rd)
    do_baseline, max_samples = eval_opts(cfg)
    cap = EVAL_CAP if max_samples is None else min(EVAL_CAP, int(max_samples))
    rows = eval_rows(cfg)
    ds, splits = eval_ds(cfg)
    role = "eval" if cfg.datasets.get("eval") is not None else "train"
    prepared = prepared_dir(rd, role)
    split_dirs = [prepared / s for s in splits]
    refs = prepared / "refs"

    tuned = _metrics(rd, rep, rows, final, split_dirs, refs, "", cap)
    base: dict[str, float] = {}
    if do_baseline:
        def compute() -> dict[str, float]:
            res = _metrics(rd, rep, rows, base_dir(), split_dirs, refs, "base/", cap)
            return {k.removeprefix("base/"): v for k, v in res.items()}

        base = baseline_metrics(cfg, ds, chatterbox_baseline_key(cfg, max_samples), compute)
    merge_results(rd, tuned, base)
    return 0
