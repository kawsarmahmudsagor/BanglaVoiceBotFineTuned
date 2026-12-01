"""Chatterbox family handlers. The phase handlers (prepare, train, eval, export) are re-exported here as they are
added; torch and the kit code are imported inside functions only."""
from __future__ import annotations

import json
from pathlib import Path

from app.core.backend_kit import max_skip_share
from app.core.contract import RunConfig, RunDir, write_prepared_refs
from app.core.prepare import ensure_prepared

from .code import base_dir
from .prepare.chatterbox import DEFAULT_MAX_SECONDS, DEFAULT_MAX_TEXT_TOKENS, build_chatterbox, chatterbox_spec
from .text import vocab_chars
from .train import train_chatterbox as train  # noqa: F401 - phase handler looked up by phases._dispatch


def max_text_tokens(cfg: RunConfig) -> int:
    return int((cfg.hparams.get("prepare") or {}).get("max_text_tokens", DEFAULT_MAX_TEXT_TOKENS))


def max_seconds(cfg: RunConfig) -> float:
    return float((cfg.hparams.get("prepare") or {}).get("max_seconds", DEFAULT_MAX_SECONDS))


def check_chatterbox_files(info) -> None:
    """Cache-hit safety: the first and last entry of each split's index.json must still have their .pt file."""
    for name in info.files:
        if not name.endswith("/index.json"):
            continue
        entries = json.loads((Path(info.path) / name).read_text(encoding="utf-8"))
        for e in (entries[0], entries[-1]) if entries else ():
            pt = Path(info.path) / name.rsplit("/", 1)[0] / f"{e['sample_id']}.pt"
            if not pt.is_file():
                raise RuntimeError(f"prepared cache {info.path} is missing {pt}; delete the cache and re-run prepare")


def prepare_chatterbox(rd: RunDir, cfg: RunConfig, rep) -> int:
    model_dir = base_dir()
    vocab = vocab_chars(model_dir / "tokenizer.json")
    cap = max_text_tokens(cfg)
    secs = max_seconds(cfg)
    spec = chatterbox_spec(cap, secs)
    share = max_skip_share(cfg)
    refs = []
    for role, key, splits in (("train", "train", ["train", "val"]), ("eval", "eval", None)):
        ds = cfg.datasets.get(key)
        if ds is None:
            continue
        pi = ensure_prepared(cfg, ds, spec, build_chatterbox(vocab, cap, model_dir, rep, max_seconds=secs), splits=splits,
                             max_skip_share=share)
        check_chatterbox_files(pi)
        refs.append({"role": role, **pi.model_dump()})
    write_prepared_refs(rd, refs)
    return 0


prepare = prepare_chatterbox  # phase handler looked up by phases._dispatch

from .eval import eval_chatterbox as eval  # noqa: E402,A001,F401  (phase handler names looked up by phases._dispatch)
from .export import export_chatterbox as export  # noqa: E402,F401
