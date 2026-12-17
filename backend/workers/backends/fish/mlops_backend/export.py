"""Fish export: `fish-dir` = the merged model dir the voice agent's fish server loads (--llama-checkpoint-path the dir,
--decoder-checkpoint-path its codec.pth): final/{config.json, model.pth, tokenizer files, codec.pth} (hard links where
possible) + the train refs/. The LoRA checkpoint is not exported. Checked before it is listed: config.json and codec.pth
exist, model.pth has weights and no LoRA keys. torch is imported inside functions only."""
from __future__ import annotations

import shutil
from pathlib import Path

from app.core.backend_kit import export_all
from app.core.backend_kit.runutil import dir_artifact
from app.core.contract import RunConfig, RunDir

from .code import MODEL_FILES
from .files import link_or_copy
from .merge import MODEL_PTH
from .train import prepared_dir

FORMAT = "fish-dir"
SERVE_WITH = "fish"


def _require_final(rd: RunDir) -> Path:
    final = rd.checkpoints_dir / "final"
    if not (final / ".complete").exists():
        raise RuntimeError(f"no completed final checkpoint at {final}")
    return final


def _pth_keys(path: Path) -> list[str]:
    import torch

    # mmap: only the key index is read, not the ~9 GB of weights
    return list(torch.load(str(path), map_location="cpu", mmap=True, weights_only=True).keys())


def check_export(d: Path) -> None:
    d = Path(d)
    for name in ("config.json", "codec.pth", MODEL_PTH):
        if not (d / name).is_file():
            raise FileNotFoundError(f"{d / name} is missing")
    keys = _pth_keys(d / MODEL_PTH)
    if not keys:
        raise ValueError(f"{d / MODEL_PTH} has no weights")
    lora = [k for k in keys if "lora" in k]
    if lora:
        raise ValueError(f"{d / MODEL_PTH} still has lora keys (not merged): {lora[:5]}")


def fish_exporters(rd: RunDir, cfg: RunConfig) -> dict:
    def fish_dir(out: Path):
        final = _require_final(rd)
        check_export(final)
        for name in (*MODEL_FILES, MODEL_PTH):
            link_or_copy(final / name, out / name)
        refs = prepared_dir(rd, "train") / "refs"
        if refs.is_dir():
            shutil.copytree(refs, out / "refs")
        return [dir_artifact(rd, FORMAT, out, SERVE_WITH)]

    return {FORMAT: fish_dir}


def export_fish(rd: RunDir, cfg: RunConfig, rep) -> int:
    return export_all(rd, cfg, rep, fish_exporters(rd, cfg))
