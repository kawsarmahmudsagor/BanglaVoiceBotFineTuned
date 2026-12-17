"""Fish S2 Pro LoRA training (one GPU) through upstream's Lightning module (runner.py) with the platform callback.

Checkpoints `checkpoints/checkpoint-N/lora.ckpt`: Lightning checkpoints of the LoRA weights only, with optimizer and
scheduler state (patch (c)), init_meta format `fish-lora`; `trainer.fit(ckpt_path=...)` resumes them at step N. They
are not warm-start sources (the platform refuses them; use `final`). `checkpoints/final/`: the LoRA merged into the
start weights (merge.py), format `fish-merged`.

torch, lightning and fish_speech are imported inside functions only.
"""
from __future__ import annotations

import os
from pathlib import Path

from app.core.backend_kit import (
    StopFlag, init_source, keep_checkpoints, latest_checkpoint, mark_complete, prune_checkpoints, write_init_meta,
)
from app.core.contract import RunConfig, RunDir, read_prepared_refs

from . import runner
from .callback import make_platform_callback
from .code import base_dir
from .overrides import fish_overrides, lora_settings, train_hparams

BACKEND = "fish"
LORA_FORMAT = "fish-lora"
MERGED_FORMAT = "fish-merged"
LORA_CKPT = "lora.ckpt"
STEP_PATTERN = r"checkpoint-(\d+)"
ALLOC_CONF = "expandable_segments:True"  # fragmentation at max_length 4096 otherwise OOMs on the 32 GB card


def step_dir(rd: RunDir, step: int) -> Path:
    return rd.checkpoints_dir / f"checkpoint-{int(step)}"


def write_step_ckpt(rd: RunDir, cfg: RunConfig, trainer, step: int) -> Path:
    """checkpoints/checkpoint-<step>/lora.ckpt (trainer.save_checkpoint), init_meta (fish-lora), .complete last; then
    older step checkpoints beyond keep_checkpoints are pruned."""
    d = step_dir(rd, step)
    d.mkdir(parents=True, exist_ok=True)
    (d / ".complete").unlink(missing_ok=True)
    trainer.save_checkpoint(str(d / LORA_CKPT))
    write_init_meta(d, backend=BACKEND, base_model=cfg.base_model, method="lora", format=LORA_FORMAT, step=int(step),
                    config=cfg)
    mark_complete(d)
    prune_checkpoints(rd.checkpoints_dir, STEP_PATTERN, keep_checkpoints(train_hparams(cfg)))
    return d


def start_weights(rd: RunDir, cfg: RunConfig) -> Path:
    """The model dir a run starts from: the base snapshot, or the warm-start init dir (a `fish-merged` checkpoint,
    i.e. another run's `final`). A resume starts from the same weights; its LoRA checkpoint goes to trainer.fit."""
    choice = init_source(cfg.model_copy(update={"resume": False}), rd)
    if choice is None:
        return base_dir()
    fmt = (choice.meta or {}).get("format")
    if fmt == LORA_FORMAT:
        raise ValueError("init checkpoint is a LoRA checkpoint; use 'final'")
    if fmt != MERGED_FORMAT:
        raise ValueError(f"unsupported init checkpoint format '{fmt}' for backend {BACKEND}: only {MERGED_FORMAT} "
                         "checkpoints can be used")
    return choice.path


def prepared_dir(rd: RunDir, role: str = "train") -> Path:
    ref = next((r for r in read_prepared_refs(rd) if r.get("role") == role), None)
    if ref is None:
        raise RuntimeError(f"no prepared {role} dataset (prepared_refs.json has no {role} entry)")
    return Path(ref["path"])


def _protos(d: Path) -> bool:
    return d.is_dir() and any(d.glob("*.protos"))


def require_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Fish S2 Pro fine-tuning needs a CUDA GPU")


def free_memory() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _write_final(rd: RunDir, cfg: RunConfig, base: Path, lora_ckpt: Path, step: int) -> Path:
    from .merge import merged_state, write_final

    state = merged_state(base, lora_ckpt, lora_settings(cfg.method))
    return write_final(rd, cfg, base, state, step, lora_ckpt)


def train_fish(rd: RunDir, cfg: RunConfig, rep) -> int:
    """0 = finished (`final/` complete), 143 = stopped early (a complete step checkpoint was saved; resume continues)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", ALLOC_CONF)  # before the first CUDA allocation
    stop = StopFlag().install()
    require_cuda()
    hp = train_hparams(cfg)
    start = start_weights(rd, cfg)
    prepared = prepared_dir(rd, "train")
    train_protos, val_protos = prepared / "train" / "protos", prepared / "val" / "protos"
    if not _protos(train_protos):
        raise RuntimeError(f"no .protos files in {train_protos}; re-run prepare")
    work = rd.path / "work" / "fish"
    work.mkdir(parents=True, exist_ok=True)
    overrides = fish_overrides(cfg, pretrained=start, train_protos=train_protos,
                               val_protos=val_protos if _protos(val_protos) else None, work=work)
    total = int(hp["max_steps"])
    callback = make_platform_callback(rep, stop, total, lambda trainer, step: write_step_ckpt(rd, cfg, trainer, step),
                                      int(hp["save_steps"]))
    last = latest_checkpoint(rd) if cfg.resume else None
    ckpt_path = last / LORA_CKPT if last is not None and (last / LORA_CKPT).is_file() else None

    trainer, model = runner.fit(overrides, [callback], ckpt_path)
    step = int(trainer.global_step)
    if stop.requested and step < total:
        return 143
    d = step_dir(rd, step)
    if not ((d / ".complete").exists() and (d / LORA_CKPT).is_file()):
        d = write_step_ckpt(rd, cfg, trainer, step)
    del trainer, model
    free_memory()  # the merge runs on CPU; give back the GPU first
    _write_final(rd, cfg, start, d / LORA_CKPT, step)
    return 0
