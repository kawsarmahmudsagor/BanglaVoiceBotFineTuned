"""In-process upstream training: compose upstream's Hydra config text2semantic_finetune with the platform overrides,
instantiate the datamodule, the TextToSemantic module and a Lightning Trainer (platform callbacks only, no logger, no
upstream checkpointing) and call fit. Mirrors fish_speech/train.py at CODE_REVISION without its auto-resume (the
platform passes ckpt_path), loggers or upstream callbacks. The three upstream fixes (patches.py) are applied first.

The config needs no custom OmegaConf resolver (train.py registers "eval"; text2semantic_finetune does not use it).
torch, hydra, lightning and fish_speech are imported inside functions only.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from .code import upstream_dir
from .patches import apply_patches

CONFIG_NAME = "text2semantic_finetune"


def compose_config(overrides: list[str], config_dir: Path | None = None):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    config_dir = Path(config_dir) if config_dir is not None else upstream_dir() / "fish_speech" / "configs"
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir.resolve()), version_base="1.3"):
        return compose(config_name=CONFIG_NAME, overrides=list(overrides))


def _hydra_instantiate(node, **kwargs):
    from hydra.utils import instantiate

    return instantiate(node, **kwargs)


def _setup(cfg) -> None:
    """As upstream train.py: TF32 matmuls, and the seed when the config has one."""
    import lightning as L
    import torch

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    seed = cfg.get("seed")
    if seed is not None:
        L.seed_everything(int(seed), workers=False)


def fit(overrides: list[str], callbacks: list, ckpt_path: Path | str | None = None, *, compose=None,
        instantiate=None):
    """Returns (trainer, model) after trainer.fit. cwd is the fish-speech checkout during the call (upstream resolves
    some paths relative to it)."""
    up = upstream_dir()
    if str(up) not in sys.path:
        sys.path.insert(0, str(up))
    apply_patches()
    cfg = (compose or compose_config)(list(overrides))
    instantiate = instantiate or _hydra_instantiate
    prev = os.getcwd()
    os.chdir(up)
    try:
        _setup(cfg)
        datamodule = instantiate(cfg.data)
        model = instantiate(cfg.model)
        trainer = instantiate(cfg.trainer, callbacks=list(callbacks), logger=False, enable_checkpointing=False)
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=str(ckpt_path) if ckpt_path else None)
    finally:
        os.chdir(prev)
    return trainer, model
