"""Hydra overrides that turn upstream's text2semantic_finetune config into a platform run (pure: no hydra import).

Checked against fish-speech at CODE_REVISION (fish_speech/configs/{base,text2semantic_finetune}.yaml, lora/r_8_alpha_16):
- tokenizer.model_path: upstream points at ${pretrained_ckpt_path}/tokenizer.tiktoken; S2 Pro's FishTokenizer is a HF
  AutoTokenizer over the model dir (tokenizer.json), so it is the model dir itself.
- trainer.val_check_interval counts batches (micro-batches), not optimizer steps: save_steps x grad_accum.
- trainer.strategy: base.yaml's DDPStrategy (nccl) is replaced by "auto" on one device.
- The upstream ModelCheckpoint and TensorBoard logger are removed: the platform callback writes checkpoints and metrics.
- There are no epochs: the train dataset is an infinite iterable, max_steps decides the run length.
"""
from __future__ import annotations

from pathlib import Path

from app.core.contract import RunConfig

# capabilities.json defaults (a test keeps them equal)
TRAIN_DEFAULTS = {"learning_rate": 1e-4, "max_steps": 1000, "batch_size": 2, "grad_accum": 2, "warmup_steps": 100,
                  "save_steps": 250, "keep_checkpoints": 2, "max_length": 4096}
LORA_DEFAULTS = {"r": 8, "alpha": 16, "dropout": 0.01}
LORA_PRESET = "r_8_alpha_16"  # fish_speech/configs/lora/: target_modules [attention, mlp]; r/alpha/dropout overridden
LORA_TARGETS = ("attention", "mlp")  # the preset's target_modules (LoraConfig's own default adds embeddings, output)


def train_hparams(cfg: RunConfig) -> dict:
    """hparams with the backend defaults for every key that is unset (or null)."""
    return {**TRAIN_DEFAULTS, **{k: v for k, v in cfg.hparams.items() if v is not None}}


def lora_settings(method: dict) -> dict:
    """{r, alpha, dropout}: defaults overlaid with method["lora"]."""
    return {**LORA_DEFAULTS, **(method.get("lora") or {})}


def _q(value) -> str:
    """A Hydra override value as a quoted string (paths may hold characters the override grammar reserves)."""
    s = value.as_posix() if isinstance(value, Path) else str(value)
    return "'" + s.replace("'", "\\'") + "'"


def fish_overrides(cfg: RunConfig, *, pretrained: Path, train_protos: Path, val_protos: Path | None,
                   work: Path) -> list[str]:
    hp = train_hparams(cfg)
    lora = lora_settings(cfg.method)
    accum = int(hp["grad_accum"])
    ov = [
        f"pretrained_ckpt_path={_q(pretrained)}",
        "tokenizer.model_path=${pretrained_ckpt_path}",
        f"train_dataset.proto_files=[{_q(train_protos)}]",
    ]
    if val_protos is not None:
        ov.append(f"val_dataset.proto_files=[{_q(val_protos)}]")
    else:  # upstream instantiates the val dataset regardless; Lightning then runs no validation
        ov += [f"val_dataset.proto_files=[{_q(train_protos)}]", "trainer.limit_val_batches=0"]
    ov += [
        f"max_length={int(hp['max_length'])}",
        f"data.batch_size={int(hp['batch_size'])}",
        f"trainer.accumulate_grad_batches={accum}",
        f"trainer.max_steps={int(hp['max_steps'])}",
        f"trainer.val_check_interval={int(hp['save_steps']) * accum}",
        "trainer.devices=1",
        "trainer.strategy=auto",
        f"model.optimizer.lr={float(hp['learning_rate'])!r}",
        f"model.lr_scheduler.lr_lambda.num_warmup_steps={int(hp['warmup_steps'])}",
        f"+lora@model.model.lora_config={LORA_PRESET}",
        f"model.model.lora_config.r={int(lora['r'])}",
        f"model.model.lora_config.lora_alpha={int(lora['alpha'])}",
        f"model.model.lora_config.lora_dropout={float(lora['dropout'])!r}",
        f"paths.run_dir={_q(work)}",
        "project=fish",
        "~callbacks.model_checkpoint",
        "~logger",
        f"++seed={int(cfg.seed)}",
    ]
    return ov
