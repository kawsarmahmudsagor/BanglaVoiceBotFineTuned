"""Chatterbox T3 fine-tuning (methods full and lora) with the HF Trainer, single GPU.

The loss and batches reimplement BosonLab's copy of the kit (Space BosonLab/chatterbox-bangla, revision c684caa,
chatterbox-finetuning/): src/dataset.py ChatterboxDataset.__getitem__ (SOT/EOT, conditioning dropout) and
data_collator_standart, src/model.py ChatterboxTrainerWrapper.forward (emotion_adv 0.5, padding and prompt masks, text CE
+ speech CE), train.py (use_cache off, gradient checkpointing, bf16). Unlike the kit: no vocabulary resize (the
2,530-token tokenizer is used as is), no truncation (prepare already caps text at max_text_tokens and clips at 30 s,
under the kit's 850 speech tokens), a validation loss, and LoRA as an option.

Checkpoints `checkpoints/checkpoint-N/`: the Trainer's save of the T3Loss wrapper (+ optimizer state); init_meta format
`chatterbox-t3` (full) or `chatterbox-lora-adapter` (LoRA: the peft-wrapped T3, not a plain T3). `checkpoints/final/`:
plain T3 weights (LoRA merged) + the base model's other files, format `chatterbox-t3`; LoRA runs also keep `adapter/`.

torch, transformers, safetensors and the kit are imported inside functions only (T3Loss is built on first access).
"""
from __future__ import annotations

import random
import shutil
from functools import cache
from pathlib import Path

from app.core.backend_kit import (
    NanGuard, StopFlag, init_source, latest_checkpoint, mark_complete, write_init_meta,
)
from app.core.backend_kit.runutil import cap_val, stopped_early, total_steps, trainer_args
from app.core.backend_kit.whisper import dataloader_workers
from app.core.contract import RunConfig, RunDir, read_prepared_refs

from .code import base_dir, import_kit
from .files import link_or_copy
from .lora import apply_lora, lora_settings, merged_state

BACKEND = "chatterbox"
CKPT_FORMAT = "chatterbox-t3"
LORA_FORMAT = "chatterbox-lora-adapter"
T3_FILE = "t3_cfg.safetensors"
MODEL_FILES = ("s3gen.safetensors", "ve.safetensors", "tokenizer.json")  # conds.pt is never exported
SOT, EOT = 255, 0  # kit src/config.py start_text_token / stop_text_token
EMOTION_ADV = 0.5  # kit src/model.py:120
IGNORE_ID = -100
COND_DROPOUT = 0.2  # kit src/dataset.py:63 (random.random() < 0.20)
# capabilities.json defaults (as the kit's src/config.py: batch 16, accum 2, save 500, no warmup). No learning_rate
# default: spec §6.4 makes it required (check_hparams).
TRAIN_DEFAULTS = {"batch_size": 16, "grad_accum": 2, "warmup_steps": 0, "save_steps": 500}
LR_REQUIRED = "hparams.learning_rate is required (suggested: 1e-5 for full, 1e-4 for lora)"


# ---- data ----------------------------------------------------------------------------------------------------------

class PtDataset:
    """One prepared split (`<split>/index.json` + `<sample_id>.pt`) as the kit's ChatterboxDataset items
    (src/dataset.py:37-73): text wrapped in SOT/EOT; with probability `cond_dropout` the speaker embedding is
    zeroed and the prompt replaced by a single 0 token. Draws come from a Random seeded with `seed` (in a
    DataLoader worker: with the worker's own seed, so workers draw differently)."""

    def __init__(self, split_dir: Path, cond_dropout: float, seed: int, ids: list[str] | None = None):
        import json

        self.split_dir = Path(split_dir)
        self.cond_dropout = float(cond_dropout)
        self.seed = seed
        if ids is None:
            index = self.split_dir / "index.json"
            ids = [e["sample_id"] for e in json.loads(index.read_text(encoding="utf-8"))] if index.is_file() else []
        self.ids = list(ids)
        self._rng = random.Random(seed)
        self._worker: int | None = None

    def __len__(self) -> int:
        return len(self.ids)

    def select(self, indices) -> PtDataset:
        """Subset (cap_val's interface)."""
        return PtDataset(self.split_dir, self.cond_dropout, self.seed, [self.ids[i] for i in indices])

    def _draw(self) -> float:
        import torch.utils.data

        info = torch.utils.data.get_worker_info()
        if info is not None and info.id != self._worker:
            self._worker = info.id
            self._rng = random.Random(info.seed)
        return self._rng.random()

    def __getitem__(self, idx: int) -> dict:
        import torch

        data = torch.load(self.split_dir / f"{self.ids[idx]}.pt", map_location="cpu", weights_only=True)
        text = data["text_tokens"].long()
        text = torch.cat([torch.tensor([SOT]), text, torch.tensor([EOT])])
        speaker_emb = data["speaker_emb"]
        prompt = data["prompt_tokens"].long()
        if self.cond_dropout > 0 and self._draw() < self.cond_dropout:
            speaker_emb = torch.zeros_like(speaker_emb)
            prompt = torch.zeros(1, dtype=torch.long)
        return {"text_tokens": text, "speech_tokens": data["speech_tokens"].long(), "speaker_emb": speaker_emb,
                "prompt_tokens": prompt}


def collate(batch: list[dict]) -> dict:
    """The kit's data_collator_standart (src/dataset.py:81-106): zero padding, lengths before padding."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    def pad(key):
        return pad_sequence([x[key] for x in batch], batch_first=True, padding_value=0)

    return {
        "text_tokens": pad("text_tokens"),
        "text_token_lens": torch.tensor([len(x["text_tokens"]) for x in batch], dtype=torch.long),
        "speech_tokens": pad("speech_tokens"),
        "speech_token_lens": torch.tensor([len(x["speech_tokens"]) for x in batch], dtype=torch.long),
        "speaker_emb": torch.stack([x["speaker_emb"] for x in batch]),
        "prompt_tokens": pad("prompt_tokens"),
    }


# ---- loss ----------------------------------------------------------------------------------------------------------

@cache
def _t3_loss_class():
    import torch
    import torch.nn.functional as F
    from torch import nn

    def _masked_ce(logits, labels):
        # the kit's mean over valid targets (F.cross_entropy, reduction "mean"), but 0 instead of NaN when a batch
        # has no valid target (e.g. every speech target inside the prompt width)
        total = F.cross_entropy(logits, labels, ignore_index=IGNORE_ID, reduction="sum")
        return total / (labels != IGNORE_ID).sum().clamp(min=1)

    class T3Loss(nn.Module):
        """The kit's ChatterboxTrainerWrapper (src/model.py:82-172) for the HF Trainer: forward returns
        (text CE + speech CE, None). `t3` may be the peft-wrapped T3. `cond_cls` defaults to the kit's T3Cond."""

        def __init__(self, t3, cond_cls=None):
            super().__init__()
            self.t3 = t3
            self.cond_cls = cond_cls if cond_cls is not None else import_kit().T3Cond
            self._parts = {}  # "train" | "val" -> [speech CE sum, text CE sum, n] (detached; no GPU sync per step)

        def pop_parts(self, split):
            """Mean (speech CE, text CE) of the forwards in `split` since the last pop, or None; resets it."""
            p = self._parts.pop(split, None)
            return None if p is None else (float(p[0]) / p[2], float(p[1]) / p[2])

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            # T3.gradient_checkpointing_enable does the same; going to tfmr directly also works through peft's
            # attribute forwarding (PeftModel -> LoraModel -> T3).
            self.t3.tfmr.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

        def forward(self, text_tokens, text_token_lens, speech_tokens, speech_token_lens, speaker_emb, prompt_tokens):
            device = text_tokens.device
            batch_size = text_tokens.size(0)
            emotion_adv = EMOTION_ADV * torch.ones(batch_size, 1, 1, device=device)
            t3_cond = self.cond_cls(speaker_emb=speaker_emb, cond_prompt_speech_tokens=prompt_tokens,
                                    emotion_adv=emotion_adv)
            out = self.t3(t3_cond=t3_cond, text_tokens=text_tokens, text_token_lens=text_token_lens,
                          speech_tokens=speech_tokens, speech_token_lens=speech_token_lens, training=True)

            # speech (model.py:140-156): next-token targets; padding and the prompt width (the batch's padded
            # prompt_tokens width, as data_collator_standart passes no prompt_lens) are ignored
            speech_logits = out.speech_logits[:, :-1, :].transpose(1, 2)
            speech_labels = speech_tokens[:, 1:]
            pos = torch.arange(speech_labels.size(1), device=device)[None, :]
            mask_pad = pos >= (speech_token_lens[:, None] - 1)
            mask_prompt = pos < prompt_tokens.size(1)
            speech_labels = speech_labels.masked_fill(mask_pad | mask_prompt, IGNORE_ID)
            loss_speech = _masked_ce(speech_logits, speech_labels)

            # text (model.py:159-167)
            text_logits = out.text_logits[:, :-1, :].transpose(1, 2)
            text_labels = text_tokens[:, 1:]
            pos = torch.arange(text_labels.size(1), device=device)[None, :]
            text_labels = text_labels.masked_fill(pos >= (text_token_lens[:, None] - 1), IGNORE_ID)
            loss_text = _masked_ce(text_logits, text_labels)

            p = self._parts.setdefault("train" if self.training else "val", [0.0, 0.0, 0])
            p[0] = p[0] + loss_speech.detach()
            p[1] = p[1] + loss_text.detach()
            p[2] += 1
            return (loss_text + loss_speech, None)

    T3Loss.__module__ = __name__
    return T3Loss


def __getattr__(name: str):
    if name == "T3Loss":
        return _t3_loss_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---- model files ---------------------------------------------------------------------------------------------------

TRAINER_FILE = "model.safetensors"  # a step checkpoint's Trainer save of T3Loss: keys prefixed "t3."


def load_t3(path: Path):
    """T3 (T3Config.english_only(), 2,530 text tokens) with the weights of a plain T3 state dict, or of a full run's
    step checkpoint (the Trainer's save of T3Loss, every key prefixed `t3.`: the prefix is stripped); strict."""
    from safetensors.torch import load_file

    state = load_file(str(path))
    if state and all(k.startswith("t3.") for k in state):
        state = {k[len("t3."):]: v for k, v in state.items()}
    kit = import_kit()
    t3 = kit.T3(kit.T3Config.english_only())
    t3.load_state_dict(state, strict=True)
    return t3


def start_weights(rd: RunDir, cfg: RunConfig) -> Path:
    """The T3 weights a run starts from: the warm-start init dir's t3_cfg.safetensors (a `chatterbox-t3` checkpoint,
    e.g. any run's `final`) or, for a full run's step checkpoint (`checkpoint-N/`), its model.safetensors, when
    `init_from` is set, else the base model's. A resume starts from the same weights and the Trainer then loads
    its own checkpoint."""
    choice = init_source(cfg.model_copy(update={"resume": False}), rd)
    if choice is None:
        return base_dir() / T3_FILE
    fmt = (choice.meta or {}).get("format")
    if fmt == LORA_FORMAT:
        raise ValueError(f"init checkpoint is a LoRA adapter checkpoint; use 'final' (format {fmt})")
    if fmt != CKPT_FORMAT:
        raise ValueError(f"unsupported init checkpoint format '{fmt}' for backend {BACKEND}: only {CKPT_FORMAT} "
                         "checkpoints can be used")
    for name in (T3_FILE, TRAINER_FILE):
        if (choice.path / name).is_file():
            return choice.path / name
    raise FileNotFoundError(f"init checkpoint {choice.path} has neither {T3_FILE} nor {TRAINER_FILE}")


def method_type(cfg: RunConfig) -> str:
    return str(cfg.method.get("type", "full"))


def write_ckpt_meta(ckpt_dir: Path, cfg: RunConfig, step: int) -> None:
    fmt = LORA_FORMAT if method_type(cfg) == "lora" else CKPT_FORMAT
    write_init_meta(ckpt_dir, backend=BACKEND, base_model=cfg.base_model, method=method_type(cfg), format=fmt,
                    step=step, config=cfg)


def write_final(rd: RunDir, cfg: RunConfig, t3_state: dict, step: int, adapter_dir: Path | None) -> Path:
    """`checkpoints/final/`: t3_cfg.safetensors (plain T3 keys), the base model's other files (hard links where
    possible), `adapter/` for LoRA runs, init_meta.json (`chatterbox-t3`); `.complete` last."""
    import os

    from safetensors.torch import save_file

    bad = [k for k in t3_state if k.startswith("t3.")]
    if bad:
        raise ValueError(f"T3 state dict has wrapper-prefixed keys (t3.): {bad[:5]}")
    final = rd.checkpoints_dir / "final"
    final.mkdir(parents=True, exist_ok=True)
    (final / ".complete").unlink(missing_ok=True)
    tmp = final / (T3_FILE + ".tmp")
    save_file({k: v.detach().contiguous().cpu() for k, v in t3_state.items()}, str(tmp))
    os.replace(tmp, final / T3_FILE)
    base = base_dir()
    for name in MODEL_FILES:
        link_or_copy(base / name, final / name)
    shutil.rmtree(final / "adapter", ignore_errors=True)
    if adapter_dir is not None:
        shutil.copytree(adapter_dir, final / "adapter")
    write_init_meta(final, backend=BACKEND, base_model=cfg.base_model, method=method_type(cfg), format=CKPT_FORMAT,
                    step=step, config=cfg)
    mark_complete(final)
    return final


# ---- run-level helpers ---------------------------------------------------------------------------------------------

def prepared_dir(rd: RunDir, role: str = "train") -> Path:
    ref = next((r for r in read_prepared_refs(rd) if r.get("role") == role), None)
    if ref is None:
        raise RuntimeError(f"no prepared {role} dataset (prepared_refs.json has no {role} entry)")
    return Path(ref["path"])


def check_hparams(cfg: RunConfig) -> None:
    """Config errors that must stop a run before any model loads (raised as ValueError: the backend_kit main
    loop writes it to the run status and exits 1)."""
    if cfg.hparams.get("learning_rate") is None:
        raise ValueError(LR_REQUIRED)


def _with_defaults(cfg: RunConfig) -> RunConfig:
    return cfg.model_copy(update={"hparams": {**TRAIN_DEFAULTS, **cfg.hparams}})


def train_total_steps(cfg: RunConfig, rd: RunDir) -> int:
    return total_steps(_with_defaults(cfg), rd)


def chatterbox_trainer_args(cfg: RunConfig, rd: RunDir) -> dict:
    """TrainingArguments kwargs: the platform's (bf16, report_to [], eval at every save, keep_checkpoints) with this
    backend's defaults, save_steps from hparams, AdamW, gradient checkpointing without reentrancy (LoRA freezes the
    inputs of the checkpointed blocks), and the eval loss taken from T3Loss's output."""
    hcfg = _with_defaults(cfg)
    args = trainer_args(hcfg, rd, "adamw_torch")
    save = int(hcfg.hparams["save_steps"])
    args.update({
        "save_steps": save,
        "eval_steps": save,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        # prediction_step computes the loss only when the batch "has labels": speech_tokens stands for them
        "label_names": ["speech_tokens"],
        "prediction_loss_only": True,
        "dataloader_num_workers": dataloader_workers(),
    })
    return args


def hf_trainer():
    """(Trainer, TrainingArguments) classes."""
    from transformers import Trainer, TrainingArguments

    return Trainer, TrainingArguments


def train_device() -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Chatterbox fine-tuning needs a CUDA GPU")
    return "cuda"


# ---- train ---------------------------------------------------------------------------------------------------------

def rng_safe_globals():
    """Context in which a bare torch.load accepts the numpy RNG state of a Trainer checkpoint (rng_state.pth).

    transformers 4.46 calls torch.load(rng_file) without weights_only; torch >= 2.6 defaults to weights_only=True and
    refuses the numpy arrays in it, so resume_from_checkpoint failed. Allowlists only numpy's array/dtype rebuilders.
    """
    import numpy as np
    import torch

    return torch.serialization.safe_globals(
        [np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))])


def loss_parts_callback(model, rep):
    """TrainerCallback writing train/val `speech_loss` and `text_loss` next to the summed `loss`. The text CE is
    an auxiliary that falls to ~0 once the transcripts are memorised; the speech CE is what the voice depends on."""
    from transformers import TrainerCallback

    class LossParts(TrainerCallback):
        def _emit(self, step, split):
            parts = model.pop_parts(split)
            if parts is not None:
                rep.metric(step, split, "speech_loss", parts[0])
                rep.metric(step, split, "text_loss", parts[1])

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                self._emit(state.global_step, "train")

        def on_evaluate(self, args, state, control, **kwargs):
            self._emit(state.global_step, "val")

    return LossParts()


def train_chatterbox(rd: RunDir, cfg: RunConfig, rep) -> int:
    """0 = finished (`final/` complete), 143 = stopped early (a complete checkpoint was saved; resume continues)."""
    from app.core.backend_kit.hf import MetaContractCallback

    check_hparams(cfg)
    Trainer, TrainingArguments = hf_trainer()
    stop = StopFlag().install()
    device = train_device()
    t3 = load_t3(start_weights(rd, cfg))
    t3.hp.use_cache = False  # kit train.py:64-67
    t3.tfmr.config.use_cache = False
    base_keys = set(t3.state_dict())
    lora = method_type(cfg) == "lora"
    if lora:  # built before the Trainer, so a resumed checkpoint's peft keys match
        model_t3 = apply_lora(t3, lora_settings(cfg.method))
    else:
        t3.requires_grad_(True)
        model_t3 = t3
    model_t3.to(device).train()

    prepared = prepared_dir(rd, "train")
    train_ds = PtDataset(prepared / "train", float(cfg.hparams.get("cond_dropout", COND_DROPOUT)), cfg.seed)
    if len(train_ds) == 0:
        raise RuntimeError(f"prepared train split is empty ({prepared / 'train'})")
    val_ds = cap_val(PtDataset(prepared / "val", 0.0, cfg.seed), cfg)
    args = chatterbox_trainer_args(cfg, rd)
    if len(val_ds) == 0:
        args["eval_strategy"] = "no"
        val_ds = None
    loss_model = _t3_loss_class()(model_t3)
    trainer = Trainer(
        model=loss_model, args=TrainingArguments(**args), train_dataset=train_ds,
        eval_dataset=val_ds, data_collator=collate,
        callbacks=[MetaContractCallback(rep, stop, NanGuard(), train_total_steps(cfg, rd),
                                        lambda d, step: write_ckpt_meta(d, cfg, step)),
                   loss_parts_callback(loss_model, rep)],
    )
    last = latest_checkpoint(rd) if cfg.resume else None
    with rng_safe_globals():  # resume reloads checkpoint-N/rng_state.pth
        trainer.train(resume_from_checkpoint=str(last) if last else None)
    if stopped_early(stop, trainer):
        return 143
    step = int(trainer.state.global_step)
    if val_ds is not None and step % args["eval_steps"] != 0:
        trainer.evaluate()  # the last save was before the end: log the final val loss too

    if not lora:
        write_final(rd, cfg, t3.state_dict(), step, None)
        return 0
    work = rd.path / "work" / "chatterbox-adapter"
    shutil.rmtree(work, ignore_errors=True)
    model_t3.save_pretrained(str(work))  # before merging: merge_and_unload removes the adapter layers
    write_final(rd, cfg, merged_state(model_t3, base_keys), step, work)
    shutil.rmtree(work, ignore_errors=True)
    return 0
