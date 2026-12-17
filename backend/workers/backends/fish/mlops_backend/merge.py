"""Merge a LoRA step checkpoint into the start weights and write `checkpoints/final/` as a fish-speech model dir.

merged_state mirrors upstream tools/llama/merge_lora.py at CODE_REVISION, in-process: BaseTransformer.from_pretrained
(base, load_weights=True, lora_config=...) with upstream's own setup_lora (not patch (b): the merge needs fp32 weights
and loralib's merge on eval()), fp32 on CPU; the checkpoint's LoRA weights (state_dict unwrapped, "model." prefix
stripped) are loaded, every LoRA key must be consumed, model.eval() merges, the LoRA keys are dropped.

final/: model.pth (bf16, the dtype the server runs in: half the size) + the start dir's non-weight files (config.json,
tokenizer, codec.pth) + the LoRA checkpoint it came from; no safetensors index (fish-speech would load the base shards
instead of model.pth). torch and fish_speech are imported inside functions only.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from app.core.backend_kit import mark_complete, write_init_meta
from app.core.contract import RunConfig, RunDir

from .code import MODEL_FILES
from .files import link_or_copy
from .overrides import LORA_TARGETS

BACKEND = "fish"
MERGED_FORMAT = "fish-merged"
MODEL_PTH = "model.pth"
LORA_CKPT = "lora.ckpt"


def load_upstream(base: Path, lora: dict):
    """The upstream model with LoRA layers (upstream's setup_lora, even when patches are applied), fp32 on CPU."""
    from fish_speech.models.text2semantic import llama
    from fish_speech.models.text2semantic.lora import LoraConfig

    from .patches import unpatched_setup_lora

    cfg = LoraConfig(r=int(lora["r"]), lora_alpha=float(lora["alpha"]), lora_dropout=float(lora["dropout"]),
                     target_modules=list(LORA_TARGETS))
    current = llama.setup_lora
    llama.setup_lora = unpatched_setup_lora(llama)
    try:
        model = llama.BaseTransformer.from_pretrained(str(base), load_weights=True, lora_config=cfg)
    finally:
        llama.setup_lora = current
    return model.float().cpu()


def _lora_weights(path: Path) -> dict:
    import torch

    ck = torch.load(str(path), map_location="cpu", weights_only=False)  # a Lightning checkpoint (not only tensors)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    return {(k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}


def merged_state(base: Path, lora_ckpt: Path, lora: dict, *, load: Callable | None = None) -> dict:
    """The merged state dict (no LoRA keys) of the start weights at `base` and the LoRA weights in `lora_ckpt`."""
    weights = _lora_weights(Path(lora_ckpt))
    if not any("lora" in k for k in weights):
        raise ValueError(f"{lora_ckpt} has no LoRA weights")
    model = (load or load_upstream)(Path(base), lora)
    res = model.load_state_dict(weights, strict=False)
    unexpected = sorted(res.unexpected_keys)
    missing = sorted(k for k in res.missing_keys if "lora" in k)
    if unexpected or missing:
        raise ValueError(f"LoRA checkpoint {lora_ckpt} does not match the model: unused keys {unexpected[:5]} "
                         f"({len(unexpected)}), LoRA weights missing {missing[:5]} ({len(missing)})")
    model.eval()  # loralib merges B @ A * scaling into each base weight
    unmerged = [n for n, m in model.named_modules() if hasattr(m, "merge_weights") and not getattr(m, "merged", False)]
    if unmerged:
        raise RuntimeError(f"LoRA not merged into {unmerged[:5]} ({len(unmerged)} layers)")
    return {k: v for k, v in model.state_dict().items() if "lora" not in k}


def write_final(rd: RunDir, cfg: RunConfig, base: Path, state: dict, step: int, lora_ckpt: Path) -> Path:
    """checkpoints/final/: model.pth (bf16; tmp + replace), MODEL_FILES linked from `base`, lora.ckpt linked,
    init_meta (fish-merged); `.complete` last."""
    import torch

    bad = [k for k in state if "lora" in k]
    if bad:
        raise ValueError(f"merged state still has lora keys: {bad[:5]}")
    final = rd.checkpoints_dir / "final"
    final.mkdir(parents=True, exist_ok=True)
    (final / ".complete").unlink(missing_ok=True)
    out = {k: (v.detach().to(torch.bfloat16) if v.is_floating_point() else v.detach()).contiguous().cpu()
           for k, v in state.items()}
    tmp = final / (MODEL_PTH + ".tmp")
    torch.save(out, str(tmp))
    del out
    os.replace(tmp, final / MODEL_PTH)
    for name in MODEL_FILES:
        link_or_copy(Path(base) / name, final / name)
    link_or_copy(Path(lora_ckpt), final / LORA_CKPT)
    write_init_meta(final, backend=BACKEND, base_model=cfg.base_model, method="lora", format=MERGED_FORMAT,
                    step=int(step), config=cfg)
    mark_complete(final)
    return final
