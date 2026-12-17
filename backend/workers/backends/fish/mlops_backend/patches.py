"""In-process fixes to upstream fish-speech (no file under .upstream/ is edited). Applied by the train runner before the
model is built; each fix is needed to fit S2 Pro LoRA training on one 32 GB card or to resume it:

(a) llama.checkpoint: upstream calls torch.utils.checkpoint with use_reentrant=True; with every base weight frozen the
    reentrant variant sees no input that requires grad and the LoRA weights get no gradient (and it keeps more
    activations alive). Forced to use_reentrant=False.
(b) llama.setup_lora: upstream leaves the frozen base weights in fp32 (bf16-mixed only autocasts the matmuls): 4.4B x
    4 bytes does not fit next to the activations. Frozen parameters are cast to bf16 (LoRA weights stay fp32), and
    every loralib layer gets merge_weights=False so model.eval() (validation) does not merge LoRA into the bf16 base.
(c) lit_module.TextToSemantic.on_save_checkpoint: upstream drops optimizer and scheduler state from LoRA checkpoints,
    so a resume restarts AdamW and the warmup. Keep both (still saving only the LoRA weights), and set
    strict_loading = False so trainer.fit(ckpt_path=...) accepts a state dict with LoRA keys only.

torch is imported inside functions only.
"""
from __future__ import annotations

import functools

_MARK = "_fish_platform_patch"


def _patched(fn) -> bool:
    return bool(getattr(fn, _MARK, False))


def _wrap(new, orig):
    functools.update_wrapper(new, orig)  # sets __wrapped__ = orig
    setattr(new, _MARK, True)
    return new


def _patch_checkpoint(llama_mod) -> None:
    orig = llama_mod.checkpoint
    if _patched(orig):
        return

    def checkpoint(*args, **kwargs):
        kwargs["use_reentrant"] = False
        return orig(*args, **kwargs)

    llama_mod.checkpoint = _wrap(checkpoint, orig)


def _patch_setup_lora(llama_mod, lora_mod) -> None:
    orig = llama_mod.setup_lora
    if _patched(orig):
        return

    def setup_lora(model, lora_config):
        import torch

        orig(model, lora_config)
        for p in model.parameters():
            if not p.requires_grad and p.is_floating_point():
                p.data = p.data.to(torch.bfloat16)
        for m in model.modules():
            if isinstance(m, lora_mod.LoRALayer):
                m.merge_weights = False

    llama_mod.setup_lora = _wrap(setup_lora, orig)


def _patch_lit_module(lit_mod) -> None:
    cls = lit_mod.TextToSemantic
    orig = cls.on_save_checkpoint
    if not _patched(orig):
        def on_save_checkpoint(self, checkpoint):
            state_dict = checkpoint["state_dict"]
            if not any("lora" in name for name in state_dict):
                return
            for name in list(state_dict):
                if "lora" not in name:
                    state_dict.pop(name)
            # optimizer_states and lr_schedulers are kept (upstream pops them): resume continues AdamW + schedule

        cls.on_save_checkpoint = _wrap(on_save_checkpoint, orig)
    cls.strict_loading = False  # LoRA-only checkpoints load into the full model on resume


def apply_patches(llama_mod=None, lit_mod=None, lora_mod=None) -> None:
    """Apply (a), (b), (c). Idempotent. The defaults import the upstream modules and loralib."""
    if llama_mod is None:
        from fish_speech.models.text2semantic import llama as llama_mod
    if lit_mod is None:
        from fish_speech.models.text2semantic import lit_module as lit_mod
    if lora_mod is None:
        import loralib as lora_mod
    _patch_checkpoint(llama_mod)
    _patch_setup_lora(llama_mod, lora_mod)
    _patch_lit_module(lit_mod)


def unpatched_setup_lora(llama_mod=None):
    """Upstream's setup_lora without fix (b): the LoRA merge needs fp32 weights and loralib's merge on eval()."""
    if llama_mod is None:
        from fish_speech.models.text2semantic import llama as llama_mod
    fn = llama_mod.setup_lora
    return fn.__wrapped__ if _patched(fn) else fn
