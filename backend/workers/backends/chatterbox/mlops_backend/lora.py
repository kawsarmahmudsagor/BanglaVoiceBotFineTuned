"""LoRA helpers for the T3 model: settings, name validation, apply, merge.

peft and torch are imported inside functions so this module stays light.
"""

LORA_DEFAULTS = {
    "r": 32,
    "alpha": 64,
    "dropout": 0.05,
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj", "spkr_enc",
    ],
    "modules_to_save": [],
}


def lora_settings(method: dict) -> dict:
    """Defaults overlaid with method["lora"]."""
    return {**LORA_DEFAULTS, **(method.get("lora") or {})}


def module_names(model) -> list[str]:
    from torch import nn

    return sorted(
        n for n, m in model.named_modules() if isinstance(m, (nn.Linear, nn.Embedding))
    )


def check_names(model, settings: dict) -> None:
    """Reject names that match no module (peft rule: exact or dotted suffix)."""
    names = module_names(model)
    for field in ("target_modules", "modules_to_save"):
        for x in settings.get(field) or []:
            if not any(n == x or n.endswith("." + x) for n in names):
                raise ValueError(
                    f"LoRA {field} {x} matches no T3 module; valid names: {', '.join(names)}"
                )


def apply_lora(t3, settings: dict):
    import peft

    try:  # peft reads torch.distributed.tensor without importing it
        import torch.distributed.tensor  # noqa: F401
    except ImportError:
        pass
    check_names(t3, settings)
    cfg = peft.LoraConfig(
        r=settings["r"],
        lora_alpha=settings["alpha"],
        lora_dropout=settings["dropout"],
        target_modules=list(settings["target_modules"]),
        modules_to_save=list(settings["modules_to_save"]) or None,
    )
    return peft.get_peft_model(t3, cfg)


def merged_state(peft_t3, base_keys: set[str]) -> dict:
    """Merged state dict with exactly the base model's keys."""
    state = peft_t3.merge_and_unload().state_dict()
    keys = set(state)
    if keys != base_keys:
        extra = sorted(keys - base_keys)[:5]
        missing = sorted(base_keys - keys)[:5]
        raise ValueError(f"merged LoRA keys differ from base: extra {extra}, missing {missing}")
    return state
