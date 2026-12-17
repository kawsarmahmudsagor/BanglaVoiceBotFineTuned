"""apply_patches on fake upstream modules (needs torch; no fish_speech, loralib or lightning)."""
import types

import pytest

torch = pytest.importorskip("torch")

from mlops_backend import patches  # noqa: E402


class FakeLoRALayer:
    def __init__(self):
        self.merge_weights = True


class FakeLoRALinear(torch.nn.Linear, FakeLoRALayer):
    def __init__(self, n):
        torch.nn.Linear.__init__(self, n, n)
        FakeLoRALayer.__init__(self)
        self.lora_A = torch.nn.Parameter(torch.zeros(2, n))
        self.lora_B = torch.nn.Parameter(torch.zeros(n, 2))


def fake_modules():
    calls = []

    def checkpoint(fn, *args, **kw):
        calls.append(kw)
        return fn(*args)

    def setup_lora(model, cfg):
        model[1] = FakeLoRALinear(4)
        for name, p in model.named_parameters():
            p.requires_grad = "lora_" in name

    llama = types.ModuleType("fake_llama")
    llama.checkpoint = checkpoint
    llama.setup_lora = setup_lora

    class TextToSemantic:
        def on_save_checkpoint(self, checkpoint):  # upstream: drops optimizer + scheduler state
            sd = checkpoint["state_dict"]
            if not any("lora" in k for k in sd):
                return
            for k in list(sd):
                if "lora" not in k:
                    sd.pop(k)
            checkpoint.pop("optimizer_states", None)
            checkpoint.pop("lr_schedulers", None)

    lit = types.ModuleType("fake_lit")
    lit.TextToSemantic = TextToSemantic
    lora = types.ModuleType("fake_loralib")
    lora.LoRALayer = FakeLoRALayer
    return llama, lit, lora, calls, setup_lora, checkpoint


def test_checkpoint_forced_non_reentrant():
    llama, lit, lora, calls, _, _ = fake_modules()
    patches.apply_patches(llama, lit, lora)
    assert llama.checkpoint(lambda x: x + 1, 1, use_reentrant=True) == 2
    assert llama.checkpoint(lambda x: x, 1) == 1
    assert [c["use_reentrant"] for c in calls] == [False, False]


def test_setup_lora_casts_frozen_to_bf16_and_disables_merge():
    llama, lit, lora, _, orig_setup, _ = fake_modules()
    patches.apply_patches(llama, lit, lora)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    llama.setup_lora(model, object())
    params = dict(model.named_parameters())
    for name, p in params.items():
        if "lora_" in name:
            assert p.dtype == torch.float32 and p.requires_grad, name
        else:
            assert p.dtype == torch.bfloat16 and not p.requires_grad, name
    assert model[1].merge_weights is False
    assert patches.unpatched_setup_lora(llama) is orig_setup


def test_on_save_keeps_optimizer_state_and_drops_non_lora_keys():
    llama, lit, lora, *_ = fake_modules()
    patches.apply_patches(llama, lit, lora)
    ckpt = {"state_dict": {"model.w.weight": 1, "model.w.lora_A": 2, "model.w.lora_B": 3},
            "optimizer_states": [{"s": 1}], "lr_schedulers": [{"l": 1}], "global_step": 7}
    lit.TextToSemantic().on_save_checkpoint(ckpt)
    assert ckpt == {"state_dict": {"model.w.lora_A": 2, "model.w.lora_B": 3},
                    "optimizer_states": [{"s": 1}], "lr_schedulers": [{"l": 1}], "global_step": 7}
    full = {"state_dict": {"model.w.weight": 1}, "optimizer_states": [1]}
    lit.TextToSemantic().on_save_checkpoint(full)
    assert full == {"state_dict": {"model.w.weight": 1}, "optimizer_states": [1]}
    assert lit.TextToSemantic.strict_loading is False
    assert lit.TextToSemantic().strict_loading is False


def test_idempotent():
    llama, lit, lora, calls, orig_setup, orig_ckpt = fake_modules()
    patches.apply_patches(llama, lit, lora)
    first = (llama.checkpoint, llama.setup_lora, lit.TextToSemantic.on_save_checkpoint)
    patches.apply_patches(llama, lit, lora)
    assert (llama.checkpoint, llama.setup_lora, lit.TextToSemantic.on_save_checkpoint) == first
    assert llama.checkpoint.__wrapped__ is orig_ckpt
    assert patches.unpatched_setup_lora(llama) is orig_setup
    llama.checkpoint(lambda: 0)
    assert calls == [{"use_reentrant": False}]


def test_unpatched_setup_lora_before_patching():
    llama, *_ = fake_modules()
    assert patches.unpatched_setup_lora(llama) is llama.setup_lora
