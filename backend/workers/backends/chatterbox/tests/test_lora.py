import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")

from torch import nn  # noqa: E402

from mlops_backend import lora  # noqa: E402


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(4, 4)


class _Tfmr(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Layer()])


class _Cond(nn.Module):
    def __init__(self):
        super().__init__()
        self.spkr_enc = nn.Linear(4, 4)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.tfmr = _Tfmr()
        self.cond_enc = _Cond()
        self.text_emb = nn.Embedding(8, 4)


def test_defaults_and_override():
    s = lora.lora_settings({"type": "lora", "lora": {"r": 8}})
    assert s["r"] == 8
    assert s["alpha"] == 64 and s["dropout"] == 0.05
    assert s["modules_to_save"] == []
    assert "spkr_enc" in s["target_modules"]
    assert lora.lora_settings({})["r"] == 32


def test_typo_rejected_with_valid_names():
    s = lora.lora_settings({"lora": {"target_modules": ["q_prj"]}})
    with pytest.raises(ValueError) as e:
        lora.check_names(Tiny(), s)
    assert "q_prj" in str(e.value) and "q_proj" in str(e.value)


def test_suffix_match_like_peft():
    s = lora.lora_settings({"lora": {"target_modules": ["spkr_enc"]}})
    lora.check_names(Tiny(), s)


def test_only_adapters_train():
    s = lora.lora_settings({"lora": {"target_modules": ["q_proj", "spkr_enc"]}})
    m = lora.apply_lora(Tiny(), s)
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)


def test_merge_returns_base_keys():
    s = lora.lora_settings({"lora": {"target_modules": ["q_proj", "spkr_enc"]}})
    base = set(Tiny().state_dict().keys())
    m = lora.apply_lora(Tiny(), s)
    merged = lora.merged_state(m, base)
    assert set(merged) == base
    assert not any(k.startswith("t3.") or "lora_" in k for k in merged)


def test_merge_key_mismatch_raises():
    s = lora.lora_settings({"lora": {"target_modules": ["q_proj"]}})
    m = lora.apply_lora(Tiny(), s)
    with pytest.raises(ValueError):
        lora.merged_state(m, {"bogus.weight"})
