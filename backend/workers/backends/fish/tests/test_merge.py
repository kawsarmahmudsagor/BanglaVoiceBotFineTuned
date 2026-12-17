"""LoRA merge into a fish-speech checkpoint dir (CPU torch; the model loader is faked, no fish_speech or loralib)."""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from app.core.backend_kit import read_init_meta  # noqa: E402
from app.core.contract import read_config  # noqa: E402

from mlops_backend import merge  # noqa: E402
from mlops_backend.code import MODEL_FILES  # noqa: E402

MODEL = "fishaudio/s2-pro"
LORA = {"r": 2, "alpha": 4, "dropout": 0.0}


class FakeLoRALinear(nn.Linear):
    """loralib.Linear's merge-on-eval: weight += B @ A * scaling when switching to eval with merge_weights."""

    def __init__(self, n, r=2, alpha=4, merge_weights=True):
        super().__init__(n, n, bias=False)
        self.lora_A = nn.Parameter(torch.zeros(r, n))
        self.lora_B = nn.Parameter(torch.zeros(n, r))
        self.scaling = alpha / r
        self.merge_weights = merge_weights
        self.merged = False

    def train(self, mode=True):
        super().train(mode)
        if not mode and self.merge_weights and not self.merged:
            self.weight.data += (self.lora_B @ self.lora_A) * self.scaling
            self.merged = True
        return self


class Tiny(nn.Module):
    def __init__(self, merge_weights=True):
        super().__init__()
        self.layers = nn.ModuleList([FakeLoRALinear(3, merge_weights=merge_weights)])
        self.norm = nn.LayerNorm(3)


def _ckpt(tmp_path, sd, wrap=True):
    p = tmp_path / "lora.ckpt"
    torch.save({"state_dict": sd, "optimizer_states": [{}], "global_step": 5} if wrap else sd, p)
    return p


def _lora_sd(prefix="model."):
    return {f"{prefix}layers.0.lora_A": torch.ones(2, 3), f"{prefix}layers.0.lora_B": torch.ones(3, 2)}


def test_merged_state_merges_and_drops_lora_keys(tmp_path):
    seen = {}
    model = Tiny()
    base_w = model.layers[0].weight.detach().clone()

    def load(base, lora):
        seen.update(base=base, lora=lora)
        return model

    state = merge.merged_state(tmp_path / "base", _ckpt(tmp_path, _lora_sd()), LORA, load=load)
    assert seen == {"base": tmp_path / "base", "lora": LORA}
    assert set(state) == {"layers.0.weight", "norm.weight", "norm.bias"}
    assert torch.allclose(state["layers.0.weight"], base_w + 2.0 * torch.full((3, 3), 2.0))  # B@A = 2s, scaling 2
    assert not model.training


def test_merged_state_with_real_loralib_layers(tmp_path):
    loralib = pytest.importorskip("loralib")

    class Real(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([loralib.Linear(3, 3, r=2, lora_alpha=4, bias=False)])

    model = Real()
    w = model.layers[0].weight.detach().clone()
    state = merge.merged_state(tmp_path, _ckpt(tmp_path, _lora_sd()), LORA, load=lambda b, l: model)
    assert set(state) == {"layers.0.weight"}
    assert torch.allclose(state["layers.0.weight"], w + torch.ones(3, 2) @ torch.ones(2, 3) * 2.0)


def test_merged_state_accepts_a_bare_state_dict_without_prefix(tmp_path):
    state = merge.merged_state(tmp_path, _ckpt(tmp_path, _lora_sd(prefix=""), wrap=False), LORA, load=lambda b, l: Tiny())
    assert "layers.0.weight" in state and not any("lora" in k for k in state)


def test_merged_state_requires_every_lora_key_consumed(tmp_path):
    sd = {**_lora_sd(), "model.layers.9.lora_A": torch.ones(2, 3)}
    with pytest.raises(ValueError, match="layers.9.lora_A"):
        merge.merged_state(tmp_path, _ckpt(tmp_path, sd), LORA, load=lambda b, l: Tiny())


def test_merged_state_requires_every_model_lora_weight(tmp_path):
    sd = {"model.layers.0.lora_A": torch.ones(2, 3)}
    with pytest.raises(ValueError, match="layers.0.lora_B"):
        merge.merged_state(tmp_path, _ckpt(tmp_path, sd), LORA, load=lambda b, l: Tiny())


def test_merged_state_refuses_a_checkpoint_without_lora_weights(tmp_path):
    with pytest.raises(ValueError, match="no LoRA weights"):
        merge.merged_state(tmp_path, _ckpt(tmp_path, {"model.norm.weight": torch.ones(3)}), LORA,
                           load=lambda b, l: Tiny())


def test_merged_state_fails_when_lora_did_not_merge(tmp_path):
    # e.g. the bf16 patch's merge_weights=False leaked into the merge model
    with pytest.raises(RuntimeError, match="not merged"):
        merge.merged_state(tmp_path, _ckpt(tmp_path, _lora_sd()), LORA, load=lambda b, l: Tiny(merge_weights=False))


def _base(d: Path) -> Path:
    d.mkdir(parents=True)
    for name in MODEL_FILES:
        (d / name).write_bytes(b"base-" + name.encode())
    (d / "model.safetensors.index.json").write_text("{}")
    return d


def test_write_final_layout_complete_last(run_dir, tmp_path, monkeypatch):
    rd = run_dir("tts", MODEL, {})
    cfg = read_config(rd)
    base = _base(tmp_path / "s2-pro")
    lora_ckpt = tmp_path / "ck" / "lora.ckpt"
    lora_ckpt.parent.mkdir()
    lora_ckpt.write_bytes(b"lora")
    order = []
    real_mark = merge.mark_complete
    monkeypatch.setattr(merge, "mark_complete", lambda d: (order.append(sorted(p.name for p in d.iterdir())),
                                                           real_mark(d)))
    state = {"layers.0.weight": torch.ones(3, 3), "norm.weight": torch.ones(3), "step": torch.tensor(3)}
    final = merge.write_final(rd, cfg, base, state, 7, lora_ckpt)
    assert final == rd.checkpoints_dir / "final"
    saved = torch.load(final / "model.pth", map_location="cpu", weights_only=True)
    assert set(saved) == set(state)
    assert saved["layers.0.weight"].dtype == torch.bfloat16 and saved["step"].dtype == torch.int64
    for name in MODEL_FILES:
        assert (final / name).read_bytes() == (base / name).read_bytes()
    assert not (final / "model.safetensors.index.json").exists()  # else fish-speech loads the base shards
    assert (final / "lora.ckpt").read_bytes() == b"lora"
    meta = read_init_meta(final)
    assert meta["format"] == "fish-merged" and meta["step"] == 7 and meta["method"] == "lora"
    assert meta["backend"] == "fish"
    assert ".complete" not in order[0] and {"model.pth", "init_meta.json", "config.json", "codec.pth"} <= set(order[0])
    assert (final / ".complete").exists()
    assert not list(final.glob("*.tmp"))


def test_write_final_refuses_lora_keys(run_dir, tmp_path):
    rd = run_dir("tts", MODEL, {})
    with pytest.raises(ValueError, match="lora"):
        merge.write_final(rd, read_config(rd), _base(tmp_path / "b"), {"layers.0.lora_A": torch.ones(1)}, 1,
                          tmp_path / "x")


def test_train_write_final_glue(run_dir, tmp_path, monkeypatch):
    from mlops_backend import train as tr

    rd = run_dir("tts", MODEL, {}, method={"type": "lora", "lora": {"r": 16}})
    cfg = read_config(rd)
    calls = []
    monkeypatch.setattr(merge, "merged_state", lambda base, ck, lora: calls.append(("merge", base, ck, lora)) or {"w": 1})
    monkeypatch.setattr(merge, "write_final", lambda rd_, cfg_, base, state, step, ck:
                        calls.append(("final", base, state, step, ck)) or "F")
    assert tr._write_final(rd, cfg, tmp_path / "b", tmp_path / "l.ckpt", 9) == "F"
    assert calls == [("merge", tmp_path / "b", tmp_path / "l.ckpt", {"r": 16, "alpha": 16, "dropout": 0.01}),
                     ("final", tmp_path / "b", {"w": 1}, 9, tmp_path / "l.ckpt")]


def test_lora_targets_match_the_training_preset():
    """merge builds LoraConfig itself: its targets must equal upstream's r_8_alpha_16 preset used in training."""
    from mlops_backend.code import upstream_dir
    from mlops_backend.overrides import LORA_PRESET, LORA_TARGETS

    try:
        preset = upstream_dir() / "fish_speech" / "configs" / "lora" / f"{LORA_PRESET}.yaml"
    except FileNotFoundError:
        pytest.skip("fish-speech checkout not found")
    yaml = pytest.importorskip("yaml")
    assert tuple(yaml.safe_load(preset.read_text(encoding="utf-8"))["target_modules"]) == LORA_TARGETS
