"""Hydra overrides for upstream's text2semantic_finetune (pure). The compose test needs hydra and the fish-speech
checkout (VM backend venv; skipped elsewhere)."""
from pathlib import Path

import pytest

from app.core.contract import read_config

from mlops_backend.overrides import TRAIN_DEFAULTS, fish_overrides, lora_settings, train_hparams

MODEL = "fishaudio/s2-pro"


def _ov(run_dir, hp=None, method=None, val=True, **over):
    rd = run_dir("tts", MODEL, hp or {}, method=method or {"type": "lora"}, **over)
    cfg = read_config(rd)
    return fish_overrides(cfg, pretrained=Path("/m/s2-pro"), train_protos=Path("/p/train/protos"),
                          val_protos=Path("/p/val/protos") if val else None, work=Path("/r/work/fish"))


def _kv(ov):
    return dict(o.split("=", 1) for o in ov if "=" in o)


def test_defaults_and_every_key(run_dir):
    ov = _ov(run_dir)
    kv = _kv(ov)
    assert kv["pretrained_ckpt_path"] == "'/m/s2-pro'"
    assert kv["tokenizer.model_path"] == "${pretrained_ckpt_path}"  # upstream's .../tokenizer.tiktoken is wrong for s2-pro
    assert kv["train_dataset.proto_files"] == "['/p/train/protos']"
    assert kv["val_dataset.proto_files"] == "['/p/val/protos']"
    assert kv["max_length"] == "4096"
    assert kv["data.batch_size"] == "2"
    assert kv["trainer.accumulate_grad_batches"] == "2"
    assert kv["trainer.max_steps"] == "1000"
    assert kv["trainer.val_check_interval"] == str(250 * 2)  # Lightning counts batches, not optimizer steps
    assert kv["trainer.devices"] == "1" and kv["trainer.strategy"] == "auto"
    assert float(kv["model.optimizer.lr"]) == 1e-4
    assert kv["model.lr_scheduler.lr_lambda.num_warmup_steps"] == "100"
    assert kv["+lora@model.model.lora_config"] == "r_8_alpha_16"
    assert kv["model.model.lora_config.r"] == "8"
    assert kv["model.model.lora_config.lora_alpha"] == "16"
    assert float(kv["model.model.lora_config.lora_dropout"]) == 0.01
    assert kv["paths.run_dir"] == "'/r/work/fish'"
    assert kv["project"] == "fish"
    assert kv["++seed"] == "1"
    assert "~callbacks.model_checkpoint" in ov and "~logger" in ov
    assert "trainer.limit_val_batches" not in kv
    # the lora preset group comes before the keys that override its values
    assert ov.index("+lora@model.model.lora_config=r_8_alpha_16") < ov.index("model.model.lora_config.r=8")
    assert not any("epoch" in o for o in ov)


def test_hparams_and_lora_from_config(run_dir):
    kv = _kv(_ov(run_dir, {"learning_rate": 5e-5, "max_steps": 20, "batch_size": 1, "grad_accum": 4,
                           "warmup_steps": 0, "save_steps": 10, "max_length": 1024, "epochs": 3},
                 method={"type": "lora", "lora": {"r": 16, "alpha": 32, "dropout": 0.1}}, seed=7))
    assert float(kv["model.optimizer.lr"]) == 5e-5
    assert kv["trainer.max_steps"] == "20" and kv["data.batch_size"] == "1"
    assert kv["trainer.accumulate_grad_batches"] == "4" and kv["trainer.val_check_interval"] == "40"
    assert kv["model.lr_scheduler.lr_lambda.num_warmup_steps"] == "0" and kv["max_length"] == "1024"
    assert kv["model.model.lora_config.r"] == "16" and kv["model.model.lora_config.lora_alpha"] == "32"
    assert float(kv["model.model.lora_config.lora_dropout"]) == 0.1
    assert kv["++seed"] == "7"


def test_no_val_split_disables_validation(run_dir):
    kv = _kv(_ov(run_dir, val=False))
    assert kv["trainer.limit_val_batches"] == "0"
    assert kv["val_dataset.proto_files"] == "['/p/train/protos']"  # upstream builds the val dataset anyway


def test_quotes_in_paths_are_escaped(run_dir):
    rd = run_dir("tts", MODEL, {})
    ov = fish_overrides(read_config(rd), pretrained=Path("/m/it's"), train_protos=Path("/p/t"), val_protos=None,
                        work=Path("/w"))
    assert _kv(ov)["pretrained_ckpt_path"] == "'/m/it\\'s'"


def test_defaults_match_capabilities():
    import json

    caps = json.loads((Path(__file__).parents[1] / "capabilities.json").read_text(encoding="utf-8"))
    schema = caps["tasks"]["tts"]["schema"]["properties"]
    hp = schema["hparams"]["properties"]
    for k, v in TRAIN_DEFAULTS.items():
        assert hp[k]["default"] == v, k
    lo = schema["method"]["properties"]["lora"]["properties"]
    assert lora_settings({}) == {k: lo[k]["default"] for k in ("r", "alpha", "dropout")}


def test_train_hparams_ignores_nulls(run_dir):
    cfg = read_config(run_dir("tts", MODEL, {"learning_rate": None, "max_steps": 5}))
    hp = train_hparams(cfg)
    assert hp["learning_rate"] == 1e-4 and hp["max_steps"] == 5


def test_overrides_compose_with_upstream_config(run_dir, monkeypatch):
    """The real text2semantic_finetune config with these overrides (needs hydra + the fish-speech checkout)."""
    pytest.importorskip("hydra")
    from mlops_backend.code import upstream_dir

    try:
        configs = upstream_dir() / "fish_speech" / "configs"
    except FileNotFoundError:
        pytest.skip("fish-speech checkout not found")
    from mlops_backend.runner import compose_config

    c = compose_config(_ov(run_dir, {"save_steps": 10, "grad_accum": 3}), configs)
    assert c.tokenizer.model_path == "/m/s2-pro"
    assert c.model.model.path == "/m/s2-pro"
    assert list(c.train_dataset.proto_files) == ["/p/train/protos"]
    assert list(c.data.val_dataset.proto_files) == ["/p/val/protos"]
    assert c.trainer.strategy == "auto" and c.trainer.devices == 1 and c.trainer.val_check_interval == 30
    assert c.model.model.lora_config._target_.endswith("LoraConfig") and c.model.model.lora_config.r == 8
    assert c.model.lr_scheduler.lr_lambda.num_warmup_steps == 100
    assert c.paths.run_dir == "/r/work/fish" and c.seed == 1
    assert "model_checkpoint" not in c.callbacks and "logger" not in c
