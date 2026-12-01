import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from app.core.contract import RunConfig, RunDir, write_config
from mlops_backend.models import MODELS

ROOT = Path(__file__).parents[1]
CAPS = json.loads((ROOT / "capabilities.json").read_text(encoding="utf-8"))
TTS = CAPS["tasks"]["tts"]
REPO = "BosonLab/chatterbox-bangla"
HP = TTS["schema"]["properties"]["hparams"]["properties"]
LORA = TTS["schema"]["properties"]["method"]["properties"]["lora"]


def test_capabilities_schema_valid():
    Draft202012Validator.check_schema(TTS["schema"])


def test_base_model_enum_matches_registry():
    enum = TTS["schema"]["properties"]["base_model"]["enum"]
    assert sorted(enum) == sorted(k for k, v in MODELS.items() if v.task == "tts")
    assert enum == [REPO]
    assert MODELS[REPO].gated is False
    assert MODELS[REPO].family == "chatterbox"


def test_methods_exports_and_hparams():
    assert list(CAPS["tasks"]) == ["tts"]
    assert TTS["methods"] == ["full", "lora"]
    assert TTS["export_formats"] == ["chatterbox-dir"]
    assert set(HP) == {"learning_rate", "epochs", "max_steps", "batch_size", "grad_accum", "warmup_steps",
                       "cond_dropout", "save_steps", "keep_checkpoints", "seed", "eval", "prepare"}
    assert HP["batch_size"]["default"] == 16
    assert HP["grad_accum"]["default"] == 2
    assert HP["warmup_steps"]["default"] == 0
    assert HP["cond_dropout"]["default"] == 0.2
    assert HP["save_steps"]["default"] == 500
    assert HP["keep_checkpoints"]["default"] == 2
    assert (HP["learning_rate"]["minimum"], HP["learning_rate"]["maximum"]) == (1e-6, 1e-3)
    assert (HP["batch_size"]["minimum"], HP["batch_size"]["maximum"]) == (1, 32)
    assert (HP["grad_accum"]["minimum"], HP["grad_accum"]["maximum"]) == (1, 64)
    assert (HP["cond_dropout"]["minimum"], HP["cond_dropout"]["maximum"]) == (0, 0.5)


def test_learning_rate_required_by_schema():
    hp = TTS["schema"]["properties"]["hparams"]
    assert hp["required"] == ["learning_rate"]
    v = Draft202012Validator(hp)
    assert any("learning_rate" in e.message for e in v.iter_errors({"max_steps": 5}))
    assert not list(v.iter_errors({"learning_rate": 1e-5}))


def _lora(**over):
    d = {"r": 32, "alpha": 64, "dropout": 0.05, "target_modules": ["q_proj"], "modules_to_save": []}
    d.update(over)
    return {"type": "lora", "lora": d}


def test_lora_block_schema():
    v = Draft202012Validator(TTS["schema"]["properties"]["method"])
    assert not list(v.iter_errors(_lora()))
    for bad in (_lora(r=0), _lora(dropout=0.9), _lora(target_modules=[]),
                {"type": "lora", "lora": {"rank": 8}}):
        assert list(v.iter_errors(bad)), bad
    assert LORA["additionalProperties"] is False
    assert (LORA["properties"]["r"]["minimum"], LORA["properties"]["r"]["maximum"]) == (1, 256)
    assert (LORA["properties"]["alpha"]["minimum"], LORA["properties"]["alpha"]["maximum"]) == (1, 512)


def test_prepare_block_schema():
    p = HP["prepare"]["properties"]
    v = Draft202012Validator(HP["prepare"])
    assert (p["max_text_tokens"]["type"], p["max_text_tokens"]["minimum"], p["max_text_tokens"]["maximum"]) == (
        "integer", 1, 2046)
    assert (p["max_skip_share"]["minimum"], p["max_skip_share"]["maximum"]) == (0, 1)
    assert not list(v.iter_errors({"max_text_tokens": 254, "max_skip_share": 0.1}))
    assert list(v.iter_errors({"max_text_tokens": 2047}))
    assert list(v.iter_errors({"max_skip_share": 1.5}))
    assert (p["max_text_tokens"]["default"], p["max_seconds"]["default"]) == (1024, 40)
    assert (p["max_seconds"]["minimum"], p["max_seconds"]["maximum"]) == (4, 60)
    assert not list(v.iter_errors({"max_seconds": 55})) and list(v.iter_errors({"max_seconds": 61}))


def test_pins_match_playground_worker():
    from mlops_backend import code

    text = (ROOT.parents[3] / "tts-playground" / "worker_chatterbox.py").read_text(encoding="utf-8")
    for name in ("BASE_REPO", "BASE_REVISION", "CODE_SPACE", "CODE_REVISION"):
        m = re.search(rf'^{name}\s*=\s*"([^"]+)"', text, re.M)
        assert m, name
        assert getattr(code, name) == m.group(1), name


def _cfg(model):
    return RunConfig(
        run_id="r1", attempt=1, resume=False, task="tts", backend="chatterbox", base_model=model,
        method={"type": "full"}, hparams={}, export=[], seed=1, datasets={}, prepared_root="prepared")


def test_phase_dispatch_unknown_model_fails(tmp_path):
    rd = RunDir(tmp_path / "run")
    rd.ensure()
    write_config(rd, _cfg("x/y"))
    r = subprocess.run([sys.executable, "-m", "mlops_backend", "train", "--run-dir", str(rd.path)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1
    assert "unsupported base_model 'x/y' for backend chatterbox" in r.stderr


def test_phase_not_implemented_is_clean(tmp_path, monkeypatch, capsys):
    from app.core.contract import Phase
    from mlops_backend import phases

    monkeypatch.setitem(phases._FAMILY_MODULE, "chatterbox", "_no_such_module")
    rd = RunDir(tmp_path / "run")
    rd.ensure()
    assert phases._dispatch(Phase.train)(rd, _cfg(REPO), None) == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "support not installed" in err
