import json
import subprocess
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

from app.core.contract import RunConfig, RunDir, write_config
from mlops_backend.models import MODELS

ROOT = Path(__file__).parents[1]
CAPS = json.loads((ROOT / "capabilities.json").read_text(encoding="utf-8"))
TTS = CAPS["tasks"]["tts"]
REPO = "fishaudio/s2-pro"
HP = TTS["schema"]["properties"]["hparams"]["properties"]
LORA = TTS["schema"]["properties"]["method"]["properties"]["lora"]


def test_capabilities_schema_valid():
    Draft202012Validator.check_schema(TTS["schema"])


def test_base_model_enum_matches_registry():
    enum = TTS["schema"]["properties"]["base_model"]["enum"]
    assert sorted(enum) == sorted(k for k, v in MODELS.items() if v.task == "tts")
    assert enum == [REPO]
    assert MODELS[REPO].gated is False
    assert MODELS[REPO].family == "fish"
    assert CAPS["name"] == "fish"


def test_methods_exports():
    assert list(CAPS["tasks"]) == ["tts"]
    assert TTS["methods"] == ["lora"]
    assert TTS["export_formats"] == ["fish-dir"]
    assert TTS["serve_formats"] == []
    assert TTS["schema"]["properties"]["method"]["properties"]["type"]["enum"] == ["lora"]
    assert TTS["schema"]["properties"]["export"]["items"]["enum"] == ["fish-dir"]


def test_hparams_keys_and_defaults():
    assert set(HP) == {"learning_rate", "max_steps", "batch_size", "grad_accum", "warmup_steps", "save_steps",
                       "keep_checkpoints", "max_length", "seed", "eval", "prepare"}
    assert "epochs" not in HP  # the upstream train dataset is infinite: max_steps decides run length
    assert "required" not in TTS["schema"]["properties"]["hparams"]  # learning_rate and max_steps have defaults
    defaults = {k: HP[k].get("default") for k in HP}
    assert defaults == {"learning_rate": 1e-4, "max_steps": 1000, "batch_size": 2, "grad_accum": 2,
                        "warmup_steps": 100, "save_steps": 250, "keep_checkpoints": 2, "max_length": 4096,
                        "seed": None, "eval": None, "prepare": None}
    assert (HP["learning_rate"]["minimum"], HP["learning_rate"]["maximum"]) == (1e-6, 1e-3)
    assert (HP["max_steps"]["type"], HP["max_steps"]["minimum"]) == ("integer", 1)
    assert (HP["batch_size"]["minimum"], HP["batch_size"]["maximum"]) == (1, 8)
    assert (HP["grad_accum"]["minimum"], HP["grad_accum"]["maximum"]) == (1, 64)
    assert HP["warmup_steps"]["minimum"] == 0
    assert HP["save_steps"]["minimum"] == 1 and HP["keep_checkpoints"]["minimum"] == 1
    assert (HP["max_length"]["minimum"], HP["max_length"]["maximum"]) == (512, 8192)
    assert HP["seed"]["type"] == "integer" and HP["eval"]["type"] == "object"


def test_hparams_validate():
    v = Draft202012Validator(TTS["schema"]["properties"]["hparams"])
    assert not list(v.iter_errors({}))
    assert not list(v.iter_errors({"learning_rate": 1e-4, "max_steps": 20, "max_length": 1024}))
    for bad in ({"learning_rate": 1e-2}, {"max_steps": 0}, {"batch_size": 9}, {"max_length": 256}):
        assert list(v.iter_errors(bad)), bad


def _lora(**over):
    d = {"r": 8, "alpha": 16, "dropout": 0.01}
    d.update(over)
    return {"type": "lora", "lora": d}


def test_lora_block_schema():
    v = Draft202012Validator(TTS["schema"]["properties"]["method"])
    assert not list(v.iter_errors(_lora()))
    assert not list(v.iter_errors({"type": "lora"}))
    for bad in (_lora(r=0), _lora(r=129), _lora(alpha=0), _lora(dropout=0.9), {"type": "full"},
                {"type": "lora", "lora": {"rank": 8}}, _lora(target_modules=["attention"])):
        assert list(v.iter_errors(bad)), bad
    assert LORA["additionalProperties"] is False
    p = LORA["properties"]
    assert (p["r"]["minimum"], p["r"]["maximum"], p["r"]["default"]) == (1, 128, 8)
    assert (p["alpha"]["minimum"], p["alpha"]["maximum"], p["alpha"]["default"]) == (1, 256, 16)
    assert (p["dropout"]["minimum"], p["dropout"]["maximum"], p["dropout"]["default"]) == (0, 0.5, 0.01)


def test_prepare_block_schema():
    p = HP["prepare"]["properties"]
    assert set(p) == {"max_seconds", "min_seconds", "max_skip_share", "vq_batch_size"}
    assert (p["max_seconds"]["minimum"], p["max_seconds"]["maximum"], p["max_seconds"]["default"]) == (1, 120, 30)
    assert (p["min_seconds"]["minimum"], p["min_seconds"]["maximum"], p["min_seconds"]["default"]) == (0, 10, 0.5)
    assert (p["max_skip_share"]["minimum"], p["max_skip_share"]["maximum"]) == (0, 1)
    assert (p["vq_batch_size"]["type"], p["vq_batch_size"]["minimum"], p["vq_batch_size"]["maximum"],
            p["vq_batch_size"]["default"]) == ("integer", 1, 16, 4)
    v = Draft202012Validator(HP["prepare"])
    assert not list(v.iter_errors({"max_seconds": 20, "vq_batch_size": 2, "max_skip_share": 0.1}))
    for bad in ({"vq_batch_size": 17}, {"max_seconds": 121}, {"min_seconds": 11}, {"max_skip_share": 1.5}):
        assert list(v.iter_errors(bad)), bad


def _cfg(model):
    return RunConfig(
        run_id="r1", attempt=1, resume=False, task="tts", backend="fish", base_model=model,
        method={"type": "lora"}, hparams={}, export=[], seed=1, datasets={}, prepared_root="prepared")


def test_phase_dispatch_unknown_model_fails(tmp_path):
    rd = RunDir(tmp_path / "run")
    rd.ensure()
    write_config(rd, _cfg("x/y"))
    r = subprocess.run([sys.executable, "-m", "mlops_backend", "train", "--run-dir", str(rd.path)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1
    assert "unsupported base_model 'x/y' for backend fish" in r.stderr


def test_phase_not_installed_is_clean(tmp_path, monkeypatch, capsys):
    from app.core.contract import Phase
    from mlops_backend import phases

    monkeypatch.setitem(phases._FAMILY_MODULE, "fish", "_no_such_module")
    rd = RunDir(tmp_path / "run")
    rd.ensure()
    assert phases._dispatch(Phase.train)(rd, _cfg(REPO), None) == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "support not installed" in err


def test_unimplemented_phase_is_clean(tmp_path, monkeypatch, capsys):
    from app.core.contract import Phase
    from mlops_backend import fish, phases

    monkeypatch.delattr(fish, "export", raising=False)
    rd = RunDir(tmp_path / "run")
    rd.ensure()
    assert phases._dispatch(Phase.export)(rd, _cfg(REPO), None) == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "export is not implemented for family 'fish'" in err
