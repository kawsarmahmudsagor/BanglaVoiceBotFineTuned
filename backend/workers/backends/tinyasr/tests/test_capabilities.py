import json
import subprocess
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

from app.core.contract import RunConfig, RunDir, write_config
from mlops_backend.models import MODELS

CAPS = json.loads((Path(__file__).parents[1] / "capabilities.json").read_text(encoding="utf-8"))
ASR = CAPS["tasks"]["asr"]
HP = ASR["schema"]["properties"]["hparams"]["properties"]


def test_schema_and_registry_agree():
    Draft202012Validator.check_schema(ASR["schema"])
    assert ASR["schema"]["properties"]["base_model"]["enum"] == list(MODELS)
    assert all(len(m.revision) == 40 for m in MODELS.values())   # a commit: the trainer is code that gets run
    assert (ASR["methods"], ASR["export_formats"]) == (["full"], ["tzf"])
    assert HP["keep_checkpoints"] == {"type": "integer", "minimum": 1, "default": 2}
    assert HP["eval"]["properties"]["max_val_samples"]["default"] == 2000


def test_schema_defaults_are_the_defaults_the_code_uses():
    from mlops_backend.asr import plan

    d = {k: v["default"] for k, v in HP.items() if "default" in v}
    assert plan({"max_steps": 5000}, 1) == plan({"max_steps": 5000, **d}, 1)


def test_unknown_model_fails_cleanly(tmp_path):
    rd = RunDir(tmp_path / "run")
    rd.ensure()
    write_config(rd, RunConfig(run_id="r1", attempt=1, resume=False, task="asr", backend="tinyasr", base_model="x/y",
                               method={"type": "full"}, hparams={}, export=[], seed=1, datasets={}, prepared_root="p"))
    r = subprocess.run([sys.executable, "-m", "mlops_backend", "train", "--run-dir", str(rd.path)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "unsupported base_model 'x/y' for backend tinyasr" in r.stderr
