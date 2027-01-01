import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.contract import read_config, read_metrics
from app.core.prepare import PrepareError
from mlops_backend import asr
from mlops_backend import trainer as tr

BASE = "TelegramMessenger/TinyASR"
LINE = ("2027-01-01 12:02:49,591 INFO [train.py:1465] Epoch 1, batch 50, loss[loss=0.115, simple_loss=0.05823, over 6251.00 "
        "frames. ], tot_loss[loss=0.1039, simple_loss=0.05646, over 319733.79 frames. ], batch size: 20, lr: 7.66e-03, "
        "grad_scale: 2.0")
VALID = "2027 INFO [train.py:1497] Epoch 1, validation: loss=0.07139, simple_loss=0.04654, over 26017.00 frames. "


def test_parse_line():
    assert tr.parse_line(LINE) == {"batch": 50, "loss": 0.115, "avg_loss": 0.1039, "lr": 0.00766}
    assert tr.parse_line(VALID) == {"val_loss": 0.07139}
    assert tr.parse_line("WARNING [optim.py:588] Clipping_scale=2.0") is None


def test_plan_ends_on_a_save_and_fits_short_runs():
    p = asr.plan({"epochs": 1, "max_duration": 600}, 400)   # 400 h / 600 s = 2400 steps
    assert (p["steps"], p["save"], p["cooldown"], p["average"], p["qat"], p["qat_save"]) == (2500, 500, 1500, 4, 1500, 300)
    s = asr.plan({"max_steps": 20, "qat_steps": 20}, 400)
    assert (s["steps"], s["save"], s["cooldown"], s["average"], s["qat_save"]) == (20, 20, 20, 1, 20)


def test_mix_weights():
    groups = {"a": {"clips": 90, "hours": 1}, "b": {"clips": 10, "hours": 1}}
    assert asr.mix_weights(groups, {}) == {"a": 0.9, "b": 0.1}
    assert asr.mix_weights(groups, {"a": 0}) == {"b": 1.0}
    assert asr.mix_weights(groups, {"b": 9}) == {"a": 0.5, "b": 0.5}
    with pytest.raises(PrepareError, match="lacks: c"):
        asr.mix_weights(groups, {"c": 1})
    with pytest.raises(PrepareError, match="no training data"):
        asr.mix_weights(groups, {"a": 0, "b": 0})


def test_a_single_source_is_listed_twice(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "all.jsonl.gz").write_bytes(b"x")
    mix = json.loads(asr.write_mix(tmp_path, {"all": 1.0}, tmp_path).read_text(encoding="utf-8"))
    assert list(mix.values()) == [0.5, 0.5] and all(Path(f).read_bytes() == b"x" for f in mix)


def fake_snapshot(root):
    t = root / "train"
    (t / "zapformer_v10").mkdir(parents=True)
    (t / "recipes").mkdir()
    (t / "model_io.py").write_text("def read_tzf(path): ...\n", encoding="utf-8")
    (t / "zapformer_v10" / "train.py").write_text('p = {"valid_interval": 3000,  # x\n}\n', encoding="utf-8")
    (t / "recipes" / "zapformer_c6.json").write_text('{"recipe": "zapformer_v10", "args": {"causal": 1}}', encoding="utf-8")
    return root


def test_copy_trainer_repairs(tmp_path):
    snap = fake_snapshot(tmp_path / "snap")
    dst = tr.copy_trainer(snap, tmp_path / "t", valid_steps=500, overrides={"seed": 7})
    assert '"valid_interval": 500,' in (dst / "zapformer_v10" / "train.py").read_text(encoding="utf-8")
    assert "def load_model_state" in (dst / "model_io.py").read_text(encoding="utf-8")
    assert json.loads((dst / "config.json").read_text(encoding="utf-8"))["args"] == {"causal": 1, "seed": 7}
    assert "load_model_state" not in (snap / "train" / "model_io.py").read_text(encoding="utf-8")
    (snap / "train" / "zapformer_v10" / "train.py").write_text("p = {}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="valid_interval"):
        tr.copy_trainer(snap, tmp_path / "t", valid_steps=500, overrides={})


def test_resume_command_starts_from_the_checkpoint(tmp_path):
    (tmp_path / "launch.json").write_text(json.dumps({
        "command": ["python", "/w/trainer/zapformer_v10/train.py", "--start-batch", "1000", "--x", "1"],
        "environment": {"V5_LANGS": "bn"}}), encoding="utf-8")
    cmd, env, cwd = tr.resume_command(tmp_path, 2500)
    assert cmd[2:] == ["--start-batch", "2500", "--x", "1"]
    assert env["V5_LANGS"] == "bn" and Path(env["TRAINING_ROOT"]) == Path("/w/trainer/support") and cwd == Path("/w/trainer")


def test_float_checkpoints_leave_out_the_start(tmp_path):
    for n in ("checkpoint-1000.pt", "checkpoint-1500.pt", "checkpoint-10000.pt", "epoch-1.pt", "checkpoint-9.pt.tmp"):
        (tmp_path / n).write_bytes(b"")
    assert list(tr.float_checkpoints(tmp_path)) == [1500, 10000]


def test_run_reports_failure_stop_and_memory():
    py = [sys.executable, "-c"]
    seen = []
    assert tr.run([*py, "print('hi')"], on_line=seen.append) is True and seen == ["hi\n"]
    with pytest.raises(RuntimeError, match="max_duration"):
        tr.run([*py, "print('CUDA out of memory.'); raise SystemExit(1)"])
    with pytest.raises(RuntimeError, match="exit 3.*bad"):
        tr.run([*py, "print('bad'); raise SystemExit(3)"])
    assert tr.run([*py, "import time; time.sleep(60)"], stop=SimpleNamespace(requested=True)) is False


class Rep:
    def __init__(self):
        self.metrics, self.last = [], None

    def metric(self, *a):
        self.metrics.append(a)

    def status(self, *a, **k):
        self.last = k


def test_progress_tags_the_int4_phase():
    rep = Rep()
    p = asr.Progress(None, None, rep, 200)
    p.line(LINE)
    p.stage(100, "int4_")
    p.line(LINE)
    p.line(VALID)
    assert rep.metrics == [(50, "train", "loss", 0.1039), (50, "train", "learning_rate", 0.00766),
                           (150, "train", "int4_loss", 0.1039), (150, "train", "int4_learning_rate", 0.00766),
                           (150, "val", "int4_loss", 0.07139)]
    assert rep.last["step"] == 150


@pytest.mark.heavy
def test_short_run_end_to_end(run_dir):
    """prepare, 20 steps, average, 20 int4 steps, eval against the shipped model, export. Needs the GPU."""
    from mlops_backend.phases import HANDLERS
    from app.core.backend_kit import Reporter
    from app.core.contract import Phase

    rd = run_dir("asr", BASE, {"max_steps": 20, "qat_steps": 20, "max_duration": 50}, seconds=2.0,
                 texts=["আমি বাংলায় কথা বলি।", "আজ আকাশ পরিষ্কার।", "তুমি কোথায়?", "আমরা ভাত খাই।"], export=["tzf"],
                 method={"type": "full"}, backend="tinyasr")
    cfg = read_config(rd)
    for phase in (Phase.prepare, Phase.train, Phase.eval, Phase.export):
        assert HANDLERS[phase](rd, cfg, Reporter(rd)) == 0
    assert (rd.export_dir / "tzf" / "model.tzf.gz").stat().st_size > 20_000_000
    res = json.loads(rd.eval_results_path.read_text(encoding="utf-8"))["metrics"]
    assert {"wer", "cer", "base/wer"} <= set(res)
    assert {m.name for m in read_metrics(rd)[0]} >= {"loss", "int4_loss"}
