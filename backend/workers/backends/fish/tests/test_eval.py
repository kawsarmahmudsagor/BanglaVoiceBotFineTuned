"""Minimal eval: the last validation loss of the run (no synthesis)."""
import json

import pytest

from app.core.backend_kit import Reporter
from app.core.contract import read_config

from mlops_backend.eval import eval_fish

MODEL = "fishaudio/s2-pro"


def _run(run_dir, final=True):
    rd = run_dir("tts", MODEL, {})
    if final:
        d = rd.checkpoints_dir / "final"
        d.mkdir(parents=True)
        (d / ".complete").write_text("")
    return rd, read_config(rd)


def _results(rd):
    return json.loads(rd.eval_results_path.read_text(encoding="utf-8"))


def test_eval_writes_the_last_val_loss(run_dir):
    rd, cfg = _run(run_dir)
    rep = Reporter(rd)
    rep.metric(10, "val", "loss", 3.0)
    rep.metric(20, "val", "loss", 2.5)
    rep.metric(20, "val", "text_loss", 0.4)
    rep.metric(20, "train", "loss", 1.0)
    rep.metric(10, "val", "loss", 9.0)  # a resumed run re-validating an earlier step does not win over step 20
    assert eval_fish(rd, cfg, rep) == 0
    res = _results(rd)
    assert res["metrics"] == {"eval_loss": 2.5}
    assert res["samples_dir"] is None


def test_eval_without_val_loss_writes_empty_results(run_dir):
    rd, cfg = _run(run_dir)
    Reporter(rd).metric(5, "train", "loss", 1.0)
    assert eval_fish(rd, cfg, Reporter(rd)) == 0
    assert _results(rd)["metrics"] == {}


def test_eval_needs_a_complete_final(run_dir):
    rd, cfg = _run(run_dir, final=False)
    with pytest.raises(RuntimeError, match="no completed final checkpoint"):
        eval_fish(rd, cfg, Reporter(rd))


def test_fish_module_exposes_eval_and_export():
    from mlops_backend import eval as ev
    from mlops_backend import export as ex
    from mlops_backend import fish

    assert fish.eval is ev.eval_fish and fish.export is ex.export_fish
