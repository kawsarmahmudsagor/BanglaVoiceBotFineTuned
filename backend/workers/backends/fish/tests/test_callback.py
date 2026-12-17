"""Platform Lightning callback with a fake trainer (no lightning needed: the callback falls back to a plain base)."""
import math
import types

import pytest

from app.core.backend_kit import StopFlag, TrainingDiverged
from app.core.contract import Phase

from mlops_backend.callback import make_platform_callback


class Rep:
    def __init__(self):
        self.statuses, self.metrics = [], []

    def status(self, phase, step=0, total_steps=None, message=""):
        self.statuses.append((phase, step, total_steps))

    def metric(self, step, split, name, value):
        self.metrics.append((step, split, name, value))


def _trainer(step=0, **metrics):
    return types.SimpleNamespace(global_step=step, callback_metrics=dict(metrics), should_stop=False,
                                 sanity_checking=False)


def _setup(save_steps=2, total=10, start=0):
    rep, stop, saved = Rep(), StopFlag(), []
    cb = make_platform_callback(rep, stop, total, lambda trainer, step: saved.append(step), save_steps,
                                base=object)
    t = _trainer(start)
    cb.on_train_start(t, None)
    return cb, rep, stop, saved, t


def _batch_end(cb, t, step, **metrics):
    t.global_step = step
    t.callback_metrics = dict(metrics)
    cb.on_train_batch_end(t, None, None, None, 0)


def test_status_and_train_metrics_once_per_optimizer_step():
    cb, rep, _, _, t = _setup()
    _batch_end(cb, t, 0, **{"train/loss": 9.0})  # a micro-batch inside the first accumulation: no step yet
    _batch_end(cb, t, 1, **{"train/loss": 5.0, "train/base_loss_text": 1.5, "train/base_loss_vq": 2.5,
                            "train/top_5_accuracy": 0.25, "train/semantic_loss": 3.0})
    _batch_end(cb, t, 1, **{"train/loss": 4.0})  # next micro-batch, same step
    assert rep.statuses[-1] == (Phase.train, 1, 10)
    assert [s for s in rep.statuses if s[1] == 1] == [(Phase.train, 1, 10)]
    assert sorted((n, v) for s, sp, n, v in rep.metrics if sp == "train") == [
        ("loss", 5.0), ("text_loss", 1.5), ("top5_acc", 0.25), ("vq_loss", 2.5)]


def test_tensor_like_metrics_are_floats():
    class T:
        def __init__(self, v):
            self.v = v

        def __float__(self):
            return self.v

    cb, rep, *_ , t = _setup()
    _batch_end(cb, t, 1, **{"train/loss": T(3.5)})
    assert rep.metrics == [(1, "train", "loss", 3.5)]


def test_saves_every_save_steps_and_at_the_last_step():
    cb, _, _, saved, t = _setup(save_steps=4, total=10)
    for step in range(1, 11):
        _batch_end(cb, t, step, **{"train/loss": 1.0})
    assert saved == [4, 8, 10]


def test_resume_counts_from_the_restored_step():
    cb, rep, _, saved, t = _setup(save_steps=4, total=10, start=8)
    _batch_end(cb, t, 8, **{"train/loss": 1.0})  # restored step, no optimizer step yet
    assert saved == [] and rep.metrics == []
    _batch_end(cb, t, 9, **{"train/loss": 1.0})
    _batch_end(cb, t, 10, **{"train/loss": 1.0})
    assert saved == [10]


def test_stop_saves_then_stops_once():
    cb, _, stop, saved, t = _setup(save_steps=4)
    _batch_end(cb, t, 1, **{"train/loss": 1.0})
    stop.requested = True
    _batch_end(cb, t, 1, **{"train/loss": 1.0})  # mid-accumulation: waits for the optimizer step
    assert saved == [] and t.should_stop is False
    _batch_end(cb, t, 2, **{"train/loss": 1.0})
    assert saved == [2] and t.should_stop is True
    _batch_end(cb, t, 2, **{"train/loss": 1.0})
    assert saved == [2]


def test_stop_at_a_save_step_saves_once():
    cb, _, stop, saved, t = _setup(save_steps=2)
    stop.requested = True
    _batch_end(cb, t, 2, **{"train/loss": 1.0})
    assert saved == [2] and t.should_stop is True


def test_nan_guard_raises_after_three_non_finite_losses():
    cb, *_ , t = _setup()
    _batch_end(cb, t, 1, **{"train/loss": math.nan})
    _batch_end(cb, t, 2, **{"train/loss": math.inf})
    with pytest.raises(TrainingDiverged):
        _batch_end(cb, t, 3, **{"train/loss": math.nan})


def test_validation_metrics_logged_as_val_not_during_sanity_check():
    cb, rep, *_ , t = _setup()
    t.global_step = 4
    t.callback_metrics = {"val/loss": 2.0, "val/base_loss_text": 0.5, "val/base_loss_vq": 1.0,
                          "val/top_5_accuracy": 0.5, "train/loss": 9.0}
    t.sanity_checking = True
    cb.on_validation_end(t, None)
    assert rep.metrics == []
    t.sanity_checking = False
    cb.on_validation_end(t, None)
    assert sorted(rep.metrics) == [(4, "val", "loss", 2.0), (4, "val", "text_loss", 0.5),
                                   (4, "val", "top5_acc", 0.5), (4, "val", "vq_loss", 1.0)]


def test_is_a_lightning_callback_when_lightning_is_installed():
    lightning = pytest.importorskip("lightning")
    cb = make_platform_callback(Rep(), StopFlag(), 10, lambda t, s: None, 2)
    assert isinstance(cb, lightning.pytorch.Callback)
