"""The platform's Lightning callback for the fish runner: status, train/val metrics, NaN guard, step checkpoints and
the stop flag. Lightning is imported lazily (light venvs fall back to a plain base class, so the logic stays testable).

Upstream's TextToSemantic logs "<stage>/loss", "/base_loss_text", "/base_loss_vq", "/semantic_loss" and
"/top_5_accuracy" (train on_step, val on_epoch); Lightning's callback_metrics holds the current values.
"""
from __future__ import annotations

from collections.abc import Callable

from app.core.backend_kit import NanGuard, StopFlag
from app.core.contract import Phase

# upstream metric suffix -> platform metric name
METRICS = {"loss": "loss", "base_loss_text": "text_loss", "base_loss_vq": "vq_loss", "top_5_accuracy": "top5_acc"}


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _lightning_base():
    try:
        from lightning.pytorch import Callback
    except ImportError:  # light venv
        return object
    return Callback


def make_platform_callback(rep, stop: StopFlag, total_steps: int, ckpt_writer: Callable[[object, int], object],
                           save_steps: int, *, nan: NanGuard | None = None, base: type | None = None):
    """A Lightning Callback. ckpt_writer(trainer, step) runs every save_steps optimizer steps, at total_steps and when
    a stop is requested (then trainer.should_stop is set). global_step counts optimizer steps."""
    base = base or _lightning_base()

    class PlatformCallback(base):
        def __init__(self):
            super().__init__()
            self.rep = rep
            self.stop = stop
            self.nan = nan or NanGuard()
            self.total_steps = int(total_steps)
            self.save_steps = max(1, int(save_steps))
            self.ckpt_writer = ckpt_writer
            self.last_step = 0
            self.saved_step: int | None = None

        def _emit(self, trainer, split: str, step: int) -> float | None:
            metrics = trainer.callback_metrics
            for key, name in METRICS.items():
                v = _num(metrics.get(f"{split}/{key}"))
                if v is not None:
                    self.rep.metric(step, split, name, v)
            return _num(metrics.get(f"{split}/loss"))

        def _save(self, trainer, step: int) -> None:
            if self.saved_step != step:
                self.ckpt_writer(trainer, step)
                self.saved_step = step

        def on_train_start(self, trainer, pl_module):
            self.last_step = int(trainer.global_step)  # a resume starts at the restored step
            self.rep.status(Phase.train, self.last_step, self.total_steps, "training")

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            step = int(trainer.global_step)
            if step <= self.last_step:
                return  # inside a gradient accumulation: no optimizer step yet
            self.last_step = step
            self.rep.status(Phase.train, step, self.total_steps, "training")
            loss = self._emit(trainer, "train", step)
            if loss is not None:
                self.nan.feed(loss)  # raises TrainingDiverged after 3 non-finite losses in a row
            if self.stop.requested:
                self._save(trainer, step)
                trainer.should_stop = True
                return
            if step % self.save_steps == 0 or step >= self.total_steps:
                self._save(trainer, step)

        def on_validation_end(self, trainer, pl_module):
            if getattr(trainer, "sanity_checking", False):
                return
            self._emit(trainer, "val", int(trainer.global_step))

    return PlatformCallback()
