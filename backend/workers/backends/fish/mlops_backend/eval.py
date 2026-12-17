"""Fish eval (minimal, by decision 2026-12-17): `eval_loss` = the run's last validation loss (the val/loss metric the
train phase logged at its last validation). No synthesis: the voice is judged by ear in the voice agent. Light module."""
from __future__ import annotations

from pathlib import Path

from app.core.contract import RunConfig, RunDir, read_metrics
from app.core.evaluation import merge_results


def _require_final(rd: RunDir) -> Path:
    final = rd.checkpoints_dir / "final"
    if not (final / ".complete").exists():
        raise RuntimeError(f"no completed final checkpoint at {final}")
    return final


def last_val_loss(rd: RunDir) -> float | None:
    """The val loss at the highest step (the latest one logged for that step)."""
    metrics, _ = read_metrics(rd)
    best: tuple[int, float] | None = None
    for m in metrics:
        if m.split == "val" and m.name == "loss" and (best is None or m.step >= best[0]):
            best = (m.step, m.value)
    return None if best is None else best[1]


def eval_fish(rd: RunDir, cfg: RunConfig, rep) -> int:
    _require_final(rd)
    loss = last_val_loss(rd)
    merge_results(rd, {} if loss is None else {"eval_loss": loss})
    return 0
