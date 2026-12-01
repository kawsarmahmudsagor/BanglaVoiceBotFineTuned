"""File placement for checkpoints: hard links where possible (final/ and export/ share inodes with the base model
snapshot where the filesystem allows), copies otherwise. Never write into a linked file in place: replace it."""
from __future__ import annotations

import os
import shutil
from pathlib import Path


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link src at dst (following symlinks, e.g. HF cache snapshot entries); copy when that is not possible
    (other filesystem, no hard-link support). An existing dst is replaced."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    real = Path(os.path.realpath(src))
    try:
        os.link(real, dst)
    except OSError:
        shutil.copyfile(real, dst)
