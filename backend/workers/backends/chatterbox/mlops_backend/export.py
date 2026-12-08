"""Chatterbox export: `chatterbox-dir` = the model files of final/ + the train refs/, checked against the base T3 keys
and loaded once with the kit (the playground's loader) before it is listed; that load also writes the built-in voices
(voices/<speaker>.pt, mlops_backend.voices)."""
from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

from app.core.backend_kit import export_all
from app.core.backend_kit.runutil import dir_artifact
from app.core.contract import RunConfig, RunDir

from .code import base_dir, import_kit
from .files import link_or_copy
from .voices import write_voices
from .train import MODEL_FILES, T3_FILE, prepared_dir

SERVE_WITH = "chatterbox"


def _keys(path: Path) -> set[str]:
    """Tensor names of a safetensors file, read from its header (no torch)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return {k for k in header if k != "__metadata__"}


def check_keys(t3_path: Path, base_t3_path: Path) -> None:
    """The exported T3 must have exactly the base T3's keys (a `t3.` prefix or a peft key would not load)."""
    got, want = _keys(Path(t3_path)), _keys(Path(base_t3_path))
    if got != want:
        extra, missing = sorted(got - want), sorted(want - got)
        raise ValueError(f"T3 keys differ from the base model's: extra {extra[:5]} ({len(extra)}), "
                         f"missing {missing[:5]} ({len(missing)})")


def _require_final(rd: RunDir) -> Path:
    final = rd.checkpoints_dir / "final"
    if not (final / ".complete").exists():
        raise RuntimeError(f"no completed final checkpoint at {final}")
    return final


def _default_loader(out: Path) -> None:
    """Load the export once with the kit (proves it loads), then write its built-in voices from refs/."""
    model = import_kit().ChatterboxTTS.from_local(out, device="cpu")
    write_voices(model, out)


def chatterbox_exporters(rd: RunDir, cfg: RunConfig, loader=None) -> dict:
    def chatterbox_dir(out: Path):
        final = _require_final(rd)
        check_keys(final / T3_FILE, base_dir() / T3_FILE)
        for name in (T3_FILE, *MODEL_FILES):
            link_or_copy(final / name, out / name)
        refs = prepared_dir(rd, "train") / "refs"
        if refs.is_dir():
            shutil.copytree(refs, out / "refs")
        (loader or _default_loader)(out)
        return [dir_artifact(rd, "chatterbox-dir", out, SERVE_WITH)]

    return {"chatterbox-dir": chatterbox_dir}


def export_chatterbox(rd: RunDir, cfg: RunConfig, rep) -> int:
    return export_all(rd, cfg, rep, chatterbox_exporters(rd, cfg))
