"""Pins and downloads for the Chatterbox backend: BosonLab's model repo and the Space holding its copy of
gokhaneraslan/chatterbox-finetuning. Light module: huggingface_hub, sys and types only; the kit imports (torch) happen
in import_kit()."""
from __future__ import annotations

import sys
import types
from pathlib import Path

# Same pins as tts-playground/worker_chatterbox.py (a test keeps them equal).
BASE_REPO = "BosonLab/chatterbox-bangla"
BASE_REVISION = "025a56f71bef7fddc9ee878c9e9557d2ca559499"
CODE_SPACE = "BosonLab/chatterbox-bangla"
CODE_REVISION = "c684caa312ca154ecbfdf8262e97b1a8ae21e2d9"
# conds.pt (the built-in voice) is never exported.
WEIGHTS = ("t3_cfg.safetensors", "s3gen.safetensors", "ve.safetensors", "tokenizer.json")


def code_dir() -> Path:
    """BosonLab's chatterbox-finetuning copy (Python files only), downloaded once into the HF cache."""
    from huggingface_hub import snapshot_download

    root = snapshot_download(CODE_SPACE, repo_type="space", revision=CODE_REVISION,
                             allow_patterns=["chatterbox-finetuning/src/**/*.py", "chatterbox-finetuning/src/*.py"])
    return Path(root) / "chatterbox-finetuning"


def base_dir() -> Path:
    """The base model snapshot (model files only) at the pinned revision."""
    from huggingface_hub import snapshot_download

    from app.core.backend_kit.hub_cache import cached_snapshot

    return cached_snapshot(BASE_REPO, list(WEIGHTS), BASE_REVISION) or Path(
        snapshot_download(BASE_REPO, revision=BASE_REVISION, allow_patterns=list(WEIGHTS)))


def import_kit() -> types.SimpleNamespace:
    """The kit classes and helpers, imported from the downloaded code (put on sys.path once)."""
    d = str(code_dir())
    if d not in sys.path:
        sys.path.insert(0, d)
    from src.chatterbox_.models.s3tokenizer import S3_SR
    from src.chatterbox_.models.t3 import T3
    from src.chatterbox_.models.t3.modules.cond_enc import T3Cond
    from src.chatterbox_.models.t3.modules.t3_config import T3Config
    from src.chatterbox_.tts import ChatterboxTTS, punc_norm

    return types.SimpleNamespace(ChatterboxTTS=ChatterboxTTS, T3=T3, T3Config=T3Config, T3Cond=T3Cond,
                                 punc_norm=punc_norm, S3_SR=S3_SR)
