"""Pins and paths for the Fish backend: the fishaudio/s2-pro model snapshot and the fish-speech checkout
(scripts/setup_venvs.sh clones it at CODE_REVISION into <backend>/.upstream and puts it on sys.path with a .pth).
Light module: no torch / fish_speech imports; huggingface_hub is imported inside base_dir()."""
from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]

BASE_REPO = "fishaudio/s2-pro"
BASE_REVISION = "1de9996b6be38b745688de084d87a5633f714e4e"  # HF main on 2026-12-17 (= the VM's snapshot)
CODE_REPO = "https://github.com/fishaudio/fish-speech"
CODE_BRANCH = "s2-sft"


def _upstream_commit() -> str:
    return (BACKEND_DIR / "UPSTREAM_COMMIT").read_text(encoding="utf-8").splitlines()[0].strip()


CODE_REVISION = _upstream_commit()

# Non-weight files of the model dir: copied (linked) into final/ and the fish-dir export next to model.pth.
MODEL_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
               "chat_template.jinja", "codec.pth")
WEIGHT_FILES = ("model-*.safetensors", "model.safetensors.index.json")


def upstream_dir() -> Path:
    """The fish-speech checkout (env FISH_SPEECH_DIR overrides <backend>/.upstream)."""
    env = os.environ.get("FISH_SPEECH_DIR")
    d = Path(env) if env else BACKEND_DIR / ".upstream"
    if not (d / "fish_speech").is_dir():
        raise FileNotFoundError(f"fish-speech not found at {d}; run scripts/setup_venvs.sh")
    return d


def base_dir() -> Path:
    """The base model snapshot (weights, tokenizer, codec) at the pinned revision. Env FISH_BASE_DIR names a local
    copy of that snapshot instead (e.g. /srv/mlops/models/fish-speech/checkpoints/s2-pro on the VM): it is used as is,
    nothing is downloaded, and it must hold the model files."""
    env = os.environ.get("FISH_BASE_DIR")
    if env:
        d = Path(env)
        missing = [n for n in (*MODEL_FILES, "model.safetensors.index.json") if not (d / n).is_file()]
        if missing:
            raise FileNotFoundError(f"FISH_BASE_DIR {d} is missing {', '.join(missing)}")
        return d
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(BASE_REPO, revision=BASE_REVISION,
                                  allow_patterns=[*MODEL_FILES, *WEIGHT_FILES]))
