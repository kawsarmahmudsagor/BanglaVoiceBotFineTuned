"""Supported base models. Keys are the `base_model` enum in capabilities.json."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelInfo:
    task: str
    family: str
    gated: bool
    revision: str      # commit of the Hugging Face repo: weights, tokenizer and the trainer that is run
    lang: str          # the language code of the tokenizer block and of the exported model
    folder: str        # float32 checkpoint folder in the repo
    tokenizer: str     # tokenizer folder inside it
    packed: str        # the shipped int4 model, the baseline of the eval


MODELS: dict[str, ModelInfo] = {
    "TelegramMessenger/TinyASR": ModelInfo(
        "asr", "tinyasr-cuts", False, "688bb321efd4609a4ff1378647faba0a6ce4e48e", "bn",
        "checkpoints/float32/bn", "tokenizer/tok_bn", "models/bn.tzf.gz"),
}
VAD_FILE = "models/silero_vad.onnx.gz"


def snapshot(base_model: str):
    """The repo's local copy: trainer, Bangla checkpoint, tokenizer, packed model and voice detector."""
    from pathlib import Path

    from huggingface_hub import snapshot_download

    from app.core.backend_kit.hub_cache import cached_snapshot

    m = MODELS[base_model]
    need = ["train/run.py", "train/recipes/zapformer_c6.json", "train/zapformer_v10/train.py", "train/support/v5tok.py",
            f"{m.folder}/model.safetensors", f"{m.folder}/{m.tokenizer}/tokenizer.model", m.packed, VAD_FILE]
    return cached_snapshot(base_model, need, revision=m.revision) or Path(snapshot_download(
        base_model, revision=m.revision, allow_patterns=["train/**", f"{m.folder}/**", m.packed, VAD_FILE]))
