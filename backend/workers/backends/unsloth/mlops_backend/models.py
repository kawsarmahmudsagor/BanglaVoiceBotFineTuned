"""Supported base models. Keys are the `base_model` enum in capabilities.json."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelInfo:
    task: str
    family: str
    gated: bool
    chat_template: str | None = None
    # Env vars set before unsloth is imported (it reads them at import or call time).
    unsloth_env: tuple[tuple[str, str], ...] = ()


# unsloth 2026.11.9 + Gemma 4 E4B: compiling each Gemma4TextDecoderLayer as one region breaks gradient-checkpoint
# recompute (CheckpointError), and decode CUDA graphs leave a capture open, so torch.cuda.empty_cache() after
# generate() hits an INTERNAL ASSERT. Both off; generated text is unchanged.
_GEMMA4_ENV = (("UNSLOTH_COMPILE_DISABLE", "1"), ("UNSLOTH_DECODE_CUDA_GRAPHS", "0"))


MODELS: dict[str, ModelInfo] = {
    "Qwen/Qwen3-4B-Instruct-2507": ModelInfo("llm-sft", "chat", False, "qwen3"),
    "google/gemma-3-4b-it": ModelInfo("llm-sft", "chat", True, "gemma3"),
    "google/gemma-4-E4B-it": ModelInfo("llm-sft", "chat", False, "gemma-4", unsloth_env=_GEMMA4_ENV),
    "hishab/titulm-llama-3.2-3b-v2.0": ModelInfo("llm-sft", "chat", False, "llama-3.2"),
    "openai/whisper-large-v3-turbo": ModelInfo("asr", "whisper", False),
    "mozilla-ai/whisper-large-v3-turbo-bn": ModelInfo("asr", "whisper", False),
}
