"""Settings lookup: process env > youtube-tts-dataset/.env > repo-root .env."""
from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel

SUB_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = SUB_ROOT.parent


class Thresholds(BaseModel):
    min_bn_ratio: float = 0.5        # below this share of Bangla script, the transcript is broken
    min_chars_per_s: float = 3.0     # plausible speaking rate, in Bangla characters per second of audio
    max_chars_per_s: float = 30.0
    max_word_repeat: int = 6         # one word this many times in a row is a hallucination loop
    dnsmos_min: float = 3.0
    speaker_sim_min: float = 0.60
    clip_min_s: float = 8.0          # 8-30 s: wide bounds give the pause rule (end_pause_s) more places to end a clip;
    clip_max_s: float = 30.0         # Chatterbox accepts 3-30 s
    piece_max_s: float = 10.0
    piece_gap_s: float = 0.3         # minimum pause that may split pieces
    tail_min_s: float = 5.0
    # a sentence end counts only with at least this much silence after it: listening tests (2026-12-03) heard
    # clips ending on a full stop with a shorter pause as unfinished, and the next clip's start as abrupt
    end_pause_s: float = 0.3
    disagree_cer: float = 0.25       # A/B CER above this flags the clip
    # model B (Qwen) is kept only if it scores more than this higher than model A (Whisper); otherwise A
    tie_margin: float = 0.3
    demucs_segment_s: float = 7.0


LLM_GPUS = ("local", "vm")


class Settings(BaseModel):
    ollama_host: str = "http://localhost:11434"
    ollama_api_key: str = ""
    llm_model: str = "gemma4:e4b"
    # LLM_GPU picks the machine whose GPU runs the punctuation LLM: "local" (this PC) or "vm" (the RTX 5090 VM).
    # Empty: OLLAMA_HOST / LLM_MODEL, which the Settings page may override.
    llm_gpu: str = ""
    ollama_host_local: str = "http://localhost:11434"
    llm_model_local: str = "gemma4:e4b"
    ollama_host_vm: str = "http://10.112.145.130:11434"
    llm_model_vm: str = "gemma4:26b"
    data_dir: Path = SUB_ROOT / "var"
    export_dir: Path = REPO_ROOT / "var" / "import"
    port: int = 8765
    hf_token: str = ""
    # model A: Whisper r-5af3e11f (CT2 export); model B: Qwen3-ASR; whisper_ft1_path: Whisper r-854260e0 (CT2 export)
    model_a_path: str = r"C:\Users\BS23-DESKTOP-00038\Downloads\whisper-finetune-2\modelswhisper-v3-bn-version2"
    model_b_path: str = r"C:\Users\BS23-DESKTOP-00038\Downloads\qwen-3-asr-finetune-1\safetensors"
    whisper_ft1_path: str = r"C:\Users\BS23-DESKTOP-00038\Downloads\whisper-finetune-1\modelswhisper-v3-bn-version1"
    elevenlabs_api_keys: str = ""  # ELEVENLABS_API_KEYS: comma-separated, used in turn (spec 2026-12-03 ElevenLabs)
    elevenlabs_tts_key: str = ""  # ELEVENLABS_TTS_KEY: the cloned-voice TTS key; never shown or logged
    elevenlabs_base_url: str = "https://api.elevenlabs.io"  # ELEVENLABS_BASE_URL: the fake server in dev runs
    elevenlabs_model: str = "scribe_v3"  # the most accurate Scribe batch model


def llm_target(settings: Settings) -> tuple[str, str] | None:
    """(host, model) of the machine LLM_GPU names, or None when LLM_GPU is not set."""
    if not settings.llm_gpu:
        return None
    return (getattr(settings, f"ollama_host_{settings.llm_gpu}"), getattr(settings, f"llm_model_{settings.llm_gpu}"))


def _file_values(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    return {k: v for k, v in dotenv_values(path).items() if v is not None}


def _resolve_dir(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else REPO_ROOT / p


def load_settings(
    env: Mapping[str, str] | None = None,
    sub_env: Path | None = None,
    root_env: Path | None = None,
) -> Settings:
    if env is None:
        env = os.environ
    if sub_env is None:
        sub_env = SUB_ROOT / ".env"
    if root_env is None:
        root_env = REPO_ROOT / ".env"
    merged: dict[str, str] = {**_file_values(root_env), **_file_values(sub_env), **env}

    kw: dict = {}
    for key, field in [
        ("OLLAMA_HOST", "ollama_host"),
        ("OLLAMA_API_KEY", "ollama_api_key"),
        ("LLM_MODEL", "llm_model"),
        ("YTDS_PORT", "port"),
        ("HF_TOKEN", "hf_token"),
        ("MODEL_A_PATH", "model_a_path"),
        ("MODEL_B_PATH", "model_b_path"),
        ("WHISPER_FT1_PATH", "whisper_ft1_path"),
        ("OLLAMA_HOST_LOCAL", "ollama_host_local"),
        ("LLM_MODEL_LOCAL", "llm_model_local"),
        ("OLLAMA_HOST_VM", "ollama_host_vm"),
        ("LLM_MODEL_VM", "llm_model_vm"),
        ("ELEVENLABS_API_KEYS", "elevenlabs_api_keys"),
        ("ELEVENLABS_MODEL", "elevenlabs_model"),
        ("ELEVENLABS_TTS_KEY", "elevenlabs_tts_key"),
        ("ELEVENLABS_BASE_URL", "elevenlabs_base_url"),
    ]:
        if merged.get(key):
            kw[field] = merged[key]
    gpu = (merged.get("LLM_GPU") or "").strip().lower()
    if gpu:
        if gpu not in LLM_GPUS:
            raise ValueError(f"LLM_GPU must be one of {', '.join(LLM_GPUS)} (or empty), not {merged['LLM_GPU']!r}")
        kw["llm_gpu"] = gpu
    if merged.get("YTDS_DATA_DIR"):
        kw["data_dir"] = _resolve_dir(merged["YTDS_DATA_DIR"])
    if merged.get("YTDS_EXPORT_DIR"):
        kw["export_dir"] = _resolve_dir(merged["YTDS_EXPORT_DIR"])
    return Settings(**kw)


def elevenlabs_keys(settings: Settings) -> list[str]:
    """The ElevenLabs API keys, in order, without blanks."""
    return [k.strip() for k in settings.elevenlabs_api_keys.split(",") if k.strip()]


def export_hf_token(settings: Settings, environ: MutableMapping[str, str] | None = None) -> None:
    """huggingface_hub reads HF_TOKEN from the process environment only, so a token that came from a .env file
    is copied there. A token already set in the environment wins."""
    if environ is None:
        environ = os.environ
    if settings.hf_token:
        environ.setdefault("HF_TOKEN", settings.hf_token)
