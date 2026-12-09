"""Which catalog LLM to start with (spec 2026-12-09 §4) and how an llm entry names its model (§3)."""
from __future__ import annotations

from voicebot.catalog import Entry
from voicebot.config import ConfigError, Settings


def is_file_model(entry: Entry) -> bool:
    """True: entry.model is a .gguf file path (llama-server -m); False: an HF "<repo>:<quant>" reference (-hf)."""
    return entry.model.lower().endswith(".gguf")


def resolve_llm(entries: list[Entry], settings: Settings) -> Entry:
    """LLM_MODEL when set; else the llm entry whose model is LLAMA_HF_REPO (the .env of before the LLM picker)."""
    llms = [e for e in entries if e.kind == "llm"]
    if settings.llm_model:
        for e in llms:
            if e.slug == settings.llm_model:
                return e
        raise ConfigError(f"LLM_MODEL={settings.llm_model!r} is not an llm entry in the catalog")
    for e in llms:
        if e.model == settings.llama_hf_repo:
            return e
    raise ConfigError("LLM_MODEL is not set and LLAMA_HF_REPO matches no llm entry in the catalog")


def startup_llm(entries: list[Entry], settings: Settings) -> Entry | None:
    """The llm entry to start with, or None (no llm role, no dropdown: LLAMA_HF_REPO as before) when LLM_MODEL is
    unset and LLAMA_HF_REPO is a GGUF the catalog does not list. A wrong LLM_MODEL still fails startup."""
    try:
        return resolve_llm(entries, settings)
    except ConfigError:
        if settings.llm_model:
            raise
        import logging
        logging.getLogger(__name__).warning(
            "LLAMA_HF_REPO %s is not in the catalog: the LLM cannot be switched from the UI", settings.llama_hf_repo)
        return None
