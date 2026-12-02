"""CTranslate2 model dirs for faster-whisper: a CT2 dir is used as is; a Hugging Face repo id or a
transformers-format dir is converted once (float16) and cached. Mirrors stt-playground/stt_ui.py resolve_ct2."""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Callable

COPY_FILES = ["tokenizer.json", "preprocessor_config.json"]
_REPO_ID = re.compile(r"^[\w.-]+/[\w.-]+$")


def ct2_cache() -> Path:
    return Path(os.environ.get("VOICE_CT2_CACHE") or Path.home() / ".cache" / "voice-agent" / "ct2")


def _transformers_converter(model: str, copy_files: list[str]):
    from ctranslate2.converters import TransformersConverter

    return TransformersConverter(model, copy_files=copy_files)


def needs_conversion(model: str) -> bool:
    """True for a Hugging Face repo id and for a local dir without model.bin; False for a CT2 dir and for
    names faster-whisper resolves itself (small.en)."""
    p = Path(model)
    if p.is_dir():
        return not (p / "model.bin").exists()
    return not p.exists() and bool(_REPO_ID.match(model))


def ensure_ct2(model: str, cache: Path | None = None, *, converter: Callable | None = None,
               compute_type: str = "float16") -> str:
    """The path faster-whisper should load: the model itself, or its cached CT2 conversion."""
    if not needs_conversion(model):
        return model
    cache = Path(cache) if cache is not None else ct2_cache()
    out = cache / (re.sub(r"[^A-Za-z0-9._-]+", "--", model.strip("/\\")) + "-" + compute_type)
    if (out / "model.bin").exists():
        return str(out)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    (converter or _transformers_converter)(model, COPY_FILES).convert(str(tmp), quantization=compute_type, force=True)
    if not (tmp / "tokenizer.json").exists():  # some repos ship only vocab.json/merges.txt
        from transformers import WhisperTokenizerFast

        WhisperTokenizerFast.from_pretrained(model).backend_tokenizer.save(str(tmp / "tokenizer.json"))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return str(out)
