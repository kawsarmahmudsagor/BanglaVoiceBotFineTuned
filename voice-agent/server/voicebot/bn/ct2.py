"""CTranslate2 model dirs for faster-whisper: a CT2 dir is used as is; a Hugging Face repo id or a
transformers-format dir is converted once (float16) and cached. Mirrors stt-playground/stt_ui.py resolve_ct2."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Callable

# Only preprocessor_config.json: TransformersConverter raises before converting when a copy_files entry is missing, and
# many Whisper repos ship vocab.json/merges.txt instead of tokenizer.json (mozilla-ai/whisper-large-v3-turbo-bn does).
# tokenizer.json is written by _save_tokenizer, as stt-playground/stt_ui.py resolve_ct2 does.
COPY_FILES = ["preprocessor_config.json"]
_REPO_ID = re.compile(r"^[\w.-]+/[\w.-]+$")


def ct2_cache() -> Path:
    return Path(os.environ.get("VOICE_CT2_CACHE") or Path.home() / ".cache" / "voice-agent" / "ct2")


def _transformers_converter(model: str, copy_files: list[str]):
    from voicebot.bn.whisper_fixes import load_torch_first

    load_torch_first()   # the venv's cuBLAS before ctranslate2 loads one (see load_torch_first)
    from ctranslate2.converters import TransformersConverter

    return TransformersConverter(model, copy_files=copy_files)


def _save_tokenizer(model: str, path: Path) -> None:
    """tokenizer.json for faster-whisper, built from whatever tokenizer files the model has (tokenizer.json or
    vocab.json + merges.txt)."""
    from transformers import WhisperTokenizerFast

    WhisperTokenizerFast.from_pretrained(model).backend_tokenizer.save(str(path))


def needs_conversion(model: str) -> bool:
    """True for a Hugging Face repo id and for a local dir without model.bin; False for a CT2 dir and for
    names faster-whisper resolves itself (small.en)."""
    p = Path(model)
    if p.is_dir():
        return not (p / "model.bin").exists()
    return not p.exists() and bool(_REPO_ID.match(model))


STAMP_FILES = {"config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json",
               "tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json",
               "normalizer.json"}
STAMP_SUFFIXES = (".safetensors", ".bin")   # weights (and their shards)


def _source_stamp(model: str) -> str:
    """For a local dir: a short hash of its model files' names, sizes and mtimes (config, weights, tokenizer and
    preprocessor files at the top level), so a retrained model at the same path gets a new cache entry while logs or
    other files written into a run dir do not force a reconversion. "" for a Hugging Face repo id (its name is the
    key)."""
    p = Path(model)
    if not p.is_dir():
        return ""
    h = hashlib.sha1()
    for f in sorted(x for x in p.iterdir()
                    if x.is_file() and (x.name in STAMP_FILES or x.name.endswith(STAMP_SUFFIXES))):
        st = f.stat()
        h.update(f"{f.relative_to(p).as_posix()}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    return "-" + h.hexdigest()[:10]


def ensure_ct2(model: str, cache: Path | None = None, *, converter: Callable | None = None,
               compute_type: str = "float16") -> str:
    """The path faster-whisper should load: the model itself, or its cached CT2 conversion. Concurrent conversions of
    the same model each write their own .part dir; the first to finish is kept."""
    if not needs_conversion(model):
        return model
    cache = Path(cache) if cache is not None else ct2_cache()
    out = cache / (re.sub(r"[^A-Za-z0-9._-]+", "--", model.strip("/\\")) + _source_stamp(model) + "-" + compute_type)
    if (out / "model.bin").exists():
        return str(out)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.part")
    (converter or _transformers_converter)(model, COPY_FILES).convert(str(tmp), quantization=compute_type, force=True)
    if not (tmp / "tokenizer.json").exists():
        _save_tokenizer(model, tmp / "tokenizer.json")
    if (out / "model.bin").exists():   # another conversion finished first
        shutil.rmtree(tmp, ignore_errors=True)
        return str(out)
    shutil.rmtree(out, ignore_errors=True)   # an incomplete dir (no model.bin)
    try:
        tmp.rename(out)
    except OSError:
        if not (out / "model.bin").exists():
            raise
        shutil.rmtree(tmp, ignore_errors=True)   # lost the race to another conversion
    return str(out)
