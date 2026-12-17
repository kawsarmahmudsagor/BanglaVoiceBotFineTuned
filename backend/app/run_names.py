"""Readable run names: "Sonya · IndicF5 · from base · Dec 7" (spec docs/superpowers/specs/2026-12-07-run-names-design.md).

The auto name is made once when a run is created and stored on the run; the user may rename. `name.json` in the run
folder mirrors the display name so the voice agent and the playgrounds can show it without the platform.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

SEP = " · "
MAX_NAME = 80
_PAREN = re.compile(r"\s*\([^)]*\)")


def who_part(task: str, speakers: list, dataset: str) -> str:
    """TTS: the distinct speaker labels without "(...)", sorted, joined by " + "; else the dataset name. STT: "STT".
    Any other task: its name upper-cased ("LLM-SFT")."""
    if task == "asr":
        return "STT"
    if task != "tts":
        return (task or "run").upper()
    names = sorted({_PAREN.sub("", str(s)).strip() for s in speakers if s} - {"", "default"})
    return " + ".join(names) if names else dataset


def model_part(base_model: str, backend: str, method: str | None) -> str:
    b, k = (base_model or "").lower(), (backend or "").lower()
    if "indicf5" in b or k == "f5":
        name = "IndicF5"
    elif "chatterbox" in b or k == "chatterbox":
        name = "Chatterbox"
    elif "cosyvoice" in b or k == "cosyvoice":
        name = "CosyVoice"
    elif "fishaudio/s2-pro" in b or k == "fish":
        name = "Fish S2 Pro"
    elif "qwen3-asr" in b or k == "qwen-asr":
        name = "Qwen3-ASR"
    elif "whisper" in b:
        name = "Whisper turbo" if "turbo" in b else "Whisper"
    elif k == "nemo" or "fastconformer" in b:
        name = "FastConformer"
    else:
        name = (base_model or backend or "model").rstrip("/").split("/")[-1]
    return name + (" LoRA" if method == "lora" else "")


def date_part(created: dt.datetime) -> str:
    return f"{created:%b} {created.day}"


def auto_name(*, task: str, speakers: list, dataset: str, base_model: str, backend: str, method: str | None,
              created: dt.datetime, parent: tuple[str, dt.datetime] | None) -> str:
    start = f"from {parent[0]} {date_part(parent[1])}" if parent else None
    parts = [who_part(task, speakers, dataset), model_part(base_model, backend, method)]
    if task == "tts":
        parts.append(start or "from base")
    else:
        parts.append(dataset)
        if start:
            parts.append(start)
    return SEP.join(parts + [date_part(created)])


def uniquify(name: str, taken: set[str]) -> str:
    if name not in taken:
        return name
    n = 2
    while f"{name} ({n})" in taken:
        n += 1
    return f"{name} ({n})"


def write_name_file(run_dir: Path, run_id: str, name: str, auto: str | None) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "name.json").write_text(
        json.dumps({"run_id": run_id, "name": name, "auto_name": auto}, ensure_ascii=False), encoding="utf-8")


def read_speakers(version_path: str) -> list[str]:
    """Distinct speaker labels of a dataset version (sorted); [] when the manifest or its speaker column is missing."""
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(Path(version_path) / "manifest.parquet", columns=["speaker"])
        return sorted({str(s) for s in table.column("speaker").to_pylist() if s})
    except Exception:  # noqa: BLE001 - a name falls back to the dataset; never fail run creation over it
        return []
