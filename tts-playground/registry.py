"""Model registry for the TTS playground: base models plus every TTS checkpoint the training platform wrote.

Runs are discovered from TTS_RUNS_ROOT (default /srv/mlops/runs) on each call. Per run one entry: its export
(f5-ckpt / cosyvoice-dir), else the `final` checkpoint once it holds `.complete`. Reference clips are the *.wav
files of the entry's refs dir that have a matching *.txt transcript.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

RUNS_ROOT = Path(os.environ.get("TTS_RUNS_ROOT", "/srv/mlops/runs"))
UPLOAD = "Upload…"
_BACKENDS = ("f5", "cosyvoice")


@dataclass(frozen=True)
class Entry:
    label: str
    family: str
    ckpt: str
    refs_dir: Path | None
    run: str | None


@dataclass(frozen=True)
class Ref:
    label: str
    wav: Path
    text: str


BASE_MODELS = [
    Entry("Base · IndicF5 (ai4bharat)", "f5", "ai4bharat/IndicF5", None, None),
    Entry("Base · Bengali CosyVoice3 (kawshikbuet17)", "cosyvoice", "kawshikbuet17/bengali-cosyvoice3-tts", None, None),
    Entry("Base · Fun-CosyVoice3 0.5B (FunAudioLLM)", "cosyvoice", "FunAudioLLM/Fun-CosyVoice3-0.5B-2512", None, None),
]


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _json(path: Path) -> dict:
    data = _load(path)
    return data if isinstance(data, dict) else {}


def _prepared_refs(run: Path) -> Path | None:
    data = _load(run / "prepared_refs.json")
    for item in data if isinstance(data, list) else []:
        if isinstance(item, dict) and item.get("role") == "train" and item.get("path"):
            refs = Path(item["path"]) / "refs"
            if refs.is_dir():
                return refs
    return None


def _run_entry(run: Path) -> Entry | None:
    cfg = _json(run / "config.json")
    backend = cfg.get("backend")
    if cfg.get("task") != "tts" or backend not in _BACKENDS:
        return None
    train = ((cfg.get("datasets") or {}).get("train") or {}).get("name", "?")
    desc = f"FT · {backend} · {run.name} · {train}"
    status = _json(run / "status.json")
    msg = str(status.get("message", "")).lower()
    failed = status.get("phase") != "export" and any(w in msg for w in ("error", "killed", "failed"))
    ckpt, kind, export_dir = None, None, None
    arts = _json(run / "export" / "manifest.json").get("artifacts")
    for art in arts if isinstance(arts, list) else []:
        if not isinstance(art, dict):
            continue
        p = run / "export" / art.get("path", "")
        if p.is_dir():
            ckpt, kind, export_dir = p, f"{art.get('format')} export", p
            cer = (_json(run / "eval" / "results.json").get("metrics") or {}).get("cer")
            if isinstance(cer, (int, float)):
                kind += f", eval CER {cer:.1%}"
            break
    final = run / "checkpoints" / "final"
    if ckpt is None and (final / ".complete").exists():
        ckpt, kind = final, "final"
    if ckpt is None:
        return None
    refs = export_dir / "refs" if export_dir and (export_dir / "refs").is_dir() else _prepared_refs(run)
    return Entry(f"{desc} · {kind}" + (" · run failed" if failed else ""), backend, str(ckpt), refs, run.name)


def registry(root: Path | None = None) -> list[Entry]:
    """Base models, then the TTS runs newest first (by run dir mtime)."""
    root = Path(root) if root is not None else RUNS_ROOT
    runs = sorted((r for r in root.glob("r-*") if r.is_dir()), key=lambda r: r.stat().st_mtime, reverse=True)
    return list(BASE_MODELS) + [e for e in map(_run_entry, runs) if e]


def _clips(refs_dir: Path | None, suffix: str) -> list[Ref]:
    if refs_dir is None or not refs_dir.is_dir():
        return []
    out = []
    for wav in sorted(refs_dir.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        if txt.is_file():
            text = txt.read_text(encoding="utf-8").strip()
            if text:
                out.append(Ref(wav.stem + suffix, wav, text))
    return out


def refs_for(entry: Entry, entries: list[Entry]) -> list[Ref]:
    """Usable reference clips: the entry's own, or (base models) every run's labelled `<speaker> (<run>)`."""
    if entry.refs_dir is not None:
        return _clips(entry.refs_dir, "")
    if entry.run is not None:
        return []
    return [r for e in entries if e.run for r in _clips(e.refs_dir, f" ({e.run})")]
