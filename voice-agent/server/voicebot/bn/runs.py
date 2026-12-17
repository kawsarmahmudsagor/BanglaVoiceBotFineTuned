"""Fine-tuned runs of the training platform as catalog entries, so a new run shows up without editing
catalog.toml. Layout (tts-playground/registry.py, stt-playground/registry.py): <root>/r-*/config.json,
export/manifest.json (artifacts [{path, format}]), eval/results.json. Only finished runs (an export manifest)
with a supported export are listed: ct2 (STT), f5-ckpt / chatterbox-dir / cosyvoice-dir / fish-dir (TTS), gguf
(llm-sft: LLM). A fish-dir run (Fish Audio S2 Pro LoRA merged by the platform's fish backend) runs on engine "fish"
(voicebot.bn.fish_tts) with the server options of the catalog's S2 Pro entry."""
from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

from voicebot.catalog import CatalogError, Entry, _validate, load_catalog

log = logging.getLogger(__name__)

TTS_FAMILY = {"f5-ckpt": "f5", "chatterbox-dir": "chatterbox", "cosyvoice-dir": "cosyvoice", "fish-dir": "fish"}
FISH_FORMAT = "fish-dir"
# Inherited by a fish-dir run from the catalog's engine = "fish" entry (the fish-speech checkout, port, compile).
FISH_SERVER_OPTIONS = ("server_dir", "port", "compile")


def _json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def run_name(run: Path) -> str | None:
    """The run's readable name from <run>/name.json (written by the platform), or None if missing or unreadable."""
    name = _json(Path(run) / "name.json").get("name")
    return (name.strip() or None) if isinstance(name, str) else None


LLM_VRAM_OVERHEAD_MB = 1200  # KV cache (LLAMA_CTX 8192) and CUDA buffers on top of the GGUF weights


def _llm_entry(run: Path, cfg: dict) -> Entry | None:
    """A finished llm-sft run with a gguf export (a .gguf file); runs trained on a smoke-* dataset are skipped."""
    train = ((cfg.get("datasets") or {}).get("train") or {}).get("name", "?")
    if str(train).startswith("smoke-"):
        return None
    arts = _json(run / "export" / "manifest.json").get("artifacts")
    for art in arts if isinstance(arts, list) else []:
        if not isinstance(art, dict) or art.get("format") != "gguf":
            continue
        gguf = run / "export" / str(art.get("path", ""))
        if gguf.suffix.lower() != ".gguf" or not gguf.is_file():
            continue
        base = str(cfg.get("base_model") or "").lower()
        family = "gemma" if "gemma" in base else "qwen" if "qwen" in base else "llm"
        readable = run_name(run)
        label = f"{readable} ({run.name})" if readable else f"FT · {cfg.get('base_model') or 'llm'} · {run.name} · {train} · gguf"
        return Entry(slug=run.name, kind="llm", role=None, engine="llamacpp", model=str(gguf), device="cuda",
                     family=family, vram_mb=gguf.stat().st_size // (1024 * 1024) + LLM_VRAM_OVERHEAD_MB, label=label,
                     options={"dataset": train, "run": run.name})
    return None


def _run_entry(run: Path) -> Entry | None:
    cfg = _json(run / "config.json")
    task = cfg.get("task")
    if task == "llm-sft":
        return _llm_entry(run, cfg)
    if task not in ("asr", "tts"):
        return None
    arts = _json(run / "export" / "manifest.json").get("artifacts")
    wanted = ("ct2",) if task == "asr" else tuple(TTS_FAMILY)
    for art in arts if isinstance(arts, list) else []:
        if not isinstance(art, dict) or art.get("format") not in wanted:
            continue
        export = run / "export" / str(art.get("path", ""))
        if not export.is_dir():
            continue
        fmt = art["format"]
        train = ((cfg.get("datasets") or {}).get("train") or {}).get("name", "?")
        metrics = _json(run / "eval" / "results.json").get("metrics") or {}
        score = metrics.get("wer" if task == "asr" else "cer")
        name = "WER" if task == "asr" else "CER"
        score_text = f", eval {name} {score:.1%}" if isinstance(score, (int, float)) else ""
        readable = run_name(run)
        if readable:
            label = f"{readable}{score_text} ({run.name})"
        else:
            label = f"FT · {cfg.get('base_model') or cfg.get('backend') or task} · {run.name} · {train} · {fmt} export"
            label += score_text
        if task == "asr":
            return Entry(slug=run.name, kind="stt", role="final", engine="faster_whisper", model=str(export),
                         device="cuda", family="faster-whisper", language="bn", label=label,
                         options={"compute_type": "float16"})
        options = {"dataset": train, "run": run.name}
        if readable:
            options["run_name"] = readable
        if fmt == FISH_FORMAT:   # the S2 Pro server loads the export dir (config.json, model.pth, codec.pth)
            options["refs_dir"] = [str(export / "refs")]
            return Entry(slug=run.name, kind="tts", role=None, engine="fish", model=str(export), device="cuda",
                         family="fish", label=label, options=options)
        if (export / "refs").is_dir():
            options["refs_dir"] = str(export / "refs")
        return Entry(slug=run.name, kind="tts", role=None, engine="worker", model=str(export), device="cuda",
                     family=TTS_FAMILY[fmt], label=label, options=options)
    return None


def scan_runs(root: Path) -> list[Entry]:
    """The finished runs under the root, newest first (run dir mtime). A missing root gives []."""
    root = Path(root)
    try:
        runs = sorted((r for r in root.glob("r-*") if r.is_dir()), key=lambda r: r.stat().st_mtime, reverse=True)
    except OSError:
        return []
    out = []
    for run in runs:
        try:
            entry = _run_entry(run)
            if entry is not None:
                _validate(entry)
                out.append(entry)
        except (CatalogError, OSError, ValueError):
            log.warning("skipping run %s", run.name, exc_info=True)
    return out


def _with_fish_base(e: Entry, base: Entry | None) -> Entry:
    """A fish-dir run with the S2 Pro catalog entry's server options and VRAM, its own refs first, then the entry's
    refs_dir (the long voices). No base entry: the run as scanned (fish_tts defaults)."""
    if base is None:
        return e
    opts = dict(e.options)
    base_opts = base.options or {}
    opts.update({k: base_opts[k] for k in FISH_SERVER_OPTIONS if k in base_opts})
    base_refs = base_opts.get("refs_dir")
    base_refs = [] if not base_refs else [base_refs] if isinstance(base_refs, str) else list(base_refs)
    opts["refs_dir"] = list(opts.get("refs_dir") or []) + [str(d) for d in base_refs]
    return replace(e, options=opts, vram_mb=base.vram_mb or e.vram_mb)


def load_entries(catalog: Path, runs_root: Path) -> list[Entry]:
    """The base catalog, then the runs newest first; a run whose slug is already taken is dropped. A catalog llm entry
    that names a .gguf file missing on this machine is left out (such files are built on the VM only), and so is a fish
    (S2 Pro) entry whose checkpoint directory is missing. A fish-dir run takes server_dir/port/compile, vram_mb and
    the long refs from the first engine = "fish" catalog entry, also when that entry is left out (no base weights)."""
    raw = load_catalog(catalog)
    fish_base = next((e for e in raw if e.engine == "fish"), None)
    entries = []
    for e in raw:
        if e.kind == "llm" and e.model.lower().endswith(".gguf") and not Path(e.model).is_file():
            log.info("catalog llm %s left out: %s not found", e.slug, e.model)
            continue
        if e.engine == "fish" and not Path(e.model).is_dir():   # S2 Pro weights live on the VM only
            log.info("catalog tts %s left out: %s not found", e.slug, e.model)
            continue
        entries.append(e)
    seen = {e.slug for e in entries}
    for e in scan_runs(runs_root):
        if e.slug not in seen:
            seen.add(e.slug)
            entries.append(_with_fish_base(e, fish_base) if e.engine == "fish" else e)
    return entries
