"""Fish converter. Per split the layout upstream's tools expect: `<split>/audio/<speaker>/<sample_id><ext>` (hard link of the
source clip, else a copy) + `.lab` (normalised text) + `.npy` (VQ tokens from tools/vqgan/extract_vq.py), and
`<split>/protos/*.protos` (tools/llama/build_dataset.py); one `refs/<speaker>.wav|txt` (44.1 kHz) per speaker.

The two upstream tools run as subprocesses with cwd = the fish-speech checkout (extract_vq composes its Hydra config
relative to its own file). Light module: no torch / fish_speech imports.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from app.core.backend_kit.audio_refs import probe_duration, probed_rows, progress_ticker
from app.core.contract import RunConfig
from app.core.prepare import BuildResult, PrepareError, PrepSpec, Skip, empty_split_error
from app.core.text import BN_NORMALIZE_VERSION
from app.core.tts_refs import DEFAULT_SPEAKER, pick_reference

from ..code import BASE_REPO, BASE_REVISION, CODE_REVISION
from ..text import TEXT_FN_VERSION, fish_text

DEFAULT_MIN_SECONDS = 0.5
DEFAULT_MAX_SECONDS = 30
DEFAULT_VQ_BATCH_SIZE = 4   # extract_vq --batch-size; 16 OOMs on the 32 GB card (2026-12-17), 4 is fine
BUILD_WORKERS = 16          # build_dataset --num-workers
CODEC_CONFIG = "modded_dac_vq"
REF_SAMPLE_RATE = 44100     # the S2 Pro codec's rate
REF_MIN_SECONDS = 5.0
# fish_speech.utils.file.AUDIO_EXTENSIONS: what extract_vq lists in a folder
AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".flac", ".ogg", ".m4a", ".wma", ".aac", ".aiff", ".aif", ".aifc"})

# The subprocess runner (a module attribute so tests can replace it).
run_command = subprocess.run


def prep_opts(cfg: RunConfig) -> dict:
    p = cfg.hparams.get("prepare") or {}
    return {"min_seconds": float(p.get("min_seconds", DEFAULT_MIN_SECONDS)),
            "max_seconds": float(p.get("max_seconds", DEFAULT_MAX_SECONDS)),
            "vq_batch_size": int(p.get("vq_batch_size", DEFAULT_VQ_BATCH_SIZE))}


def fish_spec(cfg: RunConfig) -> PrepSpec:
    """The prepared-data cache key (vq_batch_size changes nothing in the output, so it is not part of it)."""
    o = prep_opts(cfg)
    return PrepSpec(family="fish", version=1, params={
        "base_model": BASE_REPO,
        "base_revision": BASE_REVISION,
        "code_revision": CODE_REVISION,
        "bn_normalize_version": BN_NORMALIZE_VERSION,
        "text_fn_version": TEXT_FN_VERSION,
        "min_seconds": o["min_seconds"],
        "max_seconds": o["max_seconds"],
        "codec_config": CODEC_CONFIG,
    })


def _safe(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]', "_", name) or DEFAULT_SPEAKER


def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:  # another filesystem, or links not allowed
        shutil.copy2(src, dst)


def write_lab_tree(rows: list[dict], out_split: Path, probe: Callable, link: Callable | None = None, *,
                   min_seconds: float = DEFAULT_MIN_SECONDS, max_seconds: float = DEFAULT_MAX_SECONDS,
                   tick: Callable[[int], None] = lambda n: None) -> tuple[list[dict], list[Skip]]:
    """audio/<speaker>/<sample_id><ext> + .lab for each usable row. Returns (kept rows, skips); a kept row carries
    sample_id, speaker, audio_path (resolved source), text (normalised), duration_s and wav (its path in the tree)."""
    link = link or _link
    split = out_split.name
    kept: list[dict] = []
    skipped: list[Skip] = []
    for row, res in probed_rows(rows, probe, tick):
        sid = str(row.get("sample_id", ""))

        def skip(reason: str) -> None:
            skipped.append(Skip(sample_id=sid, split=split, reason=reason))

        if isinstance(res, Exception):
            skip(f"undecodable audio: {type(res).__name__}")
            continue
        seconds = float(res)
        if seconds < min_seconds:
            skip(f"duration {seconds:.1f} s < {min_seconds:g} s")
            continue
        if seconds > max_seconds:
            skip(f"duration {seconds:.1f} s > {max_seconds:g} s")
            continue
        text = fish_text(str(row.get("text") or ""))
        if not text:
            skip("empty text")
            continue
        src = Path(row["audio_path"])
        ext = src.suffix.lower()
        if ext not in AUDIO_EXTENSIONS:
            skip(f"audio format {ext or '(none)'} is not read by extract_vq")
            continue
        speaker = str(row.get("speaker") or DEFAULT_SPEAKER)
        d = out_split / "audio" / _safe(speaker)
        d.mkdir(parents=True, exist_ok=True)
        wav = d / f"{_safe(sid)}{ext}"
        link(src, wav)
        wav.with_suffix(".lab").write_text(text, encoding="utf-8")
        kept.append({"sample_id": sid, "speaker": speaker, "audio_path": str(src.resolve()), "text": text,
                     "duration_s": round(seconds, 3), "wav": wav})
    return kept, skipped


def _env(upstream: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(upstream), *filter(None, [env.get("PYTHONPATH")])])
    return env


def _run(runner: Callable, argv: list[str], upstream: Path, tool: str) -> None:
    # Output is not captured: it goes to the phase's own stdout/stderr (the run's logs/).
    res = runner(argv, cwd=str(upstream), env=_env(upstream), check=False)
    if res.returncode != 0:
        raise PrepareError(f"{tool} failed (exit {res.returncode}); see logs/stderr.log")


def run_tools(split_dir: Path, kept: list[dict], *, python: str, upstream: Path, codec: Path, vq_batch_size: int,
              runner: Callable | None = None) -> tuple[list[dict], list[Skip]]:
    """extract_vq (a .npy per clip), then build_dataset (protos/). A clip extract_vq left without a .npy is skipped
    (its audio + .lab removed before build_dataset). Returns (kept rows, skips)."""
    runner = runner or run_command
    audio = split_dir / "audio"
    _run(runner, [python, "tools/vqgan/extract_vq.py", str(audio), "--num-workers", "1",
                  "--batch-size", str(vq_batch_size), "--config-name", CODEC_CONFIG, "--checkpoint-path", str(codec)],
         upstream, "extract_vq")
    ok: list[dict] = []
    skipped: list[Skip] = []
    for r in kept:
        wav = Path(r["wav"])
        if wav.with_suffix(".npy").is_file():
            ok.append(r)
            continue
        skipped.append(Skip(sample_id=r["sample_id"], split=split_dir.name,
                            reason="no VQ tokens (extract_vq skipped the file)"))
        wav.unlink(missing_ok=True)
        wav.with_suffix(".lab").unlink(missing_ok=True)
    if not ok:
        return ok, skipped
    protos = split_dir / "protos"
    _run(runner, [python, "tools/llama/build_dataset.py", "--input", str(audio), "--output", str(protos),
                  "--text-extension", ".lab", "--num-workers", str(BUILD_WORKERS)], upstream, "build_dataset")
    if not any(protos.glob("*.protos")):
        raise PrepareError(f"build_dataset wrote no .protos files to {protos}; see logs/stderr.log")
    return ok, skipped


def _write_refs(out: Path, recs: list[dict], load: Callable) -> None:
    from app.core.backend_kit.audio import trailing_silence_s, write_wav

    def tail(r: dict) -> float:
        return trailing_silence_s(load(r["audio_path"], REF_SAMPLE_RATE), REF_SAMPLE_RATE)

    for spk, r in pick_reference(recs, tail_s=tail).items():
        if r["duration_s"] < REF_MIN_SECONDS:
            print(f"warning: reference clip for speaker {spk} is {r['duration_s']:.1f} s (< {REF_MIN_SECONDS:.0f} s)",
                  file=sys.stderr)
        name = _safe(spk)
        write_wav(out / "refs" / f"{name}.wav", load(r["audio_path"], REF_SAMPLE_RATE), REF_SAMPLE_RATE)
        (out / "refs" / f"{name}.txt").write_text(r["text"], encoding="utf-8")


def build_fish(codec: Path, rep=None, *, upstream: Path, python: str | None = None,
               min_seconds: float = DEFAULT_MIN_SECONDS, max_seconds: float = DEFAULT_MAX_SECONDS,
               vq_batch_size: int = DEFAULT_VQ_BATCH_SIZE, probe: Callable | None = None,
               loader: Callable | None = None, runner: Callable | None = None,
               link: Callable | None = None) -> Callable[[dict[str, list[dict]], Path], BuildResult]:
    """The ensure_prepared builder."""
    python = python or sys.executable

    def build(rows: dict[str, list[dict]], out: Path) -> BuildResult:
        out.mkdir(parents=True, exist_ok=True)
        load = loader
        if load is None:
            from app.core.backend_kit.audio import load_audio as load
        tick = progress_ticker(rep, sum(len(v) for v in rows.values()))
        counts: dict[str, int] = {}
        skipped: list[Skip] = []
        kept_all: list[dict] = []
        files: list[str] = []
        for split, items in rows.items():
            split_dir = out / split
            split_dir.mkdir(parents=True, exist_ok=True)
            kept, sk = write_lab_tree(items, split_dir, probe or probe_duration, link, min_seconds=min_seconds,
                                      max_seconds=max_seconds, tick=tick)
            skipped.extend(sk)
            if not kept:
                raise empty_split_error(split, skipped)
            kept, sk = run_tools(split_dir, kept, python=python, upstream=upstream, codec=codec,
                                 vq_batch_size=vq_batch_size, runner=runner)
            skipped.extend(sk)
            if not kept:
                raise empty_split_error(split, skipped)
            counts[split] = len(kept)
            kept_all.extend(kept)
            files.extend(sorted(f"{split}/protos/{p.name}" for p in (split_dir / "protos").glob("*.protos")))
        _write_refs(out, kept_all, load)
        return BuildResult(counts=counts, skipped=skipped, files=files)

    return build
