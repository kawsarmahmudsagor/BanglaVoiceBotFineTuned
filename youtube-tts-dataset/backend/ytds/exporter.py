"""Export a dataset in the platform `tts` layout: wavs/, metadata.csv, curation.json (spec §7)."""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from .config import load_settings
from .pipeline.ttsprep import END_PAUSE_S
from .runner import video_dir, vocals_path
from .splits import assign_splits

EXPORT_STATUSES = ("auto", "approved")
_UNREVIEWED_NEW = ("needs_review", "flagged", "pending_llm")  # with auto: a new clip not yet approved
PAD_S = 0.15
OUT_SR = 24000
HEADER = ["file", "text", "speaker", "split"]
_FILE_ERR_CODES = {"undecodable", "missing_transcript", "missing_audio", "duplicate_file"}
_DROP_WARNINGS = {"duration_out_of_range", "loudness_out_of_range"}


class NothingToExport(Exception):
    """No clip could be rendered into the export; the previous export (if any) is left untouched."""


class UnreviewedTranslated(Exception):
    """Unreviewed clips that would need a reviewer's approval: legacy translated clips, and every clip of the
    new pipeline that is not approved (the name is kept for the API's skip_unreviewed_translated flag)."""

    def __init__(self, count: int):
        super().__init__(f"{count} clip(s) have not been reviewed")
        self.count = count


def _select(store, dataset_id: str) -> tuple[list[dict], int, int]:
    """(exportable clips, unreviewed clips, clips with empty text). Counted as unreviewed and never exported:
    legacy translated clips in needs_review, and new-pipeline clips (text_pick set) that are not approved,
    since nothing of the new pipeline is auto-accepted. Legacy auto clips export as before."""
    clips = store.clips(dataset_id, statuses=[*EXPORT_STATUSES, *_UNREVIEWED_NEW])
    kept: list[dict] = []
    unreviewed = empty = 0
    for c in clips:
        if c.get("text_pick") is not None or c.get("text_src"):  # new pipeline and generated: only approved export
            if c["status"] != "approved":
                unreviewed += 1
                continue
            is_unrev = False
        else:  # legacy: as before
            if c["status"] not in (*EXPORT_STATUSES, "needs_review"):
                continue
            is_unrev = c["status"] == "needs_review"
            if is_unrev and c["text_source"] != "translated":
                continue
        if not (c["text_final"] or "").strip():
            empty += 1
            continue
        if is_unrev:
            unreviewed += 1
            continue
        kept.append(c)
    return kept, unreviewed, empty


def exportable(store, dataset_id: str) -> tuple[list[dict], int]:
    """(clips to export, number of unreviewed clips: legacy translated ones and unapproved new-pipeline ones).
    Legacy flagged-but-unapproved clips are excluded without being counted."""
    kept, unreviewed, _ = _select(store, dataset_id)
    return kept, unreviewed


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                           capture_output=True, text=True, timeout=10)
        return (r.stdout.strip() or None) if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _model_ids(videos: list[dict] = (), settings=None) -> dict:
    """Provenance of the models: the distinct model A / B option ids recorded on `videos`, each with its configured
    folder or repo id (never converts or downloads anything)."""
    from . import models

    out: dict = {"separation": "htdemucs", "vad": "silero-vad"}
    for slot in ("a", "b"):
        ids = sorted({v.get(f"model_{slot}") for v in videos} - {None, ""})
        out[f"model_{slot}"] = [{"id": i, "source": models.source(i, settings) if i in models.BY_ID else None}
                                for i in ids]
    return out


def _write_metadata(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _render(dataset_id: str, clip: dict, data_dir: Path, store=None):
    from dataprep.audio_proc import process_tts

    if clip.get("text_src"):  # generated: the chosen take's prepared wav, exactly its span (keeps the 0.3 s tail)
        take = store.chosen_take(dataset_id, clip["id"])
        if take is None or not take["wav_file"]:
            raise ValueError("take not prepared")
        path = video_dir(data_dir, dataset_id, clip["video_id"]) / take["wav_file"]
        info = sf.info(path)
        sr = info.samplerate
        y, _ = sf.read(path, start=int(round(clip["start_s"] * sr)), stop=int(round(clip["end_s"] * sr)),
                       dtype="float32")
        # a trim that cut into the take's end pause (or before it) gets silence back up to exactly END_PAUSE_S
        cut_s = info.frames / sr - clip["end_s"]
        if cut_s > 1e-3:
            y = np.concatenate([y, np.zeros(int(round(min(END_PAUSE_S, cut_s) * sr)), dtype=np.float32)])
        return process_tts(y, sr, [(0.0, len(y) / sr)], pad_s=0.0, out_sr=OUT_SR)
    path = vocals_path(data_dir, dataset_id, clip["video_id"])
    info = sf.info(path)
    sr = info.samplerate
    # a trim in review is mid-speech: export exactly its span, no pad into the audio the reviewer cut off
    pad = 0.0 if clip.get("cut_from_start_s") is not None else PAD_S
    s0 = max(0.0, clip["start_s"] - pad)
    e0 = min(info.frames / sr, clip["end_s"] + pad)
    y, _ = sf.read(path, start=int(round(s0 * sr)), stop=int(round(e0 * sr)), dtype="float32")
    return process_tts(y, sr, [(clip["start_s"] - s0, clip["end_s"] - s0)], pad_s=PAD_S, out_sr=OUT_SR)


def _synthetic_block(store, dataset_id: str, ds: dict, final: list[dict]) -> dict:
    """curation.json keys of an ElevenLabs dataset: the voice and, per exported clip, the take it came from."""
    videos = store.list_videos(dataset_id)
    stability = {v["id"]: v.get("stability") for v in videos}
    source = {v["id"]: v.get("source") for v in videos}  # sheet | transcript
    clips = []
    for c in final:
        t = store.chosen_take(dataset_id, c["id"]) or {}
        clips.append({"id": c["id"], "conv": c.get("conv"), "turn": c.get("turn"), "take": t.get("take"),
                      "seed": t.get("seed"), "stability": stability.get(c["video_id"]), "text_src": c.get("text_src"),
                      "scribe_cer": t.get("cer"), "checked": bool(c.get("checked")),
                      "input": source.get(c["video_id"])})
    return {"source": "elevenlabs", "synthetic": True,
            "tts": {"model": ds.get("tts_model"), "voice_id": ds.get("voice_id"), "voice_name": ds.get("voice_name")},
            "clips": clips}


def export_dataset(
    store, dataset_id: str, out_dir: Path, on_progress: Callable[[int, int], None], *,
    data_dir: Path, skip_unreviewed_translated: bool = False, settings=None,
) -> dict:
    from app.datasets.validate_audio import validate_audio

    out_dir = Path(out_dir)
    clips, unreviewed, empty = _select(store, dataset_id)
    if unreviewed and not skip_unreviewed_translated:
        raise UnreviewedTranslated(unreviewed)
    ds = store.get_dataset(dataset_id)
    speaker = ds.get("speaker") or ds["name"]
    splits = assign_splits(clips)

    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "wavs").mkdir(parents=True)

    rows: list[dict] = []
    seconds: dict[str, float] = {}
    process_errors = 0
    total = len(clips)
    try:
        for i, c in enumerate(clips, 1):
            try:
                audio = _render(dataset_id, c, Path(data_dir), store)
            except ValueError:
                process_errors += 1
            else:
                rel = f"wavs/{c['id']}.wav"
                sf.write(tmp / rel, audio, OUT_SR, subtype="PCM_16")
                seconds[c["id"]] = len(audio) / OUT_SR
                rows.append({"file": rel, "text": c["text_final"].strip(), "speaker": speaker, "split": splits[c["id"]]})
            on_progress(i, total)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _write_metadata(tmp / "metadata.csv", rows)

    if not rows:
        shutil.rmtree(tmp, ignore_errors=True)
        raise NothingToExport(f"no clip could be rendered ({process_errors} failed)")
    report, valid_rows = validate_audio(tmp, "tts")
    whole = [e for e in report.errors if e.code not in _FILE_ERR_CODES]
    if whole:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"export validation failed: {whole[0].code}: {whole[0].message}")
    valid_files = {r["file"] for r in valid_rows}
    file_of = {r["sample_id"]: r["file"] for r in valid_rows}
    bad = {r["file"] for r in rows} - valid_files
    bad |= {file_of[w.sample_id] for w in report.warnings
            if w.code in _DROP_WARNINGS and w.sample_id in file_of}
    if bad:
        for rel in bad:
            (tmp / rel).unlink(missing_ok=True)
        rows = [r for r in rows if r["file"] not in bad]
        if not rows:
            shutil.rmtree(tmp, ignore_errors=True)
            raise NothingToExport("every clip failed export validation")
        _write_metadata(tmp / "metadata.csv", rows)
    by_file = {f"wavs/{c['id']}.wav": c for c in clips}
    final = [by_file[r["file"]] for r in rows]

    hours = {s: 0.0 for s in ("train", "val", "test")}
    for r in rows:
        hours[r["split"]] += seconds[by_file[r["file"]]["id"]] / 3600
    dropped_s: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for c in store.clips(dataset_id, statuses=["dropped", "rejected"]):
        dropped_s[c["video_id"]][c["drop_reason"] or c["status"]] += c["end_s"] - c["start_s"]
    videos, exported = [], []
    for v in store.list_videos(dataset_id):
        mine = [c for c in final if c["video_id"] == v["id"]]
        if mine:
            exported.append(v)
        videos.append({
            "video_id": v["id"], "url": v["url"], "title": v["title"], "channel": v["channel"],
            "upload_date": v["upload_date"], "license": v["license"], "clips_kept": len(mine),
            "seconds_kept": round(sum(seconds[c["id"]] for c in mine), 3),
            "seconds_dropped": {k: round(s, 3) for k, s in dropped_s[v["id"]].items()},
        })
    curation = {
        "tool": "youtube-tts-dataset", "git_commit": _git_commit(),
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {"id": dataset_id, "name": ds["name"], "speaker": speaker},
        "thresholds": store.get_thresholds().model_dump(), "models": _model_ids(exported, settings or load_settings()),
        "videos": videos,
        "counts": {
            "total_clips": len(final),
            "hours": {k: round(h, 4) for k, h in hours.items()},
            "text_source": dict(Counter(c["text_source"] for c in final)),
            "no_punct": sum(1 for c in final if c["no_punct"]),
            "unreviewed_translated_skipped": unreviewed,
            "empty_text_excluded": empty,
            "process_error": process_errors,
        },
        "validation_dropped": len(bad),
        "commercial_use": False,
    }
    if ds.get("kind") == "elevenlabs":
        curation.update(_synthetic_block(store, dataset_id, ds, final))
    (tmp / "curation.json").write_text(json.dumps(curation, ensure_ascii=False, indent=2), encoding="utf-8")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return {"out_dir": str(out_dir), "clips": len(final), "hours": curation["counts"]["hours"],
            "process_error": process_errors, "empty_text_excluded": empty,
            "validation_dropped": len(bad), "unreviewed_translated_skipped": unreviewed}
