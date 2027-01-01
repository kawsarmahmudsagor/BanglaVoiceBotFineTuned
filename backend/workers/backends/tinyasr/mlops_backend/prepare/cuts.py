"""lhotse cut manifests for the tinyasr trainer. The cuts REFERENCE the source audio (any rate soundfile reads; lhotse
resamples to 16 kHz while training), so nothing is copied:

  train/<group>.jsonl.gz   one file per value of the dataset's `channel` column ("all" without one), rows shuffled,
                           because the trainer reads each file in order and mixes the files by weight
  <split>.jsonl.gz         every other split, shuffled
  groups.json              {group: {"clips", "hours"}} of train

Transcripts keep their punctuation (the model writes it): only NFC, spaces and typographic marks are unified.
"""
from __future__ import annotations

import gzip
import itertools
import json
import random
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path

from app.core.backend_kit.audio_refs import SAMPLE_RATE, probed_rows, progress_ticker
from app.core.prepare import BuildResult, PrepSpec, Skip, empty_split_error

MIN_SECONDS, MAX_SECONDS = 1.0, 30.0   # the trainer drops cuts under 1 s and over 30.5 s
# The double quote is the model's end-of-utterance token, never text. Dashes and single quotes have one form in its data.
_MARKS = str.maketrans({"’": "'", "‘": "'", "–": "-", "৷": "।", "|": "।",
                        **dict.fromkeys('"“”„«»', None), **dict.fromkeys(map(chr, (0x200B, 0xFEFF)), None)})


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_MARKS)
    text = "".join(c for c in text if c.isspace() or unicodedata.category(c) != "Cc")
    return re.sub(r"\s+", " ", text).strip()


def group_name(row: dict) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(row.get("channel") or "all")) or "all"


def cuts_spec(cfg, tokenizer_sha16: str) -> PrepSpec:
    return PrepSpec(family="tinyasr-cuts", version=1, params={
        "sample_rate": SAMPLE_RATE, "min_seconds": MIN_SECONDS, "max_seconds": MAX_SECONDS,
        "tokenizer_sha16": tokenizer_sha16, "seed": cfg.seed, "storage": "audio-ref"})


def probe_recording(path):
    """(source rate, samples, channels) from the file header."""
    import soundfile as sf

    i = sf.info(str(path))
    return int(i.samplerate), int(i.frames), int(i.channels)


def cut_record(cid: str, path: str, rate: int, samples: int, text: str, lang: str) -> dict:
    """One lhotse MonoCut as JSON, resampled to 16 kHz at load when the source has another rate."""
    rec: dict = {"id": cid, "sources": [{"type": "file", "channels": [0], "source": path}], "sampling_rate": rate,
                 "num_samples": samples, "duration": samples / rate, "channel_ids": [0]}
    if rate != SAMPLE_RATE:
        n = int(samples * SAMPLE_RATE / rate + 0.5)
        rec.update(sampling_rate=SAMPLE_RATE, num_samples=n, duration=n / SAMPLE_RATE, transforms=[
            {"name": "Resample", "kwargs": {"source_sampling_rate": rate, "target_sampling_rate": SAMPLE_RATE}}])
    sup = {"id": cid, "recording_id": cid, "start": 0.0, "duration": rec["duration"], "channel": 0, "text": text,
           "language": lang}
    return {"id": cid, "start": 0, "duration": rec["duration"], "channel": 0, "supervisions": [sup], "recording": rec,
            "type": "MonoCut"}


def build_cuts(unknown: Callable[[str], str], lang: str, seed: int, rep=None, probe: Callable = probe_recording
               ) -> Callable[[dict[str, list[dict]], Path], BuildResult]:
    """unknown(text) -> the characters the tokenizer doesn't have ("" when it covers the text)."""
    def build(rows: dict[str, list[dict]], out: Path) -> BuildResult:
        tick = progress_ticker(rep, sum(len(v) for v in rows.values()))
        counts, files, skipped = {}, [], []
        for split, items in rows.items():
            groups: dict[str, list[dict]] = {}
            for n, (row, res) in enumerate(probed_rows(items, probe, tick)):
                reason, text = _check(row, res, unknown)
                if reason:
                    skipped.append(Skip(sample_id=str(row.get("sample_id", "")), split=split, reason=reason))
                    continue
                cut = cut_record(f"{split}-{n}", str(Path(row["audio_path"]).resolve()), res[0], res[1], text, lang)
                groups.setdefault(group_name(row) if split == "train" else "", []).append(cut)
            if not groups:
                raise empty_split_error(split, skipped)
            counts[split] = sum(map(len, groups.values()))
            for g, cuts in sorted(groups.items()):
                random.Random(seed).shuffle(cuts)
                name = f"train/{g}.jsonl.gz" if split == "train" else f"{split}.jsonl.gz"
                write_cuts(out / name, cuts)
                files.append(name)
            if split == "train":
                (out / "groups.json").write_text(json.dumps(
                    {g: {"clips": len(c), "hours": sum(x["duration"] for x in c) / 3600} for g, c in groups.items()},
                    indent=2), encoding="utf-8")
                files.append("groups.json")
        return BuildResult(counts=counts, skipped=skipped, files=files)

    return build


def _check(row: dict, res, unknown) -> tuple[str | None, str]:
    if isinstance(res, Exception):
        return f"undecodable audio: {type(res).__name__}", ""
    rate, samples, channels = res
    if channels != 1:
        return f"{channels} audio channels (mono only)", ""
    if not MIN_SECONDS <= samples / rate <= MAX_SECONDS:
        return f"duration outside {MIN_SECONDS:g}-{MAX_SECONDS:g} s", ""
    text = clean_text(row["text"])
    if not text:
        return "empty text", ""
    if bad := unknown(text):
        return f"characters the tokenizer lacks: {bad}", ""
    return None, text


def write_cuts(path: Path, cuts: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as f:
        for c in cuts:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def head_cuts(src: Path, dst: Path, n: int, at_least: int = 10) -> int:
    """The first n cuts of a (shuffled) file. A tiny set is repeated up to `at_least` cuts: the trainer's sampler sorts
    the validation clips into 10 length buckets and needs one clip for each."""
    with gzip.open(src, "rt", encoding="utf-8") as f:
        cuts = [json.loads(line) for line in itertools.islice(f, n)]
    out = cuts + [{**cuts[i % len(cuts)], "id": f"again-{i}"} for i in range(at_least - len(cuts))]
    write_cuts(dst, out)
    return len(out)
