"""Cut stage: join the kept parts of a video into one continuous recording, with a time map.

The Studio user marks ranges to DELETE (CapCut style); `keep_from_removed` turns them into the kept parts and
`cut_audio` joins those with no gap (a 10 ms linear fade-out / fade-in on each side of a splice, against clicks).
The map has one entry per kept part, so `to_orig` maps a cut time back to the original video. The pipeline itself
treats the whole cut audio as one range (`range_spans`): pieces and clips may run across a splice.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

MIN_RANGE_S = 1.0  # a kept part shorter than this is dropped
FADE_S = 0.01  # linear fade on each side of a splice


class BadCuts(ValueError):
    pass


def _merge(rs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort and merge overlapping or touching ranges."""
    merged: list[list[float]] = []
    for s, e in sorted(rs):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def _clamped(cuts, duration_s: float) -> list[tuple[float, float]]:
    rs = []
    for c in cuts or []:
        s, e = float(c[0]), float(c[1])
        if s >= e:
            raise BadCuts(f"range start {s} must be before end {e}")
        s, e = max(0.0, s), min(float(duration_s), e)
        if s < e:
            rs.append((s, e))
    return rs


def normalize_ranges(cuts, duration_s: float) -> list[tuple[float, float]]:
    """KEEP ranges checked, clamped to [0, duration], merged; parts shorter than MIN_RANGE_S dropped.
    None or [] = the whole video."""
    if not cuts:
        return [(0.0, float(duration_s))]
    out = [(s, e) for s, e in _merge(_clamped(cuts, duration_s)) if e - s >= MIN_RANGE_S]
    if not out:
        raise BadCuts("no usable ranges")
    return out


def merge_removed(removed, duration_s: float) -> list[tuple[float, float]]:
    """REMOVED ranges checked (start < end, else BadCuts), clamped to [0, duration], sorted and merged.
    Short removals are kept: deleting a cough is fine."""
    return _merge(_clamped(removed, duration_s))


def keep_from_removed(removed, duration_s: float) -> list[tuple[float, float]]:
    """The parts of [0, duration] left after deleting `removed` (None or [] = the whole video). Kept parts
    shorter than MIN_RANGE_S are dropped; nothing left raises BadCuts."""
    duration_s = float(duration_s)
    keep, pos = [], 0.0
    for s, e in merge_removed(removed, duration_s):
        keep.append((pos, s))
        pos = e
    keep.append((pos, duration_s))
    out = [(s, e) for s, e in keep if e - s >= MIN_RANGE_S]
    if not out:
        raise BadCuts("nothing left after removing these ranges")
    return out


def _fade(a: np.ndarray, n: int, out: bool) -> None:
    """In place: linear fade-out over the last n samples, or fade-in over the first n."""
    n = min(n, len(a))
    if n <= 0:
        return
    ramp = np.linspace(0.0, 1.0, n, dtype="float32")[:, None]
    if out:
        a[-n:] *= ramp[::-1]
    else:
        a[:n] *= ramp


def cut_audio(audio_wav: Path, out_dir: Path, cuts) -> list[dict]:
    """Join the KEEP ranges `cuts` (None = whole file) of `audio_wav` with no gap into out_dir/audio.wav and
    write out_dir/map.json: one {range_idx, cut_start_s, cut_end_s, orig_start_s} per kept part."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(str(audio_wav)) as f:
        sr, ch = f.samplerate, f.channels
        ranges = normalize_ranges(cuts, f.frames / sr)
        chunks, cmap, pos = [], [], 0.0
        for i, (s, e) in enumerate(ranges):
            f.seek(int(round(s * sr)))
            a = f.read(int(round((e - s) * sr)), dtype="float32", always_2d=True)
            dur = len(a) / sr
            cmap.append({"range_idx": i, "cut_start_s": pos, "cut_end_s": pos + dur, "orig_start_s": s})
            chunks.append(a)
            pos += dur
    n = int(round(FADE_S * sr))
    for i in range(len(chunks) - 1):  # both sides of each splice
        _fade(chunks[i], n, out=True)
        _fade(chunks[i + 1], n, out=False)
    data = np.concatenate(chunks)
    sf.write(str(out_dir / "audio.wav"), data if ch > 1 else data[:, 0], sr, subtype="PCM_16")
    (out_dir / "map.json").write_text(json.dumps(cmap), encoding="utf-8")
    return cmap


def _orig_end(m: dict) -> float:
    return m["orig_start_s"] + (m["cut_end_s"] - m["cut_start_s"])


def to_orig(t: float, cmap: list[dict], end: bool = False) -> float:
    """Original-video time of cut time `t`, never inside a deleted range.

    A clip start (default) on a splice, or inside a gap of a legacy map (keep ranges joined with 2 s silence),
    maps to the start of the next kept part; a clip end (`end=True`) maps to the end of the previous one.
    Before the first part: its start; after the last: its end."""
    prev = None
    for m in cmap:
        before = t <= m["cut_start_s"] if (end and prev is not None) else t < m["cut_start_s"]
        if before:
            return _orig_end(prev) if end and prev is not None else m["orig_start_s"]
        if t < m["cut_end_s"] or ((end or m is cmap[-1]) and t <= m["cut_end_s"]):
            return m["orig_start_s"] + (t - m["cut_start_s"])
        prev = m
    return _orig_end(cmap[-1])


def segments(cmap) -> list[tuple[int, float, float]]:
    """(range_idx, cut_start_s, cut_end_s) of each kept part."""
    return [(m["range_idx"], m["cut_start_s"], m["cut_end_s"]) for m in cmap]


def range_spans(cmap) -> list[tuple[int, float, float]]:
    """What pieces and grouping run over: ONE span (range 0) covering the whole cut audio, since the kept
    parts are one continuous recording."""
    return [(0, cmap[0]["cut_start_s"], cmap[-1]["cut_end_s"])]
