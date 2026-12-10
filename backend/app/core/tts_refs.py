"""Per-speaker reference-clip choice shared by the TTS converters (f5, cosyvoice, chatterbox). Pure Python."""
from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

DEFAULT_SPEAKER = "default"

# A zero-shot TTS reference should be one finished sentence or a few, 6 to 12 s long, ending in a pause
# (model-specification/TTS/indicf5-specs.md T7). F5's preprocess_ref_audio_text cuts longer clips to 12 s but keeps
# the whole transcript, and that mismatch garbles every generation (an 18 s median clip did that to r-8561459d).
REF_MIN_S = 6.0
REF_MAX_S = 12.0
REF_TARGET_S = 9.0
REF_END_PAUSE_S = 0.3
# F5 paces its output by the reference's text bytes per second, so a slowly spoken reference makes every reply slow
# (the length-only rule once gave Farhan a reference at 0.63x his median pace). Prefer clips spoken at the speaker's
# median pace up to REF_PACE_MAX x the median; the hand-picked LinaLively clip sat at 1.12x.
REF_PACE_MAX = 1.25
_SENTENCE_END = ("।", "?", "!", ".")
# refs/<speaker>.pace.json next to refs/<speaker>.wav: the speaker's real pace, so an F5 client can set its speed to
# make any reference speak at that pace (F5 output pace = reference bytes/s x speed, measured within 3 % on
# training-20, 2026-12-10).
PACE_SUFFIX = ".pace.json"


def _text(r: dict) -> str:
    return str(r.get("tts_text") or r.get("text") or "").strip().rstrip("\"'”’»)").strip()


def _dur(r: dict) -> float:
    return float(r.get("duration_s") or 0)


def _by_length(r: dict) -> tuple[float, str]:
    return abs(_dur(r) - REF_TARGET_S), str(r.get("sample_id", ""))


def _pace(r: dict) -> float | None:
    """UTF-8 bytes of the transcript per second of audio (the measure F5 paces by); None without both."""
    d, t = _dur(r), _text(r)
    return len(t.encode("utf-8")) / d if d > 0 and t else None


def _median(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def _pick(spk: str, rows: list[dict], tail_s: Callable[[dict], float] | None) -> dict:
    median = _median([p for r in rows if (p := _pace(r)) is not None])

    def key(r: dict) -> tuple[bool, float, str]:
        p = _pace(r)
        normal = median is not None and p is not None and median <= p <= REF_PACE_MAX * median
        return (not normal, *_by_length(r))

    cands = sorted((r for r in rows if REF_MIN_S <= _dur(r) <= REF_MAX_S and _text(r).endswith(_SENTENCE_END)),
                   key=key)
    if not cands:
        best = min(rows, key=lambda r: (_dur(r) > REF_MAX_S, *_by_length(r)))  # F5 cuts anything longer
        print(f"warning: speaker {spk}: no {REF_MIN_S:g}-{REF_MAX_S:g} s clip ending a sentence; reference is "
              f"{best.get('sample_id')} ({_dur(best):.1f} s). Pick a better one by hand.", file=sys.stderr)
        return best
    if tail_s is None:
        return cands[0]
    for r in cands:
        if tail_s(r) >= REF_END_PAUSE_S:
            return r
    print(f"warning: speaker {spk}: no candidate reference ends in {REF_END_PAUSE_S:g} s of silence; using "
          f"{cands[0].get('sample_id')} ({_dur(cands[0]):.1f} s)", file=sys.stderr)
    return cands[0]


def pick_reference(rows: Iterable[dict], tail_s: Callable[[dict], float] | None = None) -> dict[str, dict]:
    """One reference row per speaker (rows without a speaker belong to "default").

    Candidates are rows of REF_MIN_S..REF_MAX_S (`duration_s`) whose text (`tts_text`, else `text`) ends a sentence:
    first those spoken at the speaker's normal pace (UTF-8 text bytes per second between the median of all the
    speaker's rows and REF_PACE_MAX times it), then the rest; each group by distance from REF_TARGET_S, then sample_id. With `tail_s` (row -> trailing silence in seconds, only
    called on candidates, in order, until one passes) the first candidate ending in REF_END_PAUSE_S of silence wins.
    Fallbacks, each with a warning on stderr: no candidate passes `tail_s` -> the first candidate; no candidate at
    all -> the row closest to REF_TARGET_S among those of at most REF_MAX_S, else the shortest.
    """
    by_speaker: dict[str, list[dict]] = {}
    for r in rows:
        by_speaker.setdefault(str(r.get("speaker") or DEFAULT_SPEAKER), []).append(r)
    return {spk: _pick(spk, rs, tail_s) for spk, rs in by_speaker.items()}


def speaker_pace(rows: Iterable[dict], voiced_s: Callable[[dict], float]) -> dict[str, dict]:
    """Each speaker's real pace: the median over their rows of transcript UTF-8 bytes per voiced second (`voiced_s`:
    row -> seconds without leading/trailing silence). Rows under 1 s voiced or without text are left out.
    {speaker: {"bytes_per_s": median, "clips": n}}; a speaker with no usable row is missing."""
    rates: dict[str, list[float]] = {}
    for r in rows:
        t = _text(r)
        if not t:
            continue
        v = voiced_s(r)
        if v >= 1.0:
            rates.setdefault(str(r.get("speaker") or DEFAULT_SPEAKER), []).append(len(t.encode("utf-8")) / v)
    return {spk: {"bytes_per_s": round(_median(xs), 2), "clips": len(xs)} for spk, xs in rates.items() if xs}


def pace_path(ref_wav: Path | str) -> Path:
    p = Path(ref_wav)
    return p.with_name(p.stem + PACE_SUFFIX)


def write_pace(ref_wav: Path | str, speaker: str, pace: dict) -> None:
    pace_path(ref_wav).write_text(json.dumps({"speaker": speaker, **pace}, ensure_ascii=False), encoding="utf-8")


def read_pace(ref_wav: Path | str) -> float | None:
    """The real pace (bytes/s) stored for a reference clip, or None when there is no readable, positive value."""
    try:
        v = json.loads(pace_path(ref_wav).read_text(encoding="utf-8")).get("bytes_per_s")
    except (OSError, ValueError, AttributeError):
        return None
    return float(v) if isinstance(v, (int, float)) and v > 0 else None
