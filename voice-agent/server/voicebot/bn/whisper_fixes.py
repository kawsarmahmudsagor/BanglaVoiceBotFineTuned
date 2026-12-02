"""Bangla-safe Whisper decoding for the RealtimeSTT recorder (fixes P1-P6; ported from stt-playground/whisper_chunking.py).

faster-whisper's batched pipeline merges VAD speech into 30 s windows and caps output at 224 tokens, which cut
Bangla sentences short. Always on, no switch:

P1  WhisperModel.max_length = 880 (token cap 440 instead of 224).
P2  Windows of at most WINDOW_S, built from VAD regions and split at pauses.
P3  Unbroken speech longer than a window is split at its quietest 20 ms frame; the next window starts OVERLAP_S earlier.
P4  join_overlap removes the words both windows decoded.
P5  A window that hit the token cap or produced fewer than MIN_TOK_PER_S tokens/s is decoded again as RETRY_WINDOW_S
    sub-windows; kept only if it yields more tokens without a repetition loop (compression ratio <= 2.4).
P6  Every decode appends one JSON line to WINDOWS_LOG. RealtimeSTT decodes in a spawned child process, so the
    parent reads the log back with read_windows_since().

install() must run at import time of voicebot.stt so the spawned child process applies it too.
"""
from __future__ import annotations

import dataclasses
import difflib
import json
import re
import time
from pathlib import Path

import numpy as np

SR = 16000
MAX_LENGTH = 880
WINDOW_S = 10.0
RETRY_WINDOW_S = 5.0
OVERLAP_S = 1.0
MIN_TOK_PER_S = 12.0
# A pause this long always ends a window. Measured between VAD regions, which are padded by 400 ms each side, so 0.2 s
# here is a ~1 s pause in the audio.
GAP_SPLIT_S = 0.2
MIN_RETRY_AUDIO_S = 2.5  # shorter windows can legitimately hold one or two words
MAX_COMPRESSION = 2.4  # faster-whisper's own repetition threshold
WINDOWS_LOG = Path(__file__).resolve().parents[3] / "logs" / "stt_windows.jsonl"


def recorder_kwargs(entry) -> dict:
    """Extra AudioToTextRecorder kwargs for the Bangla final transcriber (entry may be None for the v1 path)."""
    return {"language": getattr(entry, "language", None) or "bn", "ensure_sentence_ends_with_period": False,
            "beam_size": 5, "batch_size": 16}


def read_windows_since(ts: float) -> list[dict]:
    """Window-log records written at or after wall-clock time `ts` (the decode ran in another process)."""
    try:
        lines = WINDOWS_LOG.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("ts", 0) >= ts:
            out.append(rec)
    return out


@dataclasses.dataclass
class Window:
    start: int  # samples
    end: int
    overlap_prev: bool = False  # starts OVERLAP_S before the previous window's end (forced split)


def _speech_regions(audio: np.ndarray) -> list[tuple[int, int]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    opts = VadOptions(min_silence_duration_ms=160, speech_pad_ms=400)
    return [(t["start"], t["end"]) for t in get_speech_timestamps(audio, opts)]


def _quietest_split(audio: np.ndarray, lo: int, hi: int) -> int:
    """Sample index of the lowest-energy 20 ms frame in [lo, hi): most likely a gap between words."""
    frame = SR // 50
    seg = audio[lo:hi]
    n = len(seg) // frame
    if n < 2:
        return hi
    energy = (seg[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
    return lo + int(np.argmin(energy)) * frame + frame // 2


def plan_windows(audio: np.ndarray, regions: list[tuple[int, int]], window_s: float) -> tuple[list[Window], int]:
    """(windows, forced splits). Regions are merged greedily up to window_s; longer regions are force-split."""
    win, ovl, search = int(window_s * SR), int(OVERLAP_S * SR), int(2.0 * SR)
    out: list[Window] = []
    forced = 0
    cur: Window | None = None
    for start, end in regions:
        if end - start > win:  # unbroken speech longer than a window
            if cur:
                out.append(cur)
                cur = None
            s, first = start, True
            while end - s > win:
                cut = _quietest_split(audio, s + win - search, s + win)
                out.append(Window(s, cut, overlap_prev=not first))
                s, first = max(cut - ovl, s + 1), False
                forced += 1
            out.append(Window(s, end, overlap_prev=True))
            continue
        if cur and end - cur.start <= win and start - cur.end <= GAP_SPLIT_S * SR:
            cur.end = end
        else:
            if cur:
                out.append(cur)
            cur = Window(start, end)
    if cur:
        out.append(cur)
    return out, forced


_PUNCT = re.compile(r"[\s\.,!?;:।'\"“”‘’\-–—()]+")


def _norm(word: str) -> str:
    return _PUNCT.sub("", word)


def join_overlap(prev: str, nxt: str, max_words: int = 8) -> str:
    """Drop the start of `nxt` that repeats the end of `prev` (both windows decoded the overlap). Fuzzy, because the
    word cut by the split decodes slightly differently in each window."""
    a, b = prev.split(), nxt.split()
    top = min(max_words, len(a), len(b))
    for k in range(top, 0, -1):  # exact repeat first, so a fuzzy match never eats a new word
        x = "".join(_norm(w) for w in a[-k:])
        if x and x == "".join(_norm(w) for w in b[:k]):
            return " ".join(b[k:])
    for k in range(top, 0, -1):
        x = "".join(_norm(w) for w in a[-k:])
        y = "".join(_norm(w) for w in b[:k])
        if x and y and difflib.SequenceMatcher(None, x, y).ratio() >= 0.75:
            return " ".join(b[k:])
        # The overlap can start mid-word: `nxt` then begins with the tail of a word (করতেছিলাম -> আছিলাম), so
        # compare with the same-length end of `prev` instead.
        if len(y) >= 4 and len(x) > len(y) and difflib.SequenceMatcher(None, x[-len(y):], y).ratio() >= 0.75:
            return " ".join(b[k:])
    return nxt


def _suspicious(seg, dur_s: float, token_cap: int) -> str | None:
    n = len(seg.tokens) if seg else 0
    if seg and n >= token_cap - 2:
        return "token_cap"
    if dur_s >= MIN_RETRY_AUDIO_S and n / dur_s < MIN_TOK_PER_S:
        return "low_rate"
    return None


def _decode(orig, pipeline, audio, windows: list[Window], kw: dict) -> tuple[list, object]:
    """One batched decode of `windows`; returns one merged Segment (or None) per window, in order."""
    clips = [{"start": w.start / SR, "end": w.end / SR} for w in windows]
    kw = {k: v for k, v in kw.items() if k not in ("vad_filter", "vad_parameters", "chunk_length", "clip_timestamps")}
    # Overlapping clips can sum to more than the audio, which trips faster-whisper's "VAD removed" bookkeeping
    # (format_timestamp asserts >= 0): pad with silence past the end; no clip reaches into the padding.
    excess = sum(w.end - w.start for w in windows) - len(audio)
    if excess > 0:
        audio = np.concatenate([audio, np.zeros(excess + 1, dtype=np.float32)])
    segs, info = orig(pipeline, audio, clip_timestamps=clips, vad_filter=False, **kw)
    per: list[list] = [[] for _ in windows]
    starts = [c["start"] for c in clips]
    for s in segs:
        i = max((j for j, st in enumerate(starts) if st <= s.start + 0.01), default=0)
        per[i].append(s)
    merged = []
    for group in per:
        if not group:
            merged.append(None)
            continue
        merged.append(dataclasses.replace(
            group[0], end=group[-1].end, text=" ".join(g.text.strip() for g in group).strip(),
            tokens=[t for g in group for t in g.tokens],
            compression_ratio=max(g.compression_ratio for g in group)))
    return merged, info


def transcribe(orig, pipeline, audio, kw: dict):
    """Drop-in for BatchedInferencePipeline.transcribe(audio, vad_filter=True, ...)."""
    from faster_whisper.audio import decode_audio

    if not isinstance(audio, np.ndarray):
        audio = decode_audio(audio, sampling_rate=SR)
    audio = np.asarray(audio, dtype=np.float32)
    token_cap = min(pipeline.model.max_length // 2, pipeline.model.max_length - 3)  # CTranslate2's rule
    regions = _speech_regions(audio)
    windows, forced = plan_windows(audio, regions, WINDOW_S)
    if not windows:
        return orig(pipeline, audio, vad_filter=True, **{k: v for k, v in kw.items() if k != "vad_filter"})
    segs, info = _decode(orig, pipeline, audio, windows, kw)

    retries = []
    for i, (w, seg) in enumerate(zip(windows, segs)):
        why = _suspicious(seg, (w.end - w.start) / SR, token_cap)
        if not why:
            continue
        sub_regions = [(max(s, w.start), min(e, w.end)) for s, e in regions if e > w.start and s < w.end]
        sub, _ = plan_windows(audio, sub_regions or [(w.start, w.end)], RETRY_WINDOW_S)
        sub_segs, _ = _decode(orig, pipeline, audio, sub, kw)
        text = ""
        for sw, ss in zip(sub, sub_segs):
            t = ss.text.strip() if ss else ""
            if text and sw.overlap_prev:
                t = join_overlap(text, t)
            text = f"{text} {t}".strip()
        tokens = [t for ss in sub_segs if ss for t in ss.tokens]
        compression = max((ss.compression_ratio for ss in sub_segs if ss), default=0.0)
        old_n = len(seg.tokens) if seg else 0
        kept = len(tokens) > old_n and compression <= MAX_COMPRESSION
        retries.append({"window": i, "reason": why, "old_tokens": old_n, "new_tokens": len(tokens),
                        "sub_windows": len(sub), "kept": kept})
        if kept:
            base = seg or (next(s for s in sub_segs if s))
            segs[i] = dataclasses.replace(base, start=w.start / SR, end=w.end / SR, text=text, tokens=tokens,
                                          compression_ratio=compression)

    out, text = [], ""
    for w, seg in zip(windows, segs):
        if seg is None or not seg.text.strip():
            continue
        t = join_overlap(text, seg.text.strip()) if w.overlap_prev and text else seg.text.strip()
        text = f"{text} {t}".strip()
        out.append(dataclasses.replace(seg, id=len(out) + 1, text=" " + t))
    _log(audio, windows, forced, segs, retries, token_cap)
    return iter(out), info


def transcribe(orig, pipeline, audio, kw: dict):
    """Drop-in for BatchedInferencePipeline.transcribe(audio, vad_filter=True, ...)."""
    from faster_whisper.audio import decode_audio

    if not isinstance(audio, np.ndarray):
        audio = decode_audio(audio, sampling_rate=SR)
    audio = np.asarray(audio, dtype=np.float32)
    token_cap = min(pipeline.model.max_length // 2, pipeline.model.max_length - 3)  # CTranslate2's rule
    regions = _speech_regions(audio)
    windows, forced = plan_windows(audio, regions, WINDOW_S)
    if not windows:
        return orig(pipeline, audio, vad_filter=True, **{k: v for k, v in kw.items() if k != "vad_filter"})
    segs, info = _decode(orig, pipeline, audio, windows, kw)

    retries = []
    for i, (w, seg) in enumerate(zip(windows, segs)):
        why = _suspicious(seg, (w.end - w.start) / SR, token_cap)
        if not why:
            continue
        sub_regions = [(max(s, w.start), min(e, w.end)) for s, e in regions if e > w.start and s < w.end]
        sub, _ = plan_windows(audio, sub_regions or [(w.start, w.end)], RETRY_WINDOW_S)
        sub_segs, _ = _decode(orig, pipeline, audio, sub, kw)
        text = ""
        for sw, ss in zip(sub, sub_segs):
            t = ss.text.strip() if ss else ""
            if text and sw.overlap_prev:
                t = join_overlap(text, t)
            text = f"{text} {t}".strip()
        tokens = [t for ss in sub_segs if ss for t in ss.tokens]
        compression = max((ss.compression_ratio for ss in sub_segs if ss), default=0.0)
        old_n = len(seg.tokens) if seg else 0
        kept = len(tokens) > old_n and compression <= MAX_COMPRESSION
        retries.append({"window": i, "reason": why, "old_tokens": old_n, "new_tokens": len(tokens),
                        "sub_windows": len(sub), "kept": kept})
        if kept:
            base = seg or (next(s for s in sub_segs if s))
            segs[i] = dataclasses.replace(base, start=w.start / SR, end=w.end / SR, text=text, tokens=tokens,
                                          compression_ratio=compression)

    out, text = [], ""
    for w, seg in zip(windows, segs):
        if seg is None or not seg.text.strip():
            continue
        t = join_overlap(text, seg.text.strip()) if w.overlap_prev and text else seg.text.strip()
        text = f"{text} {t}".strip()
        out.append(dataclasses.replace(seg, id=len(out) + 1, text=" " + t))
    _log(audio, windows, forced, segs, retries, token_cap)
    return iter(out), info


def _log(audio, windows, forced, segs, retries, token_cap):
    rec = {"ts": time.time(), "audio_s": round(len(audio) / SR, 3), "window_s": WINDOW_S, "token_cap": token_cap,
           "windows": [{"start_s": round(w.start / SR, 2), "end_s": round(w.end / SR, 2),
                        "overlap_prev": w.overlap_prev, "tokens": len(s.tokens) if s else 0}
                       for w, s in zip(windows, segs)],
           "forced_splits": forced, "retries": retries}
    try:
        WINDOWS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with WINDOWS_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass  # logging must never break a decode


def install() -> None:
    """P1 + P2-P5: raise WhisperModel.max_length and route BatchedInferencePipeline.transcribe(vad_filter=True)
    through transcribe(). Idempotent."""
    import faster_whisper

    model_cls, pipe_cls = faster_whisper.WhisperModel, faster_whisper.BatchedInferencePipeline
    if not getattr(model_cls, "_bn_max_length", False):
        init = model_cls.__init__

        def __init__(self, *a, **kw):
            init(self, *a, **kw)
            self.max_length = MAX_LENGTH

        model_cls.__init__, model_cls._bn_max_length = __init__, True
    if getattr(pipe_cls, "_bn_windows", False):
        return
    orig = pipe_cls.transcribe

    def patched(self, audio, *a, **kw):
        if a or not kw.get("vad_filter", True) or kw.get("clip_timestamps"):
            return orig(self, audio, *a, **kw)
        return transcribe(orig, self, audio, kw)

    pipe_cls.transcribe, pipe_cls._bn_windows = patched, True
