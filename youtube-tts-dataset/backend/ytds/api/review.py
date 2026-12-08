"""Review queue, clip edits and clip audio."""
from __future__ import annotations

import os
import threading
from typing import Literal

import soundfile as sf
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..runner import video_dir, vocals_path
from .jobs import dataset_or_404

router = APIRouter(prefix="/api/datasets")

QUEUE_STATUSES = ["flagged", "needs_review", "pending_llm"]
REVIEWED_STATUSES = ["approved", "rejected"]
Reason = Literal["cer", "translated", "pending_llm", "auto", "disagree", "review"]
_slice_lock = threading.Lock()  # a browser fires parallel Range requests for the same clip


class ClipPatch(BaseModel):
    text_final: str | None = None
    status: Literal["approved", "rejected"] | None = None
    text_pick: Literal["a", "b"] | None = None  # swap to this model's text (text_final follows unless given)
    start_s: float | None = None  # trim: new bounds inside the clip's original span
    end_s: float | None = None
    reset: bool | None = None  # undo the trim: original span and text back


MIN_KEEP_S = 1.0
_EPS = 1e-6
_EDGE_TOL_S = 1e-3  # the card rounds handle times to 1 ms: a handle at the edge may land just outside


def original_span(clip: dict) -> tuple[float, float]:
    """The clip's span before any trim in review."""
    if clip.get("cut_from_start_s") is not None:
        return clip["cut_from_start_s"], clip["cut_from_end_s"]
    return clip["start_s"], clip["end_s"]


def _trim_fields(clip: dict, fields: dict) -> dict:
    """Validate a reset or new bounds; return the clip columns to write."""
    if fields.pop("reset", None):
        if fields:
            raise HTTPException(422, "reset cannot be combined with other changes")
        if clip.get("cut_from_start_s") is None:
            raise HTTPException(422, "the clip was not trimmed")
        return {"start_s": clip["cut_from_start_s"], "end_s": clip["cut_from_end_s"],
                "text_final": clip["cut_from_text"], "cut_from_start_s": None, "cut_from_end_s": None,
                "cut_from_text": None}
    if "start_s" not in fields and "end_s" not in fields:
        return {}
    lo, hi = original_span(clip)
    start = fields.get("start_s", clip["start_s"])
    end = fields.get("end_s", clip["end_s"])
    if not (lo - _EDGE_TOL_S <= start < end <= hi + _EDGE_TOL_S):
        raise HTTPException(422, "the cut must stay inside the clip")
    start, end = max(start, lo), min(end, hi)
    if end - start < MIN_KEEP_S - _EPS:
        raise HTTPException(422, "a clip must keep at least 1 s")
    out = {"start_s": start, "end_s": end}
    if clip.get("cut_from_start_s") is None:
        out.update(cut_from_start_s=clip["start_s"], cut_from_end_s=clip["end_s"],
                   cut_from_text=clip["text_final"])
    return out


def review_reason(clip: dict) -> Reason:
    """Why a clip is (or was) in review: LLM down, translated text, flagged by the A/B check (only datasets
    transcribed before model B was removed have a CER), or accepted automatically.

    New-pipeline clips (text_pick set) are never auto-accepted: "disagree" when the models disagree, otherwise
    "review". The legacy reasons below apply only to clips without a pick."""
    if clip.get("flag") == "disagree":
        return "disagree"
    if clip.get("text_pick") is not None:
        return "review"
    if clip["status"] == "pending_llm":
        return "pending_llm"
    if clip["text_source"] == "translated":
        return "translated"
    if clip.get("cer") is not None:
        return "cer"
    return "auto"


def _clip_or_404(request: Request, dataset_id: str, clip_id: str) -> dict:
    dataset_or_404(request, dataset_id)
    clip = request.app.state.store.get_clip(dataset_id, clip_id)
    if clip is None:
        raise HTTPException(404, "clip not found")
    return clip


@router.get("/{dataset_id}/review")
def review_queue(dataset_id: str, request: Request, reason: Reason | None = None, video: str | None = None,
                 status: Literal["flagged", "needs_review", "pending_llm", "approved", "rejected", "auto"] | None = None,
                 ) -> dict:
    store = request.app.state.store
    dataset_or_404(request, dataset_id)
    clips = store.clips(dataset_id, video_id=video, statuses=[status] if status else QUEUE_STATUSES)
    out = [{**c, "reason": review_reason(c)} for c in clips]
    if reason:
        out = [c for c in out if c["reason"] == reason]
    return {
        "clips": out,
        "remaining": len(store.clips(dataset_id, statuses=QUEUE_STATUSES)),
        "reviewed": len(store.clips(dataset_id, statuses=REVIEWED_STATUSES)),
    }


@router.patch("/{dataset_id}/clips/{clip_id}")
def patch_clip(dataset_id: str, clip_id: str, body: ClipPatch, request: Request) -> dict:
    clip = _clip_or_404(request, dataset_id, clip_id)
    fields = body.model_dump(exclude_none=True)
    if fields.get("reset") and len(fields) > 1:
        raise HTTPException(422, "reset cannot be combined with other changes")
    trim = _trim_fields(clip, {k: fields.pop(k) for k in ("reset", "start_s", "end_s") if k in fields})
    if "text_pick" in fields and "text_final" not in fields:
        fields["text_final"] = clip[f"text_{fields['text_pick']}"] or ""
    text = fields.get("text_final", clip["text_final"]) or ""
    if fields.get("status") == "approved" and not text.strip():
        raise HTTPException(422, "cannot approve a clip with empty text")
    request.app.state.store.update_clip(dataset_id, clip_id, **trim, **fields)
    clip = request.app.state.store.get_clip(dataset_id, clip_id)
    return {**clip, "reason": review_reason(clip)}


def _write_slice(vocals, out, start_s: float, end_s: float) -> None:
    with _slice_lock:
        info = sf.info(vocals)
        sr = info.samplerate
        start, stop = int(round(start_s * sr)), min(info.frames, int(round(end_s * sr)))
        tag = out.with_name(out.name + ".span")  # the span a cached slice was cut from: a trim can move it
        want = f"{start} {stop}"
        if out.is_file() and sf.info(out).frames == stop - start and (
                not tag.is_file() or tag.read_text(encoding="utf-8") == want):
            return  # cached slice still matches the clip span (no tag: cut before trimming existed)
        y, _ = sf.read(vocals, start=start, stop=stop, dtype="float32")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.wav")
        sf.write(tmp, y, sr, subtype="PCM_16")
        os.replace(tmp, out)
        tag.write_text(want, encoding="utf-8")


@router.get("/{dataset_id}/clips/{clip_id}/words")
def clip_words(dataset_id: str, clip_id: str, request: Request) -> dict:
    """Scribe word times inside the clip's original span, for snapping a trim to a word."""
    clip = _clip_or_404(request, dataset_id, clip_id)
    lo, hi = original_span(clip)
    words = [w for p in request.app.state.store.pieces(dataset_id, clip["video_id"]) for w in (p.get("words") or [])
             if lo - _EPS <= w["start"] and w["end"] <= hi + _EPS]
    return {"words": sorted(words, key=lambda w: w["start"])}


@router.get("/{dataset_id}/clips/{clip_id}/audio")
def clip_audio(dataset_id: str, clip_id: str, request: Request, span: Literal["orig"] | None = None,
               take: int | None = None) -> FileResponse:
    """The clip's audio. A generated clip plays its chosen take (with the trim), or `?take=N`: that take whole
    (the trim belongs to the chosen take only)."""
    clip = _clip_or_404(request, dataset_id, clip_id)
    data_dir = request.app.state.settings.data_dir
    store = request.app.state.store
    stem = clip_id
    if clip.get("text_src"):  # generated: the chosen take's prepared wav takes the place of the vocals stem
        chosen = store.chosen_take(dataset_id, clip_id)
        t = chosen
        if take is not None:
            t = next((x for x in store.takes(dataset_id, clip_id) if x["take"] == take), None)
        if t is None or not t["wav_file"]:
            raise HTTPException(404, "take not prepared yet")
        wav = video_dir(data_dir, dataset_id, clip["video_id"]) / t["wav_file"]
        if not wav.is_file():
            raise HTTPException(404, "take not prepared yet")
        if chosen is None or t["take"] != chosen["take"]:
            return FileResponse(wav, media_type="audio/wav")  # another take: whole, untrimmed
        vocals = wav
        stem = f"{clip_id}.t{t['take']}"  # a cached slice must not outlive a change of take
    else:
        vocals = vocals_path(data_dir, dataset_id, clip["video_id"])
        if not vocals.is_file():
            raise HTTPException(404, "vocals stem not available yet")
    start, end = original_span(clip) if span == "orig" else (clip["start_s"], clip["end_s"])
    name = f"{stem}.orig.wav" if span == "orig" else f"{stem}.wav"
    out = video_dir(data_dir, dataset_id, clip["video_id"]) / "clips" / name
    _write_slice(vocals, out, start, end)
    return FileResponse(out, media_type="audio/wav")
