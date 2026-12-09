"""ElevenLabs TTS routes (spec 2026-12-08): voices and credits, sheet upload, plan, start (with pilot), resume.

The key comes from Settings.elevenlabs_tts_key and never appears in a response: a client is made per request
(app.state.tts_factory when set, as tests do) and closed after it. Errors carry `detail: {error, ...}`.
"""
from __future__ import annotations

import shutil
import uuid

import soundfile as sf
from collections import Counter
from pathlib import Path, PureWindowsPath
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ValidationError, field_validator
from starlette.requests import ClientDisconnect

from ..pipeline.eltts import TtsClient, TtsFailed, TtsKeyRejected, TtsOutOfCredits
from ..pipeline.ttscheck import MISMATCH_CER, best_cer
from ..pipeline.ttsprep import MIN_CLIP_S
from ..runner import video_dir
from .jobs import _video_or_404, dataset_or_404
from .review import _clip_or_404, review_reason
from .settings import TTS_MODELS
from .studio import _err, _exists, _receive

router = APIRouter(prefix="/api")

STABILITIES = (0.0, 0.5, 1.0)  # Creative, Natural, Robust
SIDES = ("seller", "customer")
TRANSCRIPT_PILOT_LINES = 10  # a .txt has no worksheets: its pilot is its first lines still to generate
BAD_SUFFIX = "the file must be an .xlsx sheet or a .txt transcript"
KEY_MISSING = "ELEVENLABS_TTS_KEY is not set: add it to .env and restart the backend"
KEY_REJECTED = "ElevenLabs rejected ELEVENLABS_TTS_KEY: fix the key in .env and restart the backend"


class StartBatch(BaseModel):
    credit_cap: int
    stability: float
    pilot: bool = False

    @field_validator("credit_cap")
    @classmethod
    def _cap(cls, v: int) -> int:
        if v < 1:
            raise ValueError("credit_cap must be at least 1")
        return v

    @field_validator("stability")
    @classmethod
    def _stability(cls, v: float) -> float:
        if v not in STABILITIES:
            raise ValueError("stability must be 0.0, 0.5 or 1.0")
        return v


class RegenerateBody(BaseModel):
    reset_text: bool = False


class TakeBody(BaseModel):
    take: int


class ResumeBatch(BaseModel):
    credit_cap: int | None = None


def tts_key_set(request: Request) -> bool:
    return bool(getattr(request.app.state, "tts_factory", None) or request.app.state.settings.elevenlabs_tts_key)


def require_tts_key(request: Request) -> None:
    if not tts_key_set(request):
        raise _err(400, "tts_key_missing", message=KEY_MISSING)


def _client(request: Request):
    require_tts_key(request)
    factory = getattr(request.app.state, "tts_factory", None)
    if factory is not None:
        return factory()
    s = request.app.state.settings
    return TtsClient(s.elevenlabs_tts_key, s.elevenlabs_base_url)


def _ask(request: Request, call: str) -> Any:
    """Run one TtsClient call (`voices` or `subscription`) with a client that is closed afterwards."""
    tts = _client(request)
    try:
        return getattr(tts, call)()
    except TtsKeyRejected as e:
        raise _err(400, "tts_key_rejected", message=KEY_REJECTED) from e
    except TtsOutOfCredits as e:
        raise _err(400, "tts_out_of_credits", message="the ElevenLabs key has no characters left") from e
    except TtsFailed as e:
        raise _err(502, "tts_failed", message=str(e)) from e
    finally:
        close = getattr(tts, "close", None)
        if close is not None:
            close()


def check_kind(request: Request, dataset_id: str, kind: str) -> dict:
    """The dataset, or 400 wrong_dataset_kind when it is not of `kind`."""
    ds = dataset_or_404(request, dataset_id)
    if (ds.get("kind") or "youtube") != kind:
        raise _err(400, "wrong_dataset_kind", kind=ds.get("kind") or "youtube",
                   message=f"this is a {ds.get('kind') or 'youtube'} dataset; the action needs a {kind} one")
    return ds


def _batch_or_400(request: Request, dataset_id: str, video_id: str) -> dict:
    v = _video_or_404(request, dataset_id, video_id)
    if v.get("origin") != "elevenlabs":
        raise _err(400, "wrong_dataset_kind", message="this video is not an ElevenLabs batch")
    return v


@router.get("/elevenlabs/voices")
def voices(request: Request) -> list[dict]:
    return _ask(request, "voices")


@router.get("/elevenlabs/subscription")
def subscription(request: Request) -> dict:
    return _ask(request, "subscription")


# --- sheet upload
@router.post("/datasets/{dataset_id}/studio/sheets")
async def upload_sheet(dataset_id: str, request: Request, filename: str | None = None, side: str = "seller") -> dict:
    """Body = the .xlsx sheet or .txt transcript bytes; `?filename=` its name (title, and its suffix picks the
    kind); `?side=` the sheet speaker to generate (ignored for a transcript: every line is spoken)."""
    check_kind(request, dataset_id, "elevenlabs")
    name = PureWindowsPath((filename or "").strip()).name.strip()
    if not name:
        raise _err(400, "filename query parameter is required")
    suffix = Path(name).suffix.lower()
    if suffix not in (".xlsx", ".txt"):
        raise _err(400, BAD_SUFFIX)
    text = suffix == ".txt"
    if not text and side not in SIDES:
        raise _err(422, "side must be seller or customer")
    fname, prefix, source = ("transcript.txt", "text_", "transcript") if text else ("sheet.xlsx", "sheet_", "sheet")
    store, data_dir = request.app.state.store, request.app.state.settings.data_dir
    tmp = Path(data_dir) / "videos" / dataset_id / f".upload-{uuid.uuid4().hex}"
    done = False
    try:
        try:
            sha1, size = await _receive(request, tmp / fname)
        except ClientDisconnect as e:
            raise _err(400, "upload interrupted") from e
        except Exception as e:
            raise _err(500, f"upload failed: {e}") from e
        if size == 0:
            raise _err(400, "the uploaded file is empty")
        vid = prefix + sha1[:11]
        # no await from here to add_video: concurrent uploads of the same bytes cannot both pass the check
        if _exists(store, dataset_id, vid):
            raise _err(409, f"this {'transcript' if text else 'sheet'} is already in the dataset", video_id=vid)
        dest = video_dir(data_dir, dataset_id, vid)
        if dest.exists():  # leftovers of a deleted batch whose folder could not be removed
            shutil.rmtree(dest)
        tmp.rename(dest)
        store.add_video(dataset_id, vid, f"{source}:{name}", origin="elevenlabs", source=source, status="queued")
        store.update_video(dataset_id, vid, title=name, side=None if text else side)
        done = True
    finally:
        if not done:
            shutil.rmtree(tmp, ignore_errors=True)
    request.app.state.runner.enqueue(dataset_id)
    return {"video_id": vid}


# --- plan
def _pending(clips: list[dict]) -> list[dict]:
    return [c for c in clips if c.get("gen_state") == "pending"]


def _chars(clips: list[dict]) -> int:
    return sum(len(c["text_src"] or "") for c in clips)


def _conversations(clips: list[dict]) -> list[tuple[str, list[dict]]]:
    """(conv, its clips) in sheet order."""
    out: dict[str, list[dict]] = {}
    for c in clips:
        out.setdefault(c["conv"], []).append(c)
    return list(out.items())


def _pilot_rows(video: dict, clips: list[dict]) -> tuple[str, list[dict]] | None:
    """(conv, rows) a pilot copies: a sheet's first conversation that has a line to generate, or a transcript's
    first TRANSCRIPT_PILOT_LINES lines still to generate."""
    if video.get("source") == "transcript":
        pend = _pending(clips)[:TRANSCRIPT_PILOT_LINES]
        return (pend[0]["conv"], pend) if pend else None
    return next(((conv, rows) for conv, rows in _conversations(clips) if _pending(rows)), None)


@router.get("/datasets/{dataset_id}/videos/{video_id}/plan")
def plan(dataset_id: str, video_id: str, request: Request) -> dict:
    v = _batch_or_400(request, dataset_id, video_id)
    store = request.app.state.store
    if not store.stage_done(dataset_id, video_id, "parse"):
        raise _err(409, "plan_not_ready", message="the file is still being read")
    clips = store.clips(dataset_id, video_id=video_id)
    convs = []
    for conv, rows in _conversations(clips):
        mine = _pending(rows)
        states = Counter(c["gen_state"] for c in rows)
        convs.append({"conv": conv, "lines": len(mine), "chars": _chars(mine),
                      "dup": states["skipped_dup"], "cut": states["skipped_cut"]})
    pend = _pending(clips)
    first = _pilot_rows(v, clips)
    pilot = None
    if first is not None:
        mine = _pending(first[1])
        pilot = {"conv": first[0], "lines": len(mine), "chars": _chars(mine)}
    return {"conversations": convs, "lines": len(pend), "chars": _chars(pend), "pilot": pilot}


# --- start, resume
def _clamp(request: Request, cap: int, used: int) -> int:
    """credit_cap is the batch's total spend: at most what it spent so far plus what the key has left."""
    return min(cap, used + int(_ask(request, "subscription")["remaining"]))


def _running_pilot(store, dataset_id: str, video_id: str) -> dict | None:
    """The batch's pilot while it is queued, running or paused (it may still pay for the first conversation)."""
    return next((p for p in store.list_videos(dataset_id)
                 if p.get("parent") == video_id and p["status"] in ("queued", "running", "paused")), None)


def start_batch(request: Request, dataset_id: str, video_id: str, raw: dict) -> dict:
    """POST .../start for an ElevenLabs batch (called by studio.start_video, which dispatches on origin)."""
    v = _batch_or_400(request, dataset_id, video_id)
    try:
        body = StartBatch.model_validate(raw)
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False, include_context=False, include_input=False)) from e
    if v["status"] != "awaiting_cut":
        raise _err(409, f"batch is {v['status']}, not awaiting_cut")
    store = request.app.state.store
    pilot = _running_pilot(store, dataset_id, video_id)
    if pilot is not None:
        raise _err(409, "pilot_running", video_id=pilot["id"],
                   message="the pilot of this batch is still generating: finish or stop it first")
    clips = store.clips(dataset_id, video_id=video_id)
    pend = _pending(clips)
    if not pend:
        raise _err(409, "no_lines", message="the batch has no line to generate")
    cap = _clamp(request, body.credit_cap, int(v.get("chars_used") or 0))
    if cap < len(pend[0]["text_src"] or ""):
        raise _err(400, "cap_below_first_line", credit_cap=cap,
                   message="the credit cap is smaller than the first line: raise it")
    target = video_id
    if body.pilot:
        target = _make_pilot(store, dataset_id, v, clips, cap, body.stability)
    else:
        store.update_video(dataset_id, video_id, credit_cap=cap, stability=body.stability)
    request.app.state.runner.start_batch(dataset_id, target)
    return {"video_id": target, "credit_cap": cap}


def _make_pilot(store, dataset_id: str, parent: dict, clips: list[dict], cap: int, stability: float) -> str:
    """A batch of the pilot rows (_pilot_rows), parse done, same source as its parent; the parent stays awaiting_cut."""
    pid = f"{parent['id']}-pilot"
    if not store.add_video(dataset_id, pid, parent["url"], origin="elevenlabs", source=parent.get("source") or "sheet",
                           status="awaiting_cut"):
        raise _err(409, "pilot_exists", video_id=pid, message="this batch already has a pilot")
    store.update_video(dataset_id, pid, title=f"{parent.get('title') or parent['id']} (pilot)", side=parent.get("side"),
                       pilot=1, parent=parent["id"], credit_cap=cap, stability=stability)
    rows = _pilot_rows(parent, clips)[1]
    store.replace_clips(dataset_id, pid, [
        {"id": f"{pid}_{i:04d}", "idx": i, "status": None, "start_s": 0.0, "end_s": 0.0,
         "text_src": c["text_src"], "context_prev": c["context_prev"], "conv": c["conv"], "turn": c["turn"],
         "gen_state": c["gen_state"]}
        for i, c in enumerate(rows)])
    store.mark_stage(dataset_id, pid, "parse", True)
    return pid


@router.post("/datasets/{dataset_id}/videos/{video_id}/resume")
def resume(dataset_id: str, video_id: str, body: ResumeBatch, request: Request) -> dict:
    v = _batch_or_400(request, dataset_id, video_id)
    if v["status"] not in ("paused", "failed"):
        raise _err(409, f"batch is {v['status']}, not paused or failed")
    cap = None
    if body.credit_cap is not None:
        if body.credit_cap < 1:
            raise _err(422, "credit_cap must be at least 1")
        cap = _clamp(request, body.credit_cap, int(v.get("chars_used") or 0))
    request.app.state.runner.resume_batch(dataset_id, video_id, cap)
    return {"video_id": video_id, "credit_cap": cap}


@router.post("/datasets/{dataset_id}/videos/{video_id}/finish")
def finish(dataset_id: str, video_id: str, request: Request) -> dict:
    """A paused batch stops generating and goes on to prepare, check and transliterate what it has; the lines
    it did not generate are skipped_cap (a later sheet can still generate them)."""
    v = _batch_or_400(request, dataset_id, video_id)
    if v["status"] != "paused":
        raise _err(409, f"batch is {v['status']}, not paused")
    skipped = request.app.state.runner.finish_batch(dataset_id, video_id)
    return {"video_id": video_id, "skipped": skipped}


# --- one generated clip: takes, regenerate, choose
def with_takes(store, dataset_id: str, clip: dict) -> dict:
    """The clip with its takes (generated clips only): [{take, seed, chosen, cer}]."""
    if not clip.get("text_src"):
        return clip
    takes = [{"take": t["take"], "seed": t["seed"], "chosen": bool(t["chosen"]), "cer": t["cer"]}
             for t in store.takes(dataset_id, clip["id"])]
    return {**clip, "takes": takes}


def _generated_clip(request: Request, dataset_id: str, clip_id: str) -> dict:
    """The generated clip, or 400 when it is a YouTube clip; 409 batch_busy while its batch is queued or running
    (the generate stage owns chars_used and the takes then)."""
    clip = _clip_or_404(request, dataset_id, clip_id)
    if not clip.get("text_src"):
        raise _err(400, "wrong_dataset_kind", message="this clip was not generated by ElevenLabs")
    v = _video_or_404(request, dataset_id, clip["video_id"])
    if v["status"] in ("queued", "running"):
        raise _err(409, "batch_busy", message="the batch is generating: wait for it to stop")
    return clip


def _clip_out(request: Request, dataset_id: str, clip_id: str) -> dict:
    clip = request.app.state.store.get_clip(dataset_id, clip_id)
    return with_takes(request.app.state.store, dataset_id, {**clip, "reason": review_reason(clip)})


@router.post("/datasets/{dataset_id}/clips/{clip_id}/regenerate")
def regenerate(dataset_id: str, clip_id: str, body: RegenerateBody, request: Request) -> dict:
    """A new take of the line (spends credits); the clip follows it. The new take is checked like the others."""
    _generated_clip(request, dataset_id, clip_id)
    try:
        request.app.state.runner.regenerate_clip(dataset_id, clip_id, body.reset_text)
    except TtsOutOfCredits as e:
        raise _err(402, "out_of_credits", message="the ElevenLabs key has no characters left") from e
    except TtsKeyRejected as e:
        raise _err(400, "tts_key_rejected", message=KEY_REJECTED) from e
    except TtsFailed as e:
        raise _err(502, "tts_failed", message=str(e)) from e
    return _clip_out(request, dataset_id, clip_id)


@router.post("/datasets/{dataset_id}/clips/{clip_id}/take")
def choose_take(dataset_id: str, clip_id: str, body: TakeBody, request: Request) -> dict:
    """Make another take the clip's audio: length, heard text, CER and flag follow it, the trim is cleared, and
    the clip goes back to review (approval was for the other audio)."""
    clip = _generated_clip(request, dataset_id, clip_id)
    store, data_dir = request.app.state.store, request.app.state.settings.data_dir
    take = next((t for t in store.takes(dataset_id, clip_id) if t["take"] == body.take), None)
    if take is None:
        raise HTTPException(404, "take not found")
    if not take["wav_file"]:
        raise _err(409, "take_not_prepared", message="the take has no prepared audio yet")
    wav = video_dir(data_dir, dataset_id, clip["video_id"]) / take["wav_file"]
    secs = sf.info(wav).duration
    fields: dict[str, Any] = {"start_s": 0.0, "end_s": secs, "cut_from_start_s": None, "cut_from_end_s": None,
                              "cut_from_text": None, "text_a": take["scribe_text"], "cer": take["cer"]}
    if take["cer"] is not None and take["scribe_text"] is not None and clip.get("text_auto"):
        fields["cer"] = best_cer(take["scribe_text"], clip["text_src"], clip["text_auto"])
        store.update_take(dataset_id, clip_id, body.take, cer=fields["cer"])
    cer = fields["cer"]
    if clip.get("cut_from_text") is not None:
        fields["text_final"] = clip["cut_from_text"]  # the trim's text edit goes with the trim
    if secs < MIN_CLIP_S:
        fields.update(status="dropped", drop_reason="length", flag=None, checked=0)
    else:
        if cer is None:
            flag = "not_checked"
        elif cer > MISMATCH_CER:
            flag = "mismatch"
        else:
            flag = "script_guard" if clip.get("flag") == "script_guard" else None  # the text's guard stays
        fields.update(status="flagged" if flag == "mismatch" else "needs_review", drop_reason=None, flag=flag,
                      checked=int(cer is not None))
    store.choose_take(dataset_id, clip_id, body.take)
    store.update_clip(dataset_id, clip_id, **fields)
    return _clip_out(request, dataset_id, clip_id)
