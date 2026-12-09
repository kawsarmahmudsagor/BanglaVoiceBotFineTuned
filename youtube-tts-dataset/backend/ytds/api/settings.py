"""Global settings, LLM connection test and health."""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from .. import models as model_registry
from ..config import Settings, Thresholds, elevenlabs_keys, llm_target
from .. import sysload
from ..llm import OllamaClient
from ..pipeline.elevenlabs import ElevenLabsClient
from ..store import STT_PROVIDERS, Store

TTS_MODELS = ("eleven_v3", "eleven_v4", "eleven_v4_turbo")  # ElevenLabs TTS models a dataset can use

router = APIRouter(prefix="/api")

CHECK_TIMEOUT_S = 5.0
DNSMOS_MODEL = "DNSMOS P.835 OVRL (torchmetrics)"


class SettingsUpdate(BaseModel):
    thresholds: Thresholds | None = None
    cookies_path: str | None = None  # "" clears it
    llm_host: str | None = None
    llm_model: str | None = None
    model_a: str | None = None  # transcription option ids (spec 2.2)
    model_b: str | None = None
    stt_provider: str | None = None  # "local" or "elevenlabs" (spec 2026-12-03 ElevenLabs)


def llm_config(store: Store, settings: Settings) -> tuple[str, str]:
    """(host, model): LLM_GPU in .env decides when set; otherwise the Settings page values win over the
    environment."""
    target = llm_target(settings)
    if target is not None:
        return target
    return (store.get_setting("llm_host") or settings.ollama_host,
            store.get_setting("llm_model") or settings.llm_model)


def make_llm(store: Store, settings: Settings, timeout: float = 120.0) -> OllamaClient:
    host, model = llm_config(store, settings)
    return OllamaClient(host, model, settings.ollama_api_key or None, timeout=timeout)


def stt_status(request: Request) -> dict:
    """Provider and ElevenLabs key counts (never the keys): the runner's client, which knows which keys ran out."""
    runner, settings = request.app.state.runner, request.app.state.settings
    client = getattr(runner, "eleven", None) or ElevenLabsClient(elevenlabs_keys(settings), settings.elevenlabs_model)
    return {"provider": request.app.state.store.stt_provider(), **client.status()}


def stage_models(llm_model: str, store: Store, stt: dict | None = None) -> dict:
    """Read-only list of the model behind each stage (spec section 4.4); model A/B are the current choices."""
    from dataprep.steps.speakers import MODEL as SPEAKER_MODEL

    from ..exporter import _model_ids

    ids = _model_ids()
    label = {o.id: o.label for o in model_registry.OPTIONS}
    return {"separate": ids["separation"], "vad": ids["vad"], "dnsmos": DNSMOS_MODEL, "speaker": SPEAKER_MODEL,
            "model_a": _model_a_label(label[model_registry.current(store, "a")], stt),
            "model_b": label[model_registry.current(store, "b")], "llm": llm_model}


def _model_a_label(local: str, stt: dict | None) -> str:
    if stt and stt["provider"] == "elevenlabs":
        return f"ElevenLabs {stt['model']} (fallback: {local})"
    return local


def transcription_choices(store: Store, settings: Settings) -> dict:
    out = {}
    for slot in ("a", "b"):
        opts = []
        for o in model_registry.options(slot):
            ok, expected = model_registry.available(o.id, settings)
            opts.append({"id": o.id, "label": o.label, "available": ok, "expected": expected})
        out[slot] = {"current": model_registry.current(store, slot), "options": opts}
    return out


def _check_model(slot: str, option_id: str, store: Store, settings: Settings) -> None:
    o = model_registry.BY_ID.get(option_id)
    if o is None or o.slot != slot:
        raise HTTPException(422, f"unknown model {slot.upper()} option: {option_id}")
    if option_id == model_registry.current(store, slot):
        return  # resending the current choice (a whole-form save) is not a change
    ok, expected = model_registry.available(option_id, settings)
    if not ok:
        raise HTTPException(422, f"model {option_id} is not available: folder not found: {expected}")


def _settings_body(request: Request) -> dict:
    store, settings = request.app.state.store, request.app.state.settings
    host, model = llm_config(store, settings)
    stt = stt_status(request)
    return {"thresholds": store.get_thresholds().model_dump(), "cookies_path": store.get_setting("cookies_path") or "",
            "llm_host": host, "llm_model": model, "llm_gpu": settings.llm_gpu, "models": stage_models(model, store, stt),
            "transcription": transcription_choices(store, settings), "stt": stt,
            "tts": {"key_set": bool(settings.elevenlabs_tts_key), "model_choices": list(TTS_MODELS)}}


@router.get("/settings")
def get_settings(request: Request) -> dict:
    return _settings_body(request)


@router.put("/settings")
def put_settings(body: SettingsUpdate, request: Request) -> dict:
    store, runner, settings = request.app.state.store, request.app.state.runner, request.app.state.settings
    if body.cookies_path:
        if not Path(body.cookies_path).is_file():
            raise HTTPException(400, f"cookies file not found: {body.cookies_path}")
    for slot in ("a", "b"):  # validate before anything is stored
        value = getattr(body, f"model_{slot}")
        if value is not None:
            _check_model(slot, value, store, settings)
    if body.stt_provider is not None:
        if body.stt_provider not in STT_PROVIDERS:
            raise HTTPException(422, f"unknown STT provider: {body.stt_provider}")
        if body.stt_provider == "elevenlabs" and not elevenlabs_keys(settings):
            raise HTTPException(422, "no ElevenLabs keys: set ELEVENLABS_API_KEYS in .env and restart")
    if body.thresholds is not None:
        store.set_thresholds(body.thresholds)
    if body.cookies_path is not None:
        store.set_setting("cookies_path", body.cookies_path.strip())
    llm_changed = False
    for key in ("llm_host", "llm_model"):
        value = getattr(body, key)
        if value is not None and value.strip() and not settings.llm_gpu:  # LLM_GPU in .env decides then
            store.set_setting(key, value.strip())
            llm_changed = True
    if llm_changed:
        runner.llm = make_llm(store, settings)
    for slot in ("a", "b"):
        value = getattr(body, f"model_{slot}")
        if value is None or value == model_registry.current(store, slot):
            continue
        store.set_setting(f"model_{slot}", value)
        gpu = getattr(runner, "gpu", None)
        if gpu is not None:  # the next transcribe stage loads the new choice
            gpu.unload(f"model_{slot}")
    if body.stt_provider is not None:
        store.set_setting("stt_provider", body.stt_provider)
    return _settings_body(request)


def _llm_ok(store: Store, settings: Settings) -> bool:
    try:
        return make_llm(store, settings, timeout=CHECK_TIMEOUT_S).show()
    except Exception:
        return False


@router.post("/settings/llm-test")
async def llm_test(request: Request) -> dict:
    store, settings = request.app.state.store, request.app.state.settings
    if await run_in_threadpool(_llm_ok, store, settings):
        return {"ok": True}
    host, model = llm_config(store, settings)
    return {"ok": False, "error": f"model {model} not reachable at {host}"}


def _cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@router.get("/health")
async def health(request: Request) -> dict:
    llm_ok = await run_in_threadpool(_llm_ok, request.app.state.store, request.app.state.settings)
    cuda = await run_in_threadpool(_cuda)
    return {"llm_ok": llm_ok, "cuda": cuda, "ffmpeg": shutil.which("ffmpeg") is not None}


@router.get("/system")
async def system_load() -> dict:
    """CPU, RAM and GPU load for the top bar (polled every few seconds)."""
    return await run_in_threadpool(sysload.snapshot)
