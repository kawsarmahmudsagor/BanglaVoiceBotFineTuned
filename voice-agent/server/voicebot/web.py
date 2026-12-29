"""FastAPI app: /api/config, /api/catalog, the /ws WebSocket and the built UI. See spec §4.8 (v2: §4.9).

    python -m voicebot.web
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from voicebot.config import REPO_ROOT, Settings

log = logging.getLogger(__name__)

WEB_DIST = REPO_ROOT / "web" / "dist"
# The playground slot's logs_dir: turns.jsonl, turns.log (its readable copy), audio/, turns/<conversation>.log and
# latency-<date>.jsonl (voicebot.slot_parts, voicebot.turn_files).
LOGS_DIR = REPO_ROOT / "logs"
CLOSE_TRY_AGAIN_LATER = 1013
CLOSE_POLICY_VIOLATION = 1008


def _same_origin(origin: str | None, host: str | None) -> bool:
    """Allow non-browser clients (no Origin header) and pages served from this host.

    The Vite dev proxy forwards the browser's Host (localhost:5180), so the dev UI passes too.
    """
    if not origin:
        return True
    return bool(host) and urlsplit(origin).netloc.lower() == host.lower()


CATALOG = REPO_ROOT / "server" / "voicebot" / "catalog.toml"
FALLBACK = {"stt_final": "whisper-turbo-bn", "stt_realtime": "off", "tts_model": "indicf5"}


def default_catalog(settings: Settings):
    """Without catalog.toml: the v1 models only (faster-whisper from STT_*, Kokoro)."""
    from voicebot.catalog import Entry

    s = settings
    return [Entry(slug="whisper-small-en", kind="stt", role="final", engine="faster_whisper", model=s.stt_model,
                  device=s.stt_device, family="faster-whisper", options={"compute_type": s.stt_compute_type}),
            Entry(slug="kokoro", kind="tts", role=None, engine="KokoroEngine", model="kokoro", device="cuda",
                  family="kokoro", voice=s.tts_voice)]


def session_callbacks(holder: list) -> dict[str, Callable]:
    """Recorder callbacks that forward to the session once holder[0] is filled.

    They return None: a truthy return from some RealtimeSTT callbacks aborts transcription. They never
    raise: RealtimeSTT's recording worker re-raises a callback's exception, which stops STT until a restart.
    """
    def to_session(name: str) -> Callable[..., None]:
        def call(*args) -> None:
            if holder:
                try:
                    getattr(holder[0], name)(*args)
                except Exception:
                    log.exception("session callback %s failed", name)
            return None
        return call

    return {
        "on_realtime_transcription_update": to_session("on_partial"),
        "on_recording_start": to_session("on_recording_start"),
        "on_recording_stop": to_session("on_recording_stop"),
        "on_turn_detection_start": to_session("on_speech_pause"),
        "on_turn_detection_stop": to_session("on_speech_resume"),
    }


def build_session(settings: Settings):
    """The real wiring (the playground): one slot (voicebot.slot_parts) over shared parts that start no llama-server, so
    the slot's backend owns it and an LLM switch restarts it. The session's close() also closes the shared parts."""
    from voicebot.bn.speech_text import to_speech
    from voicebot.slot_parts import _build_slot, build_shared

    shared = build_shared(settings, start_llm_server=False)
    try:
        return _build_slot(shared, logs_dir=LOGS_DIR, overrides=None, shop=_load_shop(settings),
                           tts_text_hook=to_speech, rag=True, metrics_sink=None, server_factory=None, owns_shared=True)
    except BaseException:
        shared.close()
        raise


def start_with_sampler(gpu, build: Callable[[], Any], cleanup: Callable[[], None]):
    """Starts the GPU sampler, then build(); if build raises, the sampler is stopped and cleanup() runs."""
    gpu.start()
    try:
        return build()
    except BaseException:
        _safe_call(gpu.stop, "gpu.stop")
        _safe_call(cleanup, "cleanup after a failed session build")
        raise


def _conversation(s: Settings):
    """TOOLS_ENABLED: the RAG template that leaves shop facts to the tools (the default one forbids anything else)."""
    from voicebot.conversation import Conversation
    if s.tools_enabled:
        from voicebot.shop.tools_v1 import SELLER_RAG_TEMPLATE
        return Conversation(s.system_prompt, s.history_turns, rag_template=SELLER_RAG_TEMPLATE)
    return Conversation(s.system_prompt, s.history_turns)


def _load_shop(s: Settings):
    """A fresh mock shop per session (orders placed in a call stay in memory); None when its data cannot load."""
    from voicebot.shop.mock_shop import MockShop
    try:
        return MockShop.load(s.shop_data)
    except (OSError, ValueError) as e:
        log.warning("mock shop not loaded from %s: %s; tool calling is unavailable", s.shop_data or "default", e)
        return None


def _jev_factory(s: Settings, shop) -> Callable | None:
    """Makes the Jev pipeline's helper for the mock shop's tools; None without the shop or an OpenRouter key."""
    if shop is None or not s.openrouter_api_key:
        return None

    def factory():
        from voicebot.jev.shop import SHOP
        from voicebot.jev.small_models import SmallModels
        from voicebot.jev.turn_assist import CallAssist
        return CallAssist(SmallModels(s.openrouter_api_key), SHOP, shop.schemas())
    return factory


def _build_translit(s: Settings):
    """The TTS-side Latin -> Bangla converter (voicebot.bn.latin), warmed with the shop's names; None when off."""
    from voicebot.bn.latin import from_settings
    tr = from_settings(s)
    if tr is not None:
        try:
            shop_file = s.shop_data or Path(__file__).parent / "shop" / "mock_shop.json"
            new = tr.warm([shop_file.read_text(encoding="utf-8")])
            if new:
                log.info("translit: %d shop words not in the table (TRANSLIT_LEARN=%s)", new, s.translit_learn)
        except OSError:
            pass
    return tr


def make_close(session, gpu, backend, *, rag=None, stt_stream=None) -> Callable[[], None]:
    """The real session's close(): the GPU sampler (None: a slot's shared sampler, left running), its own close, then
    the TTS stream, the recorder, RAG and the LLM backend. session.audio.recorder and session.stream are read at close
    time: a model switch replaces them."""
    close_session = session.close

    def close_all() -> None:
        if gpu is not None:
            _safe_call(gpu.stop, "gpu.stop")
        shutdown_resources(close_session, session.audio.recorder, backend, rag=rag, stream=session.stream,
                           stt_stream=stt_stream)

    return close_all


def _build_word_aligner(s: Settings):
    """The forced word aligner (its model loads when first switched on); None if it cannot be built."""
    try:
        from voicebot.aligner import WordAligner
        return WordAligner(device=s.word_align_device)
    except Exception:
        log.exception("word alignment is unavailable")
        return None


def _build_diarizer_factory(s: Settings) -> Callable | None:
    """The v4 diarizer factory (browser audio only, else None). It imports voicebot.diarizer when first
    called, so a server that never switches diarization on never imports it or transformers."""
    if s.audio_io != "browser":
        return None

    def factory(on_error: Callable[[str, str], None]):
        from voicebot.diarizer import Diarizer, NemotronModel
        return Diarizer(NemotronModel(device="cuda"), on_error=on_error)
    return factory


def _build_rag(s: Settings, on_event: Callable[[dict], None]):
    """The v3 RagService, started; None if it cannot be built, so the voice bot still runs."""
    try:
        from functools import partial

        from voicebot.rag.embedders import list_embedders, make_embedder
        from voicebot.rag.library import RagSettings
        from voicebot.rag.service import RagService

        rag = RagService(s.rag_dir, RagSettings(embedder=s.rag_embedder),
                         make_embedder=partial(make_embedder, device=s.rag_embed_device, ollama_url=s.ollama_url),
                         list_embedders=partial(list_embedders, s.ollama_url),
                         on_event=on_event, max_upload_mb=s.rag_max_upload_mb)
    except Exception:
        log.exception("RAG could not be built; running without it")
        return None
    try:
        rag.start()
    except Exception:
        log.exception("RAG could not start; running without it")
        try:
            rag.close()
        except Exception:
            log.exception("rag.close failed")
        return None
    return rag


def shutdown_resources(close_session: Callable[[], None], recorder, backend, *,
                       recorder_timeout: float = 10.0, rag=None, stream=None, stt_stream=None) -> None:
    """Stop everything; the LLM backend (llama-server) is closed whatever else fails or hangs. stream: the TTS stream
    (a worker stream's shutdown() ends its worker process); stt_stream: the streaming transcriber's threads."""
    try:
        close_session()
    except Exception:
        log.exception("session.close failed")
    try:
        if stt_stream is not None:
            _safe_call(stt_stream.close, "stt_stream.close")
        if rag is not None:
            _safe_call(rag.close, "rag.close")
        shutdown = getattr(stream, "shutdown", None)
        if callable(shutdown):
            _bounded(shutdown, "stream.shutdown", "tts-shutdown", recorder_timeout)
        _bounded(recorder.shutdown, "recorder.shutdown", "stt-shutdown", recorder_timeout)
    finally:
        backend.close()


def _bounded(fn: Callable[[], None], what: str, name: str, timeout: float) -> None:
    """fn() on a daemon thread, waited for at most timeout seconds (a hung shutdown must not block the rest)."""
    t = threading.Thread(target=_safe_call, args=(fn, what), name=name, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        log.warning("%s did not finish within %.0fs; continuing", what, timeout)


def _safe_call(fn: Callable[[], None], what: str) -> None:
    try:
        fn()
    except Exception:
        log.exception("%s failed", what)


def create_app(settings: Settings | None = None, *,
               session_factory: Callable[[Settings], Any] | None = None,
               web_dist: Path = WEB_DIST) -> FastAPI:
    settings = settings or Settings.load()
    factory = session_factory or build_session
    state: dict[str, Any] = {"session": None, "connected": False}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Loading models blocks for a while; keep it off the event loop.
        state["session"] = await asyncio.to_thread(factory, settings)
        log.info("ready")
        try:
            yield
        finally:
            await asyncio.to_thread(state["session"].close)

    app = FastAPI(title="Local voice bot", lifespan=lifespan)

    @app.get("/api/config")
    def get_config() -> dict:
        return state["session"].config()

    @app.get("/api/catalog")
    def get_catalog() -> list:
        return state["session"].catalog()

    @app.get("/api/tts/refs")
    def get_tts_refs() -> list:
        """The reference voices of the TTS model in use (Settings dropdown; select with update_settings tts_ref)."""
        return state["session"].tts_refs()

    @app.post("/api/catalog/rescan")
    def rescan_catalog() -> list:
        from voicebot.bn.runs import load_entries

        session = state["session"]
        if session.rescan(load_entries(CATALOG, settings.voice_runs_root)) is False:
            raise HTTPException(status_code=409, detail="A model switch is in progress; rescan when it has finished.")
        return session.catalog()

    def _rag():
        rag = getattr(state["session"], "rag", None)
        if rag is None:
            raise HTTPException(status_code=503, detail="RAG is not available")
        return rag

    @app.post("/api/rag/documents", status_code=202)
    async def rag_upload(files: list[UploadFile]) -> list:
        rag = _rag()
        results = []
        for f in files:
            data = await f.read()
            results.append(await asyncio.to_thread(rag.upload, f.filename or "file", data))
        return results

    @app.get("/api/rag/documents")
    def rag_documents() -> list:
        return _rag().status_event()["documents"]

    @app.delete("/api/rag/documents/{doc_id}", status_code=204)
    async def rag_delete(doc_id: str) -> Response:
        if not await asyncio.to_thread(_rag().delete, doc_id):
            raise HTTPException(status_code=404, detail="unknown document")
        return Response(status_code=204)

    @app.post("/api/rag/reindex", status_code=202)
    async def rag_reindex() -> dict:
        from voicebot.rag.service import RagError
        try:
            await asyncio.to_thread(_rag().reindex_all)
        except RagError as e:
            raise HTTPException(status_code=409, detail=str(e))
        return {"state": "queued"}

    @app.get("/api/rag/embedders")
    async def rag_embedders() -> list:
        return (await asyncio.to_thread(_rag().config_event))["embedders"]

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        # Browsers do not apply CORS to WebSockets: without this check any page the user
        # visits could connect, change settings and, in server audio mode, switch on the
        # PC microphone and read the transcripts.
        if not _same_origin(ws.headers.get("origin"), ws.headers.get("host")):
            log.warning("rejected WebSocket from origin %r", ws.headers.get("origin"))
            await ws.close(code=CLOSE_POLICY_VIOLATION)
            return
        await ws.accept()
        session = state["session"]
        if state["connected"]:
            await ws.send_json({"type": "error", "code": "session_busy",
                                "message": "Another browser tab is already connected."})
            await ws.close(code=CLOSE_TRY_AGAIN_LATER)
            return
        state["connected"] = True
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def enqueue(item) -> None:  # called from worker threads
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                pass  # loop closed: the client is gone

        async def sender() -> None:
            while True:
                item = await queue.get()
                if isinstance(item, (bytes, bytearray)):
                    await ws.send_bytes(bytes(item))
                else:
                    await ws.send_json(item)

        sender_task = asyncio.create_task(sender())
        session.attach(enqueue, enqueue)
        try:
            await ws.send_json({"type": "config", **session.config()})
            await ws.send_json({"type": "catalog", "entries": session.catalog()})
            for event in await asyncio.to_thread(session.rag_events):
                await ws.send_json(event)
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    session.on_client_audio(msg["bytes"])
                elif msg.get("text") is not None:
                    try:
                        command = json.loads(msg["text"])
                    except json.JSONDecodeError:
                        enqueue({"type": "error", "code": "bad_command", "message": "invalid JSON"})
                        continue
                    if not isinstance(command, dict):
                        enqueue({"type": "error", "code": "bad_command", "message": "command must be an object"})
                        continue
                    session.handle(command)
        except WebSocketDisconnect:
            pass
        finally:
            try:
                session.handle({"type": "stop_listening"})
                session.handle({"type": "stop_speaking"})
            finally:
                session.detach()
                state["connected"] = False
                sender_task.cancel()

    call_page = web_dist / "call.html"
    if call_page.is_file():
        @app.get("/call", include_in_schema=False)
        def call_ui() -> FileResponse:
            return FileResponse(call_page)

    if web_dist.is_dir():
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="web")
    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Read by the TTS worker and its client, as in the real-estate agent: real comma pauses and the seed picked by ear.
    os.environ.setdefault("F5_COMMA_PIECES", "1")
    os.environ.setdefault("TTS_SEED", "1")
    settings = Settings.load()
    ssl = {}
    if settings.web_ssl_certfile and settings.web_ssl_keyfile:
        ssl = {"ssl_certfile": str(settings.web_ssl_certfile), "ssl_keyfile": str(settings.web_ssl_keyfile)}
    uvicorn.run(create_app(settings), host=settings.web_host, port=settings.web_port, log_level="info", **ssl)


if __name__ == "__main__":
    main()
