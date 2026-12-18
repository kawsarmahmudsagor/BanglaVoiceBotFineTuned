"""The voice service's FastAPI app: /health and the per-call /ws (spec §4.2, §5)."""

import asyncio
import json
import logging
from typing import Callable
from urllib.parse import urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from reapp.config import get_settings
from revoice.auth import Ticket, TicketError, verify_ticket
from revoice.config import VoiceConfig
from revoice.slots import Slot, SlotPool

log = logging.getLogger(__name__)

CLOSE_TRY_AGAIN_LATER = 1013
CLOSE_GOING_AWAY = 1001
CLOSE_BAD_TICKET = 4401
BUSY_TEXT = "আমাদের এজেন্ট এখন অন্য কলে আছেন, একটু পরে আবার চেষ্টা করুন।"
FORBIDDEN_COMMANDS = frozenset({"update_settings", "select_model", "update_rag", "clear", "rescan"})


def _same_origin(origin: str | None, host: str | None, allowed: list[str]) -> bool:
    """Non-browser clients (no Origin), pages served from this host, and the configured CORS origins."""
    if not origin:
        return True
    if origin.rstrip("/") in allowed:
        return True
    return bool(host) and urlsplit(origin).netloc.lower() == host.lower()


def _forbidden(command: dict) -> bool:
    kind = command.get("type")
    return kind in FORBIDDEN_COMMANDS or (isinstance(kind, str) and kind.startswith("rag_"))


def create_app(config: VoiceConfig, pool: SlotPool, call_factory: Callable[[Slot, Ticket, Callable], object],
               allowed_origins: list[str] | None = None) -> FastAPI:
    if allowed_origins is None:
        allowed_origins = get_settings().cors_origins
    allowed = [o.rstrip("/") for o in allowed_origins]
    app = FastAPI(title="Real-estate voice service")

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        if not _same_origin(ws.headers.get("origin"), ws.headers.get("host"), allowed):
            log.warning("rejected WebSocket from origin %r", ws.headers.get("origin"))
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            ticket = verify_ticket(ws.query_params.get("ticket", ""), config.jwt_secret)
        except TicketError:
            await ws.close(code=CLOSE_BAD_TICKET)
            return
        slot = pool.acquire()
        if slot is None:
            await ws.send_json({"type": "error", "code": "busy", "message": BUSY_TEXT})
            await ws.close(code=CLOSE_TRY_AGAIN_LATER)
            return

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

        session = slot.session
        controller = None
        reason = "disconnect"
        sender_task = asyncio.create_task(sender())
        session.attach(enqueue, enqueue)
        try:
            controller = call_factory(slot, ticket, enqueue)
            slot.call = controller
            await asyncio.to_thread(controller.start)
            while True:
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=config.heartbeat_s)
                except asyncio.TimeoutError:
                    reason = "timeout"
                    break
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    session.on_client_audio(msg["bytes"])
                    continue
                text = msg.get("text")
                if text is None:
                    continue
                try:
                    command = json.loads(text)
                except json.JSONDecodeError:
                    enqueue({"type": "error", "code": "bad_command", "message": "invalid JSON"})
                    continue
                if not isinstance(command, dict):
                    enqueue({"type": "error", "code": "bad_command", "message": "command must be an object"})
                    continue
                if command.get("type") == "ping":
                    continue
                if _forbidden(command):
                    enqueue({"type": "error", "code": "forbidden", "message": "command not allowed on a call"})
                    continue
                controller.on_command(command)
        except WebSocketDisconnect:
            pass
        finally:
            try:
                if controller is not None:
                    try:
                        await asyncio.to_thread(controller.end, reason)
                    except Exception:
                        log.exception("controller.end failed")
                for stop in ("stop_listening", "stop_speaking"):
                    try:
                        session.handle({"type": stop})
                    except Exception:
                        log.exception("session %s failed", stop)
            finally:
                session.detach()
                sender_task.cancel()
                pool.release(slot)
        if reason == "timeout":
            try:
                await ws.close(code=CLOSE_GOING_AWAY)
            except RuntimeError:
                pass

    return app
