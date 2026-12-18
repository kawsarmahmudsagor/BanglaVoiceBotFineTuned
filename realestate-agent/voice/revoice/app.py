"""The voice service's FastAPI app: /health and the per-call /ws (spec §4.2, §5)."""

import asyncio
import contextlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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
CLOSE_INTERNAL_ERROR = 1011
DRAIN_S = 0.5
BUSY_TEXT = "আমাদের এজেন্ট এখন অন্য কলে আছেন, একটু পরে আবার চেষ্টা করুন।"
FORBIDDEN_COMMANDS = frozenset({"update_settings", "select_model", "update_rag", "clear", "rescan"})


@dataclass(frozen=True)
class CloseCall:
    """Emitted by a call controller to end the call: the socket sends what was queued before it, ends the call with
    controller.end(reason) and closes with code."""
    code: int = 1000
    reason: str = "end_call"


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
        close_requested = asyncio.Event()
        closing: list[CloseCall] = []

        def enqueue(item) -> None:  # called from worker threads
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                pass  # loop closed: the client is gone

        async def sender() -> None:
            while True:
                item = await queue.get()
                if isinstance(item, CloseCall):
                    if not closing:
                        closing.append(item)
                        close_requested.set()
                    continue
                if isinstance(item, (bytes, bytearray)):
                    await ws.send_bytes(bytes(item))
                else:
                    await ws.send_json(item)

        session = slot.session
        controller = None
        reason = "disconnect"
        disconnected = False
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"call-{slot.id}")

        def run_command(command: dict) -> None:
            try:
                controller.on_command(command)
            except Exception:
                log.exception("controller.on_command failed")
        sender_task = asyncio.create_task(sender())
        close_task = asyncio.create_task(close_requested.wait())
        receive_task: asyncio.Task | None = None
        session.attach(enqueue, enqueue)
        try:
            controller = call_factory(slot, ticket, enqueue)
            slot.call = controller
            try:
                await asyncio.wait_for(asyncio.to_thread(controller.start), timeout=config.heartbeat_s)
            except asyncio.TimeoutError:
                log.error("controller.start did not return within %.1fs", config.heartbeat_s)
                reason = "start_timeout"
            while reason != "start_timeout":
                if receive_task is None:
                    receive_task = asyncio.ensure_future(ws.receive())
                done, _ = await asyncio.wait({receive_task, close_task}, timeout=config.heartbeat_s,
                                             return_when=asyncio.FIRST_COMPLETED)
                if close_task in done:
                    reason = closing[0].reason
                    break
                if not done:
                    reason = "timeout"
                    break
                msg = receive_task.result()
                receive_task = None
                if msg["type"] == "websocket.disconnect":
                    disconnected = True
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
                worker.submit(run_command, command)
        except WebSocketDisconnect:
            disconnected = True
        finally:
            for task in (receive_task, close_task):
                if task is not None and not task.done():
                    task.cancel()

            async def cleanup() -> None:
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
                    try:
                        await asyncio.to_thread(worker.shutdown, True, cancel_futures=True)
                        session.detach()
                        if not disconnected:
                            # Let queued replies go out before the sender stops.
                            deadline = loop.time() + DRAIN_S
                            while not queue.empty() and loop.time() < deadline:
                                await asyncio.sleep(0.02)
                        sender_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await sender_task
                    finally:
                        await asyncio.to_thread(pool.release, slot)

            # Shielded: a cancelled handler (server shutdown) still ends the call and frees the slot.
            await asyncio.shield(asyncio.ensure_future(cleanup()))
        if reason != "disconnect":
            if closing:
                code = closing[0].code
            else:
                code = CLOSE_INTERNAL_ERROR if reason == "start_timeout" else CLOSE_GOING_AWAY
            with contextlib.suppress(RuntimeError):
                await ws.close(code=code)

    return app
