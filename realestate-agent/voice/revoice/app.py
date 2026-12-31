"""The voice service's FastAPI app: /health, the per-call /ws (spec §4.2, §5) and /internal/* (revoice.internal).
start_service() loads the shared models and the slots in the app's lifespan (python -m revoice)."""

import asyncio
import contextlib
import dataclasses
import json
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from reapp.config import get_settings
from revoice.auth import Ticket, TicketError, UsedTickets, verify_ticket
from revoice.config import VoiceConfig
from revoice.internal import create_internal_router
from revoice.settings_apply import Applier
from revoice.slots import Slot, SlotPool

log = logging.getLogger(__name__)

CLOSE_TRY_AGAIN_LATER = 1013
CLOSE_GOING_AWAY = 1001
CLOSE_BAD_TICKET = 4401
CLOSE_INTERNAL_ERROR = 1011
# The service ended the call (a model switch): the browser shows a neutral "call ended", not the busy line (1013).
CLOSE_SERVICE_ENDED = 4000
DRAIN_S = 0.5
# A call that comes while the models load (a changed voice or LLM, a restart) waits this long for its slot.
LOAD_WAIT_S = 120.0
LOAD_POLL_S = 0.25
BUSY_TEXT = "আমাদের এজেন্ট এখন অন্য কলে আছেন, একটু পরে আবার চেষ্টা করুন।"
# No slot, and not because of another call: the models are still loading or could not be loaded.
UNAVAILABLE_TEXT = "এজেন্ট এখনো প্রস্তুত নয়, একটু পরে আবার চেষ্টা করুন।"
FORBIDDEN_COMMANDS = frozenset({"update_settings", "select_model", "update_rag", "clear", "rescan"})


@dataclass(frozen=True)
class CloseCall:
    """Emitted by a call controller to end the call: the socket sends what was queued before it, ends the call with
    controller.end(reason) and closes with code."""
    code: int = 1000
    reason: str = "end_call"


_LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})


def _same_origin(origin: str | None, host: str | None, allowed: list[str], *, peer: str | None = None,
                 forwarded_host: str | None = None) -> bool:
    """Non-browser clients (no Origin), pages served from this host, and the configured CORS origins. Behind the
    frontend's proxy (Next.js rewrites /voice/* to this service from the same machine) the page's host arrives as
    X-Forwarded-Host: trusted only when the TCP peer is loopback, so a LAN or tunnel origin works through the proxy
    while direct access from elsewhere still needs BACKEND_CORS_ORIGINS."""
    if not origin:
        return True
    if origin.rstrip("/") in allowed:
        return True
    netloc = urlsplit(origin).netloc.lower()
    if host and netloc == host.lower():
        return True
    if forwarded_host and peer in _LOOPBACK:
        # The first entry is the host the browser asked for (a chain of proxies appends theirs).
        return netloc == forwarded_host.split(",")[0].strip().lower()
    return False


def _forbidden(command: dict) -> bool:
    kind = command.get("type")
    return kind in FORBIDDEN_COMMANDS or (isinstance(kind, str) and kind.startswith("rag_"))


class _Inbox:
    """The socket's messages. What the browser sends while its call waits for a slot is kept and read first."""

    def __init__(self, ws: WebSocket) -> None:
        self._ws = ws
        self._early: deque[dict] = deque()
        self._pending: asyncio.Task | None = None

    async def receive(self) -> dict:
        if self._early:
            return self._early.popleft()
        if self._pending is not None:
            task, self._pending = self._pending, None
            return await task
        return await self._ws.receive()

    async def wait_for_slot(self, pool: SlotPool) -> Slot | None:
        """The first slot that is free once the models are loaded; None when none came or the browser left."""
        deadline = asyncio.get_running_loop().time() + LOAD_WAIT_S
        while pool.loading() and asyncio.get_running_loop().time() < deadline:
            if self._pending is None:
                self._pending = asyncio.ensure_future(self._ws.receive())
            done, _ = await asyncio.wait({self._pending}, timeout=LOAD_POLL_S)
            if done:
                message, self._pending = self._pending.result(), None
                if message["type"] == "websocket.disconnect":
                    self._early.append(message)
                    return None
                if message.get("text") is not None:   # sound from before the call is not part of it
                    self._early.append(message)
            if (slot := pool.acquire()) is not None:
                return slot
        return pool.acquire()

    @property
    def left(self) -> bool:
        return any(m["type"] == "websocket.disconnect" for m in self._early)

    def close(self) -> None:
        if self._pending is not None:
            self._pending.cancel()


@dataclass
class Runtime:
    """What the running service holds: start_service()'s product, closed when the app stops."""
    pool: SlotPool
    call_factory: Callable[[Slot, Ticket, Callable], object]
    applier: Applier
    close: Callable[[], None]


def create_app(config: VoiceConfig, pool: SlotPool | None = None,
               call_factory: Callable[[Slot, Ticket, Callable], object] | None = None,
               allowed_origins: list[str] | None = None, *, applier: Applier | None = None,
               startup: Callable[[], Runtime] | None = None) -> FastAPI:
    """Either the pool, call_factory and applier directly (tests) or startup, run in the lifespan off the event loop,
    which builds them (the service)."""
    if allowed_origins is None:
        allowed_origins = get_settings().cors_origins
    allowed = [o.rstrip("/") for o in allowed_origins]
    state: dict = {"pool": pool, "call_factory": call_factory, "applier": applier}
    used_tickets = UsedTickets()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        runtime = await asyncio.to_thread(startup) if startup is not None else None
        if runtime is not None:
            state.update(pool=runtime.pool, call_factory=runtime.call_factory, applier=runtime.applier)
            log.info("voice service ready: %d slot(s)", len(runtime.pool.slots))
        try:
            yield
        finally:
            if runtime is not None:
                await asyncio.to_thread(runtime.close)

    app = FastAPI(title="Real-estate voice service", lifespan=lifespan)
    app.include_router(create_internal_router(config.internal_token, lambda: state["applier"]))

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        peer = ws.client.host if ws.client is not None else None
        if not _same_origin(ws.headers.get("origin"), ws.headers.get("host"), allowed, peer=peer,
                            forwarded_host=ws.headers.get("x-forwarded-host")):
            log.warning("rejected WebSocket from origin %r", ws.headers.get("origin"))
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            ticket = verify_ticket(ws.query_params.get("ticket", ""), config.jwt_secret)
        except TicketError:
            await ws.close(code=CLOSE_BAD_TICKET)
            return
        if not used_tickets.claim(ticket.jti, ticket.expires_at):
            log.warning("rejected a reused call ticket")
            await ws.close(code=CLOSE_BAD_TICKET)
            return
        pool, call_factory = state["pool"], state["call_factory"]
        inbox = _Inbox(ws)
        slot = pool.acquire() if pool is not None else None
        if slot is None and pool is not None and pool.loading():
            log.info("a call waits for the models to load")
            try:
                await ws.send_json({"type": "preparing"})
                slot = await inbox.wait_for_slot(pool)
            except (WebSocketDisconnect, RuntimeError):
                inbox.close()
                return
            if inbox.left and slot is None:
                return
        if slot is None:
            inbox.close()
            in_use = pool is not None and pool.in_use()
            await ws.send_json({"type": "error", "code": "busy", "message": BUSY_TEXT if in_use else UNAVAILABLE_TEXT})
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
                    receive_task = asyncio.ensure_future(inbox.receive())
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
            inbox.close()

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


def _load_phone_reader(models: tuple[str, ...]):
    """The models that read spoken phone numbers; None when switched off or when they cannot load (calls still work)."""
    if not models:
        return None
    from revoice.phone_reader import PhoneReader
    try:
        return PhoneReader.load(models)
    except Exception:
        log.exception("the phone-number models could not be loaded; numbers come from the call's own STT")
        return None


def start_service(config: VoiceConfig) -> Runtime:
    """Loads the shared parts (catalog, the shared llama-server for a local LLM on port 8092 with one parallel slot
    per call slot (VOICE_SLOTS), GPU sampler) and builds the slot plan's slots one at a time on the saved settings
    (spec §6.4). A slot that fails to load is left failed (status shows it); the next apply retries it."""
    from voicebot.config import Settings
    from voicebot.slot_parts import build_shared

    from reapp.services import agent_config_service
    from revoice.call import CallController
    from revoice.call_log import CallLog, start_retention
    from revoice import spoken_words
    from revoice.settings_apply import SlotBuilder, from_config, service_settings
    from revoice.jev_profile import Assistant

    env = service_settings(Settings.load(), config.slots, config.llm_hedge_ms)
    applied = from_config(agent_config_service.load(), env)
    shared = build_shared(dataclasses.replace(env, llm_model=applied.llm_model, openrouter_api_key=applied.api_key))
    builder = SlotBuilder(shared, config.logs_dir, barge_in_ms=config.barge_in_ms,
                          fillers=config.fillers, raw_logs=config.log_customer_text)
    retention = start_retention(config.logs_dir, config.log_retention_days)
    phone_reader = _load_phone_reader(config.phone_stt)
    pool = SlotPool(lambda slot_id, version: builder(slot_id, applied), 0)
    applier = Applier(pool, shared, env, agent_config_service.load, applied=applied, build=builder,
                      max_slots=config.slots, drain_timeout_s=config.drain_timeout_s,
                      learn_words=lambda: spoken_words.learn(shared.translit))
    translit = shared.translit
    assistant = Assistant(lambda: applier.settings, translit.convert if translit is not None else None)

    def close() -> None:
        retention.set()
        applier.close()
        for slot in list(pool.slots):
            if slot.session is not None:
                try:
                    slot.session.close()
                except Exception:
                    log.exception("closing slot %d failed", slot.id)
        if phone_reader is not None:
            phone_reader.close()
        assistant.close()
        shared.close()

    try:
        applier.start()
        applier.learn_words()
    except BaseException:
        close()
        raise

    def call_factory(slot: Slot, ticket: Ticket, emit: Callable) -> CallController:
        return CallController(slot, ticket, emit, metrics=builder.dispatcher(slot.id), phone_reader=phone_reader,
                              call_log=CallLog(config.logs_dir, with_text=config.log_customer_text),
                              conversations_dir=config.conversations_dir, save_audio=config.save_audio,
                              assistant=assistant)

    return Runtime(pool=pool, call_factory=call_factory, applier=applier, close=close)
