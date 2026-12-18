import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from jose import jwt
from starlette.websockets import WebSocketDisconnect

from revoice.app import BUSY_TEXT, create_app
from revoice.config import VoiceConfig
from revoice.slots import SlotPool
from fakes import FakeController, FakeSession


def make_ticket(secret: str) -> str:
    claims = {"aud": "voice", "channel": "inbound", "visitor_id": str(uuid.uuid4()),
              "exp": datetime.now(timezone.utc) + timedelta(minutes=5)}
    return jwt.encode(claims, secret, algorithm="HS256")


class Harness:
    def __init__(self, secret: str, size: int = 3, heartbeat_s: float = 30) -> None:
        self.sessions: dict[int, FakeSession] = {}
        self.controllers: list[FakeController] = []

        def build(slot_id: int, version: int) -> FakeSession:
            self.sessions[slot_id] = FakeSession()
            return self.sessions[slot_id]

        def factory(slot, ticket, emit) -> FakeController:
            controller = FakeController()
            self.controllers.append(controller)
            return controller

        self.pool = SlotPool(build, size)
        config = VoiceConfig(internal_token="t", jwt_secret=secret, heartbeat_s=heartbeat_s)
        self.client = TestClient(create_app(config, self.pool, factory, allowed_origins=["http://allowed.test"]))
        self.url = "/ws?ticket=" + make_ticket(secret)


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


@pytest.fixture
def h(secret):
    return Harness(secret)


def test_health(h):
    assert h.client.get("/health").json() == {"ok": True}


def test_ws_busy_when_full(h):
    with h.client.websocket_connect(h.url) as a, h.client.websocket_connect(h.url) as b, \
            h.client.websocket_connect(h.url) as c:
        a.send_json({"type": "ping"}); b.send_json({"type": "ping"}); c.send_json({"type": "ping"})
        assert wait_for(lambda: all(s["state"] == "in_call" for s in h.pool.status()["slots"]))
        with h.client.websocket_connect(h.url) as d:
            msg = d.receive_json()
            assert msg == {"type": "error", "code": "busy", "message": BUSY_TEXT}
            with pytest.raises(WebSocketDisconnect) as exc:
                d.receive_json()
            assert exc.value.code == 1013


def test_ws_bad_ticket_4401(h):
    with h.client.websocket_connect("/ws?ticket=nope") as ws:
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 4401
    assert all(s["state"] == "idle" for s in h.pool.status()["slots"])


def test_ws_forbidden_commands(h):
    with h.client.websocket_connect(h.url) as ws:
        for kind in ("update_settings", "select_model", "update_rag", "rag_delete", "clear", "rescan"):
            ws.send_json({"type": kind})
            msg = ws.receive_json()
            assert msg["type"] == "error" and msg["code"] == "forbidden"
        ws.send_json({"type": "ping"})
        ws.send_json({"type": "hello"})
        ws.send_bytes(b"\x01\x02")
        assert wait_for(lambda: h.controllers and h.controllers[0].commands == [{"type": "hello"}])
        assert wait_for(lambda: any(s.audio == [b"\x01\x02"] for s in h.sessions.values()))
    assert h.controllers[0].commands == [{"type": "hello"}]


def test_disconnect_releases_slot(h):
    with h.client.websocket_connect(h.url) as ws:
        ws.send_json({"type": "ping"})
        assert wait_for(lambda: any(s["state"] == "in_call" for s in h.pool.status()["slots"]))
    assert wait_for(lambda: all(s["state"] == "idle" for s in h.pool.status()["slots"]))
    assert h.controllers[0].ended == ["disconnect"]
    assert h.controllers[0].started
    assert sum(s.detached for s in h.sessions.values()) == 1


def test_heartbeat_timeout_frees_slot_and_finalizes(secret):
    h = Harness(secret, heartbeat_s=0.2)
    with h.client.websocket_connect(h.url):
        assert wait_for(lambda: all(s["state"] == "idle" for s in h.pool.status()["slots"]) and h.controllers
                        and h.controllers[0].ended)
        assert h.controllers[0].ended == ["timeout"]
        session = next(s for s in h.sessions.values() if s.commands)
        assert [c["type"] for c in session.commands] == ["stop_listening", "stop_speaking"]
    assert h.controllers[0].ended == ["timeout"]


def test_cross_origin_rejected(h):
    with pytest.raises(WebSocketDisconnect) as exc:
        with h.client.websocket_connect(h.url, headers={"origin": "http://evil.test"}):
            pass
    assert exc.value.code == 1008
    with h.client.websocket_connect(h.url, headers={"origin": "http://allowed.test"}) as ws:
        ws.send_json({"type": "ping"})
