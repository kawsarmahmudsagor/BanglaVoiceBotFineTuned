import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from jose import jwt
from starlette.websockets import WebSocketDisconnect

from revoice import app as app_module
from revoice.app import BUSY_TEXT, UNAVAILABLE_TEXT, CloseCall, _same_origin, create_app
from revoice.config import VoiceConfig
from revoice.slots import SlotPool
from fakes import FakeController, FakeSession


def make_ticket(secret: str) -> str:
    claims = {"aud": "voice", "channel": "inbound", "visitor_id": str(uuid.uuid4()), "jti": uuid.uuid4().hex,
              "exp": datetime.now(timezone.utc) + timedelta(minutes=5)}
    return jwt.encode(claims, secret, algorithm="HS256")


OPEN: list[TestClient] = []


@pytest.fixture(autouse=True)
def _close_clients():
    yield
    while OPEN:
        OPEN.pop().__exit__(None, None, None)


class Harness:
    def __init__(self, secret: str, size: int = 3, heartbeat_s: float = 30, **controller_kwargs) -> None:
        self.sessions: dict[int, FakeSession] = {}
        self.controllers: list[FakeController] = []

        def build(slot_id: int, version: int) -> FakeSession:
            self.sessions[slot_id] = FakeSession()
            return self.sessions[slot_id]

        def factory(slot, ticket, emit) -> FakeController:
            controller = FakeController(emit=emit, **controller_kwargs)
            self.controllers.append(controller)
            return controller

        self.pool = SlotPool(build, size)
        config = VoiceConfig(internal_token="t", jwt_secret=secret, heartbeat_s=heartbeat_s)
        self.client = TestClient(create_app(config, self.pool, factory, allowed_origins=["http://allowed.test"]))
        self.secret = secret
        # A persistent portal keeps the event loop alive after a socket closes, so the shielded cleanup can finish.
        self.client.__enter__()
        OPEN.append(self.client)

    @property
    def url(self) -> str:
        """A fresh ticket each time: a ticket opens one call."""
        return "/ws?ticket=" + make_ticket(self.secret)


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


def test_a_call_during_a_model_change_waits_for_its_slot(secret):
    h = Harness(secret, size=1)
    slot = h.pool.slots[0]
    assert h.pool.reserve(slot)                       # the applier loads a new voice
    with h.client.websocket_connect(h.url) as ws:
        assert ws.receive_json() == {"type": "preparing"}
        ws.send_json({"type": "ping"})
        ws.send_json({"type": "start_listening"})     # sent before the call is up: not lost
        ws.send_bytes(b"\x01\x02")
        time.sleep(0.6)
        assert h.controllers == []
        h.pool.install(slot, h.sessions[0], 2)
        assert wait_for(lambda: h.controllers and h.controllers[0].commands == [{"type": "start_listening"}])
        ws.send_json({"type": "hello"})
        assert wait_for(lambda: h.controllers[0].commands[-1] == {"type": "hello"})
        assert h.sessions[0].audio == []
    assert wait_for(lambda: h.pool.status()["slots"][0]["state"] == "idle")


def test_a_caller_who_leaves_while_the_models_load_takes_no_slot(secret):
    h = Harness(secret, size=1)
    slot = h.pool.slots[0]
    h.pool.reserve(slot)
    with h.client.websocket_connect(h.url) as ws:
        assert ws.receive_json() == {"type": "preparing"}
    time.sleep(0.6)
    h.pool.install(slot, h.sessions[0], 2)
    time.sleep(0.6)
    assert h.controllers == [] and h.pool.status()["slots"][0]["state"] == "idle"


@pytest.mark.parametrize("state", ["loading", "failed"])
def test_no_slot_without_another_call_does_not_claim_one(secret, monkeypatch, state):
    monkeypatch.setattr(app_module, "LOAD_WAIT_S", 0.3)
    h = Harness(secret, size=1)
    h.pool.slots[0].state = state
    with h.client.websocket_connect(h.url) as ws:
        if state == "loading":
            assert ws.receive_json() == {"type": "preparing"}
        assert ws.receive_json() == {"type": "error", "code": "busy", "message": UNAVAILABLE_TEXT}
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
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
        assert wait_for(lambda: h.controllers and h.controllers[0].started)
        ws.send_json({"type": "ping"})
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


def test_slow_command_does_not_block_other_calls(secret):
    h = Harness(secret, command_delay=1.0)
    with h.client.websocket_connect(h.url) as a, h.client.websocket_connect(h.url) as b:
        a.send_json({"type": "hello"})
        t0 = time.time()
        b.send_json({"type": "update_settings"})
        assert b.receive_json()["code"] == "forbidden"
        assert time.time() - t0 < 0.5


def test_commands_for_one_call_keep_order(secret):
    h = Harness(secret, command_delay=0.02)
    with h.client.websocket_connect(h.url) as ws:
        for i in range(5):
            ws.send_json({"type": "c", "i": i})
        assert wait_for(lambda: len(h.controllers[0].commands) == 5)
    assert [c["i"] for c in h.controllers[0].commands] == [0, 1, 2, 3, 4]


def test_on_command_exception_keeps_socket_open(secret, caplog):
    h = Harness(secret, fail_on="bad")
    with h.client.websocket_connect(h.url) as ws:
        ws.send_json({"type": "bad"})
        ws.send_json({"type": "good"})
        assert wait_for(lambda: len(h.controllers[0].commands) == 2)
        ws.send_json({"type": "update_settings"})
        assert ws.receive_json()["code"] == "forbidden"
    # The log line and the call's end both come from the server side, which may finish after the client closed.
    assert wait_for(lambda: any("on_command failed" in r.message for r in caplog.records))
    assert wait_for(lambda: h.controllers[0].ended == ["disconnect"])


def test_start_timeout_releases_slot(secret):
    h = Harness(secret, heartbeat_s=0.2, start_delay=0.6)
    with h.client.websocket_connect(h.url) as ws:
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1011
    assert wait_for(lambda: all(s["state"] == "idle" for s in h.pool.status()["slots"]))
    assert h.controllers[0].ended == ["start_timeout"]


def test_controller_close_request_closes_with_its_code(h):
    with h.client.websocket_connect(h.url) as ws:
        ws.send_json({"type": "say", "text": "bye"})
        assert ws.receive_json() == {"type": "said", "text": "bye"}     # sent before the close
        ws.send_json({"type": "close_me"})
        assert ws.receive_json() == {"type": "goodbye"}
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1000
    assert wait_for(lambda: all(s["state"] == "idle" for s in h.pool.status()["slots"]))
    assert h.controllers[0].ended == ["end_call"]


def test_close_request_during_start_closes(secret):
    h = Harness(secret, close_on_start=CloseCall(4400, "bad_call"))
    with h.client.websocket_connect(h.url) as ws:
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 4400
    assert wait_for(lambda: all(s["state"] == "idle" for s in h.pool.status()["slots"]))
    assert h.controllers[0].ended == ["bad_call"]


def test_a_ticket_opens_one_call(h):
    url = h.url
    with h.client.websocket_connect(url) as ws:
        ws.send_json({"type": "ping"})
        assert wait_for(lambda: h.controllers and h.controllers[0].started)
    with h.client.websocket_connect(url) as again:
        with pytest.raises(WebSocketDisconnect) as exc:
            again.receive_json()
        assert exc.value.code == 4401
    assert len(h.controllers) == 1


def test_same_origin_trusts_the_forwarded_host_only_from_loopback():
    lan = "http://192.168.1.20:3000"
    # Through the Next.js proxy: the peer is loopback and X-Forwarded-Host names the page's host.
    assert _same_origin(lan, "127.0.0.1:8030", [], peer="127.0.0.1", forwarded_host="192.168.1.20:3000")
    assert _same_origin(lan, "127.0.0.1:8030", [], peer="::1", forwarded_host="192.168.1.20:3000, proxy:80")
    # Another page's host, or a header from a peer that is not the local proxy: refused.
    assert not _same_origin(lan, "127.0.0.1:8030", [], peer="127.0.0.1", forwarded_host="evil.test")
    assert not _same_origin(lan, "127.0.0.1:8030", [], peer="192.168.1.50", forwarded_host="192.168.1.20:3000")
    assert not _same_origin(lan, "127.0.0.1:8030", [], peer="127.0.0.1")
    # BACKEND_CORS_ORIGINS and the service's own host still work, and a non-browser client has no Origin.
    assert _same_origin(lan, "127.0.0.1:8030", [lan])
    assert _same_origin("http://127.0.0.1:8030", "127.0.0.1:8030", [])
    assert _same_origin(None, "127.0.0.1:8030", [])


def test_forwarded_host_from_a_remote_peer_is_rejected(h):
    # The test client's peer is "testclient", not loopback: its X-Forwarded-Host is not trusted.
    with pytest.raises(WebSocketDisconnect) as exc:
        with h.client.websocket_connect(h.url, headers={"origin": "http://lan.test:3000",
                                                        "x-forwarded-host": "lan.test:3000"}):
            pass
    assert exc.value.code == 1008
