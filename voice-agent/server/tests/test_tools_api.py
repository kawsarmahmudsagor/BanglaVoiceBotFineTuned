"""ToolExecutor protocol: any tool set the session can drive, plus the UI-event hook (bind_emit)."""
from voicebot.shop.mock_shop import MockShop
from voicebot.shop.tools_v1 import TOOLS
from voicebot.tools_api import ToolExecutor

from test_session import (ToolBackend, _idle, audio, backend, conv, events, make, recorder, sink, stream,  # noqa: F401
                          timer)

PING = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]


class FakeExecutor:
    def __init__(self):
        self.emit, self.bound = None, []

    def schemas(self):
        return PING

    def call(self, name, args):
        return {"ok": True}

    def bind_emit(self, emit):
        self.emit = emit
        self.bound.append(emit)


def test_session_uses_executor_schemas(make, events):
    s = make(shop=FakeExecutor(), tools_enabled=True)
    s.backend = b = ToolBackend([["জি।"]])
    s.handle({"type": "send_text", "text": "হাই"}); _idle(events)
    assert b.tool_kw == [PING]


def test_bind_emit_on_attach_and_detach(make, events):
    ex = FakeExecutor()
    s = make(shop=ex)   # make() attaches the session
    assert ex.emit is not None
    ex.emit({"type": "shortlist", "items": []})
    assert {"type": "shortlist", "items": []} in events
    s.detach()
    assert ex.bound[-1] is None


def test_executor_without_bind_emit_is_fine(make):
    class Plain:
        def schemas(self): return PING
        def call(self, name, args): return {}
    s = make(shop=Plain()); s.detach()


def test_mock_shop_schemas_is_tools_v1():
    shop = MockShop.load()
    assert shop.schemas() is TOOLS
    assert isinstance(shop, ToolExecutor)
