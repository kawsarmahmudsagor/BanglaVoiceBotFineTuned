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


def test_set_tools_swaps_the_executor_and_its_emit(make, events):
    old, new = FakeExecutor(), FakeExecutor()
    s = make(shop=old)
    s.set_tools(new)
    assert s.shop is new and s.tools_enabled
    assert old.bound[-1] is None and new.emit is not None
    s.backend = b = ToolBackend([["জি।"]])
    s.handle({"type": "send_text", "text": "হাই"}); _idle(events)
    assert b.tool_kw == [PING]
    s.set_tools(None)
    assert s.shop is None and not s.tools_enabled
    assert new.bound[-1] is None


def test_set_tools_while_detached_binds_nothing(make):
    s = make()
    s.detach()
    ex = FakeExecutor()
    s.set_tools(ex)
    assert ex.bound == [] and s.tools_enabled


def test_set_system_prompt(make):
    s = make()
    s.set_system_prompt("নতুন প্রম্পট")
    assert s.conversation.system_prompt == "নতুন প্রম্পট"
    assert s.conversation.messages("হাই")[0] == {"role": "system", "content": "নতুন প্রম্পট"}


def test_mock_shop_schemas_is_tools_v1():
    shop = MockShop.load()
    assert shop.schemas() is TOOLS
    assert isinstance(shop, ToolExecutor)
