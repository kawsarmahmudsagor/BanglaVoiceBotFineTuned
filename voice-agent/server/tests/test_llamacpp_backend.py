import threading, httpx, openai, pytest
from types import SimpleNamespace as NS
from voicebot.config import Settings
from voicebot.llm.base import GenerationParams, LLMError
from voicebot.llm.llamacpp_backend import LlamaCppBackend

class FakeStream:
    def __init__(self, deltas): self.deltas, self.closed = deltas, False
    def __iter__(self):
        for d in self.deltas: yield NS(choices=[NS(delta=NS(content=d))])
    def close(self): self.closed = True

class FakeClient:
    def __init__(self, deltas=(), error=None):
        self.kwargs, self.stream_obj, self.error = None, FakeStream(list(deltas)), error
        self.chat = NS(completions=NS(create=self.create))
    def create(self, **kw):
        if self.error: raise self.error
        self.kwargs = kw; return self.stream_obj

P = GenerationParams(temperature=0.3, top_p=0.9, max_tokens=64)
MSGS = [{"role": "user", "content": "hi"}]

def backend(client, **env):
    return LlamaCppBackend(Settings.load(env={"LLAMA_AUTOSTART": "false", **env}), client=client,
                           status=lambda u: 200, sleep=lambda s: None)

def test_sends_thinking_off_and_params():
    c = FakeClient(["Hi"]); list(backend(c).stream(MSGS, P, threading.Event()))
    assert c.kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert (c.kwargs["stream"], c.kwargs["temperature"], c.kwargs["top_p"], c.kwargs["max_tokens"]) == (True, 0.3, 0.9, 64)
    assert c.kwargs["messages"] == MSGS

def test_skips_empty_deltas():
    assert list(backend(FakeClient(["Hi", None, "", " there"])).stream(MSGS, P, threading.Event())) == ["Hi", " there"]

def test_records_finish_reason_and_usage_despite_empty_chunks():
    c = FakeClient(["Hi", None, "", " there"])
    orig = c.stream_obj.__class__.__iter__
    def it(self):
        yield from orig(self)
        yield NS(choices=[NS(delta=NS(content=None), finish_reason="length")])
        yield NS(choices=[], usage=NS(completion_tokens=64))
    c.stream_obj.__class__.__iter__ = it
    try:
        b = backend(c); b.start()
        assert list(b.stream(MSGS, P, threading.Event())) == ["Hi", " there"]
    finally:
        c.stream_obj.__class__.__iter__ = orig
    assert c.kwargs["stream_options"] == {"include_usage": True}
    assert (b.last_finish_reason, b.last_usage) == ("length", 64)

def test_stop_event_closes_stream():
    c, ev = FakeClient(["Hi", " more", " text"]), threading.Event(); out = []
    for t in backend(c).stream(MSGS, P, ev): out.append(t); ev.set()
    assert out == ["Hi"] and c.stream_obj.closed

def test_connection_error_becomes_llm_error():   # Review Focus 4
    err = openai.APIConnectionError(request=httpx.Request("POST", "http://127.0.0.1:8081/v1/chat/completions"))
    with pytest.raises(LLMError, match="llama-server"):
        list(backend(FakeClient(error=err)).stream(MSGS, P, threading.Event()))

def test_start_autostart_uses_server_and_close_stops_it():
    calls = []
    class FakeServer:
        def __init__(self, s, model=None): calls.append("init")
        def start(self): calls.append("start")
        def close(self): calls.append("close")
    b = LlamaCppBackend(Settings.load(env={}), client=FakeClient(), server_factory=FakeServer)
    b.start(); b.close()
    assert calls == ["init", "start", "close"]

def test_start_external_waits_for_health():
    seq = [503, 200]
    b = LlamaCppBackend(Settings.load(env={"LLAMA_AUTOSTART": "false"}), client=FakeClient(),
                        server_factory=lambda s: pytest.fail("must not start server"),
                        status=lambda u: seq.pop(0), sleep=lambda s: None)
    b.start(); assert seq == []


# ---------- tool calls (voicebot.shop, spec 2026-12-10) ----------

def _tc(index, id=None, name=None, args=None):
    return NS(index=index, id=id, function=NS(name=name, arguments=args))

class ToolStream(FakeStream):
    def __init__(self, chunks): super().__init__([]); self.chunks = chunks
    def __iter__(self): yield from self.chunks

def test_sends_tools_and_collects_streamed_tool_calls():
    chunks = [NS(choices=[NS(delta=NS(content=None, tool_calls=[_tc(0, "c1", "search_products", '{"que')]))]),
              NS(choices=[NS(delta=NS(content=None, tool_calls=[_tc(0, None, None, 'ry": "শাড়ি"}')]))]),
              NS(choices=[NS(delta=NS(content=None, tool_calls=[_tc(1, "c2", "get_offers", "{}")]))]),
              NS(choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason="tool_calls")])]
    c = FakeClient(); c.stream_obj = ToolStream(chunks)
    b = backend(c); tools = [{"type": "function", "function": {"name": "search_products"}}]
    assert list(b.stream(MSGS, P, threading.Event(), tools=tools)) == []
    assert c.kwargs["tools"] == tools
    assert b.last_tool_calls == [{"id": "c1", "name": "search_products", "arguments": '{"query": "শাড়ি"}'},
                                 {"id": "c2", "name": "get_offers", "arguments": "{}"}]
    assert b.last_finish_reason == "tool_calls"

def test_without_tools_no_tools_key_and_no_calls():
    c = FakeClient(["Hi"]); b = backend(c)
    assert list(b.stream(MSGS, P, threading.Event())) == ["Hi"]
    assert "tools" not in c.kwargs and b.last_tool_calls == []

def test_tool_choice_is_passed():
    c = FakeClient(["ok"]); list(backend(c).stream(MSGS, P, threading.Event(), tools=[{}], tool_choice="none"))
    assert c.kwargs["tool_choice"] == "none"

def test_supports_tools():
    assert backend(FakeClient()).supports_tools is True


def test_usage_fields_keep_what_was_reported():
    from voicebot.llm.llamacpp_backend import usage_fields
    usage = NS(prompt_tokens=100, completion_tokens=5, prompt_tokens_details=NS(cached_tokens=80), cost=0.002)
    assert usage_fields(usage) == {"prompt_tokens": 100, "cached_tokens": 80, "completion_tokens": 5, "cost": 0.002}
    assert usage_fields(None) == {}
