"""Cloud LLM through OpenRouter (catalog engine "openrouter", user request 2026-12-17: GPT-6 Luna in the playground)."""
import threading
from types import SimpleNamespace as NS

import pytest

from voicebot.catalog import Entry
from voicebot.config import Settings
from voicebot.llm.base import GenerationParams, LLMError
from voicebot.llm.llamacpp_backend import OPENROUTER_URL, REASONING_BUDGET, LlamaCppBackend


def entry(slug, engine, model):
    return Entry(slug=slug, kind="llm", role=None, engine=engine, model=model,
                 device="cuda" if engine == "llamacpp" else "cpu", family="x", label=slug.upper())


LUNA = entry("gpt-6-luna", "openrouter", "openai/gpt-6-luna")
GEMMA = entry("gemma-4-e4b", "llamacpp", "unsloth/gemma-4-E4B-it-GGUF:Q4_K_M")
P = GenerationParams(temperature=0.7, top_p=0.8, max_tokens=256)
MSGS = [{"role": "user", "content": "hi"}]


class FakeStream:
    def __init__(self, deltas): self.deltas = deltas
    def __iter__(self):
        for d in self.deltas: yield NS(choices=[NS(delta=NS(content=d))])
    def close(self): pass


class FakeClient:
    def __init__(self, deltas=("Hi",)):
        self.kwargs, self.deltas = None, list(deltas)
        self.chat = NS(completions=NS(create=self.create))
    def create(self, **kw):
        self.kwargs = kw
        return FakeStream(self.deltas)


class Servers:
    def __init__(self): self.calls = []
    def __call__(self, settings, model=None):
        calls, slug = self.calls, model.slug
        class S:
            def start(self): calls.append(("start", slug))
            def close(self): calls.append(("close", slug))
        return S()


def make(e=LUNA, key="sk-test", **env):
    env = {"OPENROUTER_API_KEY": key, **env} if key else env
    sv = Servers()
    b = LlamaCppBackend(Settings.load(env=env), entry=e, client=FakeClient(), server_factory=sv)
    return b, sv


def cloud_client(b):
    b._cloud_client = FakeClient()
    return b._cloud_client


def test_cloud_entry_starts_without_llama_server():
    b, sv = make()
    b.start()
    assert sv.calls == [] and b.cloud and b.supports_reasoning and b.supports_tools and b.model_label == "GPT-6-LUNA"
    assert str(b._cloud_client.base_url).rstrip("/") == OPENROUTER_URL


def test_cloud_stream_sends_model_and_reasoning_off_by_default():
    b, _ = make(); b.start(); c = cloud_client(b)
    assert list(b.stream(MSGS, P, threading.Event())) == ["Hi"]
    assert c.kwargs["model"] == "openai/gpt-6-luna" and c.kwargs["max_tokens"] == 256
    assert c.kwargs["extra_body"] == {"reasoning": {"effort": "none", "exclude": True},
                                      "provider": {"sort": "throughput"}}


GPT_OSS = Entry(slug="gpt-oss-120b", kind="llm", role=None, engine="openrouter", model="openai/gpt-oss-120b",
                device="cpu", family="openai", reasoning_required=True)


def test_reasoning_required_model_gets_minimal_instead_of_none():
    # OpenRouter 400 for gpt-oss-120b with effort "none": "Reasoning is mandatory for this endpoint and cannot be
    # disabled" (VM 2026-12-22): every turn failed and the agent only apologised.
    b, _ = make(e=GPT_OSS); b.start(); c = cloud_client(b)
    assert b.reasoning == "off"
    list(b.stream(MSGS, P, threading.Event()))
    assert c.kwargs["extra_body"]["reasoning"] == {"effort": "minimal", "exclude": True}
    assert c.kwargs["max_tokens"] == 256 + REASONING_BUDGET["low"]


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_reasoning_required_model_keeps_a_chosen_effort(effort):
    b, _ = make(e=GPT_OSS); b.start(); c = cloud_client(b)
    b.reasoning = effort
    list(b.stream(MSGS, P, threading.Event()))
    assert c.kwargs["extra_body"]["reasoning"] == {"effort": effort, "exclude": True}
    assert c.kwargs["max_tokens"] == 256 + REASONING_BUDGET[effort]


def test_reasoning_required_after_a_switch():
    b, _ = make(); b.start()
    b.switch(GPT_OSS); c = cloud_client(b)
    list(b.stream(MSGS, P, threading.Event()))
    assert c.kwargs["extra_body"]["reasoning"]["effort"] == "minimal"
    b.switch(LUNA); c = cloud_client(b)
    list(b.stream(MSGS, P, threading.Event()))
    assert c.kwargs["extra_body"]["reasoning"]["effort"] == "none"


def test_cloud_body_has_provider_sort():
    b, _ = make(); b.start(); c = cloud_client(b)
    list(b.stream(MSGS, P, threading.Event()))
    assert c.kwargs["extra_body"]["provider"] == {"sort": "throughput"}
    b, _ = make(OPENROUTER_PROVIDER_SORT="latency"); b.start(); c = cloud_client(b)
    list(b.stream(MSGS, P, threading.Event()))
    assert c.kwargs["extra_body"]["provider"] == {"sort": "latency"}


def test_provider_sort_empty_omits_field():
    b, _ = make(OPENROUTER_PROVIDER_SORT="off"); b.start(); c = cloud_client(b)
    list(b.stream(MSGS, P, threading.Event()))
    assert "provider" not in c.kwargs["extra_body"]


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_reasoning_effort_adds_its_token_budget(effort):
    b, _ = make(); b.start(); c = cloud_client(b)
    b.reasoning = effort
    list(b.stream(MSGS, P, threading.Event()))
    assert c.kwargs["extra_body"]["reasoning"] == {"effort": effort, "exclude": True}
    assert c.kwargs["max_tokens"] == 256 + REASONING_BUDGET[effort]


def test_llm_reasoning_setting_is_the_start_value():
    b, _ = make(LLM_REASONING="medium")
    assert b.reasoning == "medium"


def test_missing_key_fails_with_a_clear_message():
    b, _ = make(key="")
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        b.start()


def test_switch_local_to_cloud_stops_llama_server_and_back():
    b, sv = make(e=GEMMA); b.start()
    assert not b.supports_reasoning
    b.switch(LUNA)
    assert sv.calls == [("start", "gemma-4-e4b"), ("close", "gemma-4-e4b")] and b.cloud
    c = cloud_client(b)
    list(b.stream(MSGS, P, threading.Event()))
    assert c.kwargs["model"] == "openai/gpt-6-luna"
    b.switch(GEMMA)
    assert sv.calls[-1] == ("start", "gemma-4-e4b") and not b.cloud
    local = b._client
    list(b.stream(MSGS, P, threading.Event()))
    assert local.kwargs["model"] == "local"
    assert local.kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_switch_to_cloud_without_key_restarts_previous_model():
    b, sv = make(e=GEMMA, key=""); b.start()
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        b.switch(LUNA)
    assert sv.calls[-1] == ("start", "gemma-4-e4b") and b.entry is GEMMA


def test_provider_order_of_the_entry_replaces_the_sort():
    import dataclasses
    b, _ = make(dataclasses.replace(LUNA, options={"provider_order": ["openai"]})); b.start(); c = cloud_client(b)
    list(b.stream(MSGS, P, threading.Event()))
    assert c.kwargs["extra_body"]["provider"] == {"order": ["openai"], "allow_fallbacks": True}


def test_the_catalog_pins_luna_to_its_fastest_host():
    from voicebot.catalog import load_catalog
    from voicebot.web import CATALOG
    luna = next(e for e in load_catalog(CATALOG) if e.slug == "gpt-6-luna")
    assert luna.options["provider_order"] == ["openai"]


def test_cloud_connection_outlives_the_pause_between_turns_and_a_stall_fails():
    b, _ = make(); b.start()
    pool = b._cloud_client._client._transport._pool
    assert pool._keepalive_expiry >= 120
    assert b._cloud_client.timeout.read <= 30 and b._cloud_client.max_retries == 1


def test_warm_sends_the_prompt_and_tools_and_swallows_errors():
    b, _ = make(); b.start(); c = cloud_client(b)
    b.warm(MSGS, [{"type": "function"}])
    assert c.kwargs["messages"] == MSGS and c.kwargs["tools"] and c.kwargs["max_tokens"] <= 16
    assert c.kwargs["extra_body"]["provider"] == {"sort": "throughput"}
    import httpx
    def boom(**kw): raise httpx.ConnectError("down")
    c.chat.completions.create = boom
    b.warm(MSGS)


def test_a_hedged_stream_still_collects_text_and_tool_calls():
    b, _ = make(LLM_HEDGE_MS="1300"); b.start(); cloud_client(b)
    assert list(b.stream(MSGS, P, threading.Event())) == ["Hi"]
    call = NS(index=0, id="c1", function=NS(name="end_call", arguments="{}"))
    b._cloud_client.chat.completions.create = lambda **kw: _ToolStream([NS(choices=[NS(delta=NS(content=None, tool_calls=[call]))])])
    assert list(b.stream(MSGS, P, threading.Event())) == []
    assert b.last_tool_calls == [{"id": "c1", "name": "end_call", "arguments": "{}"}]


class _ToolStream(list):
    def close(self): pass
