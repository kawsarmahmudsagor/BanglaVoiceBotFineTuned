"""Streams chat completions from llama-server's OpenAI-compatible API (spec §4.2), or from OpenRouter for a catalog llm
entry with engine = "openrouter" (a cloud model: no llama-server, no GPU; needs OPENROUTER_API_KEY)."""
from __future__ import annotations

import logging
import threading
import time
from typing import Iterator

import httpx
import openai

from voicebot.config import Settings
from voicebot.llm.base import GenerationParams, LLMError
from voicebot.llm.hedge import hedged
from voicebot.llm.llama_server import LlamaServer, http_status, wait_for_health

log = logging.getLogger(__name__)
THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}
OPENROUTER_URL = "https://openrouter.ai/api/v1"
REASONING = ("off", "low", "medium", "high")   # the UI's choices; only cloud entries use them
# OpenRouter connection: kept open between turns (httpx drops an idle one after 5 s, so every turn paid a new TLS
# handshake), and a provider that stalls fails the request (and the turn's retry asks again) instead of hanging the call.
KEEPALIVE_S = 300.0
CLOUD_TIMEOUT = httpx.Timeout(20.0, connect=5.0)
# Reasoning tokens count against max_tokens, so a reasoning turn gets this many on top of the reply's own budget.
REASONING_BUDGET = {"off": 0, "low": 2048, "medium": 4096, "high": 8192}


def usage_fields(usage) -> dict:
    """What a call used, for the logs: tokens and, from OpenRouter, the cost in USD. Fields it did not report are left
    out."""
    prompt, completion = (getattr(usage, f"{part}_tokens_details", None) for part in ("prompt", "completion"))
    found = {"prompt_tokens": getattr(usage, "prompt_tokens", None),
             "cached_tokens": getattr(prompt, "cached_tokens", None),
             "completion_tokens": getattr(usage, "completion_tokens", None),
             "reasoning_tokens": getattr(completion, "reasoning_tokens", None),
             "cost": getattr(usage, "cost", None)}
    return {k: v for k, v in found.items() if isinstance(v, (int, float))}


def is_cloud(entry) -> bool:
    return entry is not None and getattr(entry, "engine", None) == "openrouter"


class LlamaCppBackend:
    name = "llamacpp"
    supports_tools = True   # llama-server --jinja parses the model's tool calls into OpenAI tool_calls

    def __init__(self, settings: Settings, entry=None, *, client=None, server_factory=LlamaServer, status=http_status,
                 sleep=time.sleep, clock=time.monotonic) -> None:
        self.settings = settings
        self.entry = entry  # the catalog llm Entry being served; None: LLAMA_HF_REPO without a catalog
        self.model_label = self._label(entry)
        self.base_url = settings.llama_base_url
        self._client = client
        self._server_factory = server_factory
        self._status, self._sleep, self._clock = status, sleep, clock
        self._server = None
        self._closed = False  # close() was called: no server may start after it
        self._lost = False  # a switch failed and the previous model could not be restarted either
        self.last_finish_reason: str | None = None  # of the last stream(): "length" = hit max_tokens
        self.last_usage: int | None = None          # its completion_tokens (stream_options include_usage)
        self.last_tool_calls: list[dict] = []      # of the last stream(): [{"id", "name", "arguments" (JSON text)}]
        self.last_call: dict = {}                  # of the last stream(): model, provider, usage_fields(), asked_twice
        self.reasoning = settings.llm_reasoning if settings.llm_reasoning in REASONING else "off"
        self._cloud_client = None   # OpenRouter client, made when a cloud entry is first used

    def _label(self, entry) -> str:
        return self.settings.llama_hf_repo if entry is None else (entry.label or entry.slug)

    @property
    def cloud(self) -> bool:
        """The current model is an OpenRouter model (no llama-server)."""
        return is_cloud(self.entry)

    @property
    def supports_reasoning(self) -> bool:
        """The UI shows the reasoning choice (off/low/medium/high) only for cloud models."""
        return self.cloud

    def _provider(self) -> dict:
        """OpenRouter's provider choice: the model's measured fastest host first with the others as fallbacks (catalog
        options.provider_order), else OPENROUTER_PROVIDER_SORT."""
        order = (getattr(self.entry, "options", None) or {}).get("provider_order")
        if order:
            return {"provider": {"order": list(order), "allow_fallbacks": True}}
        sort = self.settings.openrouter_provider_sort
        return {"provider": {"sort": sort}} if sort else {}

    def _use_cloud(self, entry) -> None:
        if not self.settings.openrouter_api_key:
            raise LLMError(f"{entry.slug} runs on OpenRouter: set OPENROUTER_API_KEY in .env")
        if self._cloud_client is None:
            self._cloud_client = openai.OpenAI(
                base_url=OPENROUTER_URL, api_key=self.settings.openrouter_api_key, timeout=CLOUD_TIMEOUT,
                max_retries=1,
                http_client=openai.DefaultHttpxClient(limits=httpx.Limits(keepalive_expiry=KEEPALIVE_S)))
        self.entry, self.model_label = entry, self._label(entry)

    @property
    def switchable(self) -> bool:
        """The app starts llama-server itself, so it can restart it with another catalog model."""
        return self.settings.llama_autostart and self.entry is not None

    def _start_server(self, entry) -> None:
        if is_cloud(entry):
            self._use_cloud(entry)
            return
        server = self._server_factory(self.settings, model=entry)
        server.start()
        if self._closed:   # the session closed while the model loaded: do not leave llama-server running
            server.close()
            raise LLMError("the LLM backend was closed while the model loaded")
        self._server = server
        self.entry, self.model_label = entry, self._label(entry)

    def start(self) -> None:
        s = self.settings
        if self.cloud:
            self._use_cloud(self.entry)
        elif s.llama_autostart:
            self._start_server(self.entry)
        else:
            wait_for_health(self.base_url, s.llama_start_timeout, status=self._status,
                            sleep=self._sleep, clock=self._clock)
        if self._client is None and not self.cloud:
            self._client = openai.OpenAI(base_url=f"{self.base_url}/v1", api_key="local")

    def switch(self, entry) -> None:
        """Restart llama-server with entry (spec 2026-12-09 §5). On failure the previous model is started again and
        LLMError is raised; if that fails too, no server runs and every turn fails until a switch succeeds."""
        if not self.settings.llama_autostart:
            raise LLMError("LLM switching needs LLAMA_AUTOSTART=true (the app must start llama-server itself)")
        prev = self.entry
        self._stop_server()
        try:
            self._start_server(entry)
            if not self.cloud and self._client is None:
                self._client = openai.OpenAI(base_url=f"{self.base_url}/v1", api_key="local")
        except Exception as e:
            log.warning("starting LLM %s failed: %s", entry.slug, e)
            if prev is None or self._closed:
                raise LLMError(str(e)) from e
            try:
                self._start_server(prev)
            except Exception as e2:
                self._lost = True
                raise LLMError(f"{e}\nrestarting {prev.slug} also failed: {e2}") from e2
            raise LLMError(str(e)) from e
        self._lost = False

    def stream(self, messages: list[dict], params: GenerationParams,
               stop_event: threading.Event, *, tools: list[dict] | None = None,
               tool_choice: str | None = None) -> Iterator[str]:
        """Yields the reply text. With tools, the model may answer with tool calls instead: they are collected in
        last_tool_calls (finish_reason "tool_calls") for the caller to run (voicebot.tool_loop)."""
        if self._lost:
            raise LLMError("no LLM is loaded: the last model switch failed; pick a model again")
        cloud = self.cloud
        client = self._cloud_client if cloud else self._client
        if client is None:
            raise LLMError("llama-server backend used before start()")
        self.last_finish_reason = self.last_usage = None
        self.last_tool_calls = []
        call_info = self.last_call = {}
        calls: dict[int, dict] = {}
        extra = {}
        if tools:
            extra["tools"] = tools
            if tool_choice:
                extra["tool_choice"] = tool_choice
        if cloud:
            effort = self.reasoning if self.reasoning in REASONING else "off"
            # "none" turns reasoning off on OpenRouter; the reasoning text itself is not requested (not spoken).
            # A model that cannot turn it off (catalog reasoning_required) gets "minimal", with low's token budget.
            sent = effort
            if effort == "off" and getattr(self.entry, "reasoning_required", False):
                effort, sent = "low", "minimal"
            body = {"reasoning": {"effort": "none" if sent == "off" else sent, "exclude": True}}
            body.update(self._provider())
            model, max_tokens = self.entry.model, params.max_tokens + REASONING_BUDGET[effort]
        else:
            body, model, max_tokens = THINKING_OFF, "local", params.max_tokens
        call_info["model"] = model if cloud else self.model_label
        try:
            def open_stream():
                return client.chat.completions.create(
                    model=model, messages=messages, stream=True, temperature=params.temperature,
                    top_p=params.top_p, max_tokens=max_tokens, extra_body=body,
                    stream_options={"include_usage": True}, **extra)

            hedge_ms = self.settings.llm_hedge_ms if cloud else 0
            response = (hedged(open_stream, hedge_ms / 1000, stop_event, lambda: call_info.update(asked_twice=True))
                        if hedge_ms > 0 else open_stream())
            try:
                for chunk in response:
                    if stop_event.is_set():
                        return
                    if isinstance(provider := getattr(chunk, "provider", None), str):
                        call_info["provider"] = provider
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        call_info.update(usage_fields(usage))
                    if usage is not None and getattr(usage, "completion_tokens", None) is not None:
                        self.last_usage = usage.completion_tokens
                    if not chunk.choices:
                        continue
                    self.last_finish_reason = getattr(chunk.choices[0], "finish_reason", None) or self.last_finish_reason
                    for tc in getattr(chunk.choices[0].delta, "tool_calls", None) or []:
                        call = calls.setdefault(getattr(tc, "index", 0) or 0, {"id": None, "name": "", "arguments": ""})
                        fn = getattr(tc, "function", None)
                        call["id"] = getattr(tc, "id", None) or call["id"]
                        if fn is not None:
                            call["name"] += getattr(fn, "name", None) or ""
                            call["arguments"] += getattr(fn, "arguments", None) or ""
                    text = chunk.choices[0].delta.content
                    if text:
                        yield text
                        if stop_event.is_set():
                            return
            finally:
                response.close()
                self.last_tool_calls = [calls[i] for i in sorted(calls)]
        except (openai.APIError, httpx.HTTPError) as e:
            where = f"OpenRouter ({self.entry.model})" if cloud else f"llama-server at {self.base_url}"
            raise LLMError(f"{where} failed: {e}") from e

    def warm(self, messages: list[dict], tools: list[dict] | None = None) -> dict | None:
        """Sends the call's prompt ahead of its first turn (OpenRouter only), so the provider has it cached and the
        connection is open: an uncached first turn took up to 6 s to its first token. Returns what it
        used (for the logs), None when nothing was sent. Never raises."""
        client = self._cloud_client if self.cloud else None
        if client is None:
            return None
        started = self._clock()
        body = {"reasoning": {"effort": "minimal" if getattr(self.entry, "reasoning_required", False) else "none",
                              "exclude": True}}
        body.update(self._provider())
        try:
            done = client.chat.completions.create(model=self.entry.model, messages=messages, max_tokens=16,
                                                  extra_body=body, **({"tools": tools, "tool_choice": "none"} if tools else {}))
        except (openai.APIError, httpx.HTTPError) as e:
            log.warning("warming the LLM's prompt cache failed: %s", e)
            return {"model": self.entry.model, "error": type(e).__name__}
        provider = getattr(done, "provider", None)
        return {"model": self.entry.model, "ms": round((self._clock() - started) * 1000),
                **({"provider": provider} if isinstance(provider, str) else {}),
                **usage_fields(getattr(done, "usage", None))}

    def close(self) -> None:
        self._closed = True
        self._stop_server()

    def _stop_server(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
