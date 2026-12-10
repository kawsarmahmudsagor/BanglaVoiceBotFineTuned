"""Streams chat completions from llama-server's OpenAI-compatible API. See spec §4.2."""
from __future__ import annotations

import logging
import threading
import time
from typing import Iterator

import httpx
import openai

from voicebot.config import Settings
from voicebot.llm.base import GenerationParams, LLMError
from voicebot.llm.llama_server import LlamaServer, http_status, wait_for_health

log = logging.getLogger(__name__)
THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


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

    def _label(self, entry) -> str:
        return self.settings.llama_hf_repo if entry is None else (entry.label or entry.slug)

    @property
    def switchable(self) -> bool:
        """The app starts llama-server itself, so it can restart it with another catalog model."""
        return self.settings.llama_autostart and self.entry is not None

    def _start_server(self, entry) -> None:
        server = self._server_factory(self.settings, model=entry)
        server.start()
        if self._closed:   # the session closed while the model loaded: do not leave llama-server running
            server.close()
            raise LLMError("the LLM backend was closed while the model loaded")
        self._server = server
        self.entry, self.model_label = entry, self._label(entry)

    def start(self) -> None:
        s = self.settings
        if s.llama_autostart:
            self._start_server(self.entry)
        else:
            wait_for_health(self.base_url, s.llama_start_timeout, status=self._status,
                            sleep=self._sleep, clock=self._clock)
        if self._client is None:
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
        if self._client is None:
            raise LLMError("llama-server backend used before start()")
        self.last_finish_reason = self.last_usage = None
        self.last_tool_calls = []
        calls: dict[int, dict] = {}
        extra = {}
        if tools:
            extra["tools"] = tools
            if tool_choice:
                extra["tool_choice"] = tool_choice
        try:
            response = self._client.chat.completions.create(
                model="local", messages=messages, stream=True, temperature=params.temperature,
                top_p=params.top_p, max_tokens=params.max_tokens, extra_body=THINKING_OFF,
                stream_options={"include_usage": True}, **extra)
            try:
                for chunk in response:
                    if stop_event.is_set():
                        return
                    usage = getattr(chunk, "usage", None)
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
            raise LLMError(f"llama-server at {self.base_url} failed: {e}") from e

    def close(self) -> None:
        self._closed = True
        self._stop_server()

    def _stop_server(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
