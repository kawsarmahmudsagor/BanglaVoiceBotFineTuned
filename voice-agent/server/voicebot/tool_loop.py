"""One reply with tool calls (spec 2026-12-10 voice-agent tools): stream from the LLM with the trained tool set;
when the model calls tools, run them on the executor, add the call and the results to the messages and ask again, up to
MAX_ROUNDS times. Only text is yielded (it is what TTS speaks); the steps are kept for the chat history, as in
training (assistant tool_calls, then one role "tool" message per call, then the next step)."""
from __future__ import annotations

import json
import threading
import time
from typing import Callable, Iterator

from voicebot.llm.base import GenerationParams

MAX_ROUNDS = 4   # tool rounds per reply; the round after the last one must answer in text (tool_choice "none")


class ToolTurn:
    def __init__(self, backend, executor, tools: list[dict], *, on_call: Callable[[dict], None] | None = None,
                 on_tools: Callable[[list[str]], None] | None = None,
                 on_llm: Callable[[dict], None] | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.backend, self.executor, self.tools = backend, executor, tools
        self.on_call, self.on_tools, self._clock = on_call, on_tools, clock   # on_tools: the names a round is about to run
        self.on_llm = on_llm
        self.steps: list[dict] = []   # messages this reply added before its text: assistant tool_calls + tool results
        self.calls: list[dict] = []   # {"name", "arguments" (dict, or the raw text when not JSON), "result", "ms"}
        self.llm_calls: list[dict] = []   # one per LLM request: {"ms", "first_text_ms", "tools" it asked for, + backend.last_call}

    def stream(self, messages: list[dict], params: GenerationParams, stop_event: threading.Event) -> Iterator[str]:
        msgs = list(messages)
        said, gap = "", False
        for round_no in range(MAX_ROUNDS + 1):
            last = round_no == MAX_ROUNDS
            for chunk in self._ask(msgs, params, stop_event, "none" if last else None):
                if gap and chunk[:1].strip():   # text before the tools and after them: two sentences, not one word
                    chunk = " " + chunk
                gap = False
                said = chunk[-1:] or said
                yield chunk
            gap = bool(said.strip())
            calls = [] if last else list(getattr(self.backend, "last_tool_calls", None) or [])
            if not calls or stop_event.is_set():
                return
            n0 = len(self.calls)
            tool_calls = [{"id": c.get("id") or f"call_{n0 + i + 1}", "type": "function",
                           "function": {"name": c.get("name") or "", "arguments": c.get("arguments") or "{}"}}
                          for i, c in enumerate(calls)]
            step = [{"role": "assistant", "content": None, "tool_calls": tool_calls}]
            if self.on_tools is not None:
                self.on_tools([tc["function"]["name"] for tc in tool_calls])
            for tc in tool_calls:
                name, raw = tc["function"]["name"], tc["function"]["arguments"]
                start = self._clock()
                try:
                    args = json.loads(raw)
                    result = self.executor.call(name, args)
                except json.JSONDecodeError as e:
                    args, result = raw, {"error": f"arguments are not valid JSON: {e}"}
                record = {"name": name, "arguments": args, "result": result,
                          "ms": int(round((self._clock() - start) * 1000))}
                self.calls.append(record)
                if self.on_call is not None:
                    self.on_call(record)
                step.append({"role": "tool", "tool_call_id": tc["id"], "name": name,
                             "content": json.dumps(result, ensure_ascii=False)})
            msgs.extend(step)
            self.steps.extend(step)
            ends = getattr(self.executor, "ends_reply", None)
            if callable(ends) and ends([tc["function"]["name"] for tc in tool_calls]):
                return   # nothing left to say after these tools (a hang-up): no further LLM round

    def _ask(self, msgs: list[dict], params: GenerationParams, stop_event: threading.Event,
             tool_choice: str | None) -> Iterator[str]:
        """One LLM request, noted in llm_calls when it ends (also when it fails or the reply is stopped)."""
        start, first, error = self._clock(), None, None
        try:
            for chunk in self.backend.stream(msgs, params, stop_event, tools=self.tools, tool_choice=tool_choice):
                if first is None:
                    first = self._clock()
                yield chunk
        except Exception as e:
            error = type(e).__name__
            raise
        finally:
            call = {"ms": round((self._clock() - start) * 1000),
                    "first_text_ms": None if first is None else round((first - start) * 1000),
                    "tools": [c.get("name") for c in getattr(self.backend, "last_tool_calls", None) or []],
                    **(getattr(self.backend, "last_call", None) or {}), **({"error": error} if error else {})}
            self.llm_calls.append(call)
            if self.on_llm is not None:
                self.on_llm(call)
