"""The benchmark's LLM client pointed at a local Ollama model, so a prompt change can be checked without cloud credits."""
from __future__ import annotations

from types import SimpleNamespace

import openai

from voicebot.llm.llamacpp_backend import LlamaCppBackend


class OllamaBackend(LlamaCppBackend):
    """The call's local-LLM path (same streaming, same tool calls) with Ollama's model name and its way to turn
    thinking off. It never starts a server and never uses a cloud client."""

    def __init__(self, settings, model: str, url: str):
        super().__init__(settings, None)
        self.model_label = model
        real = openai.OpenAI(base_url=f"{url.rstrip('/')}/v1", api_key="ollama", timeout=180)

        def create(**request):
            return real.chat.completions.create(**{**request, "model": model, "extra_body": {"reasoning_effort": "none"}})
        self._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def start(self) -> None:
        pass
