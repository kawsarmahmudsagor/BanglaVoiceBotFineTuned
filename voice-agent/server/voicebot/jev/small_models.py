"""The small models beside the main LLM, through OpenRouter: Jev (a decision model: typed answers with probabilities, no
text) and a lightweight chat model for one short line or a few JSON arguments. Synchronous, for the turn's own threads."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field

import httpx

log = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai/api"
DECISIONS, CHAT = "/alpha/decisions", "/v1/chat/completions"
KEEPALIVE_S = 300.0   # the connection stays open between turns: no new TLS handshake

# Lightweight chat models offered for the quick line, with the reasoning setting that makes each answer fastest.
QUICK_MODELS: dict[str, dict] = {
    "google/gemini-3.5-flash-lite": {"effort": "minimal"},
    "google/gemini-2.5-flash-lite": {"enabled": False},
    "anthropic/claude-haiku-5.5": {"enabled": False},
}   # tried on 2026-12-23 and left out: gpt-4.1-nano (wrong arguments), mistral-5-nano (reasons past its limit)
DEFAULT_QUICK_MODEL = "google/gemini-3.5-flash-lite"   # the fastest of them, and the best Bangla


class SmallModelError(RuntimeError):
    """No usable answer: refused, late or malformed."""


@dataclass(frozen=True)
class Answer:
    """One of Jev's answers: a choice with its probability, or the probability that a yes/no question holds."""
    choice: str | None
    p: float


@dataclass
class Spend:
    cost: float = 0.0
    calls: list[dict] = field(default_factory=list)


class SmallModels:
    def __init__(self, api_key: str, *, transport: httpx.BaseTransport | None = None) -> None:
        self._client = httpx.Client(base_url=BASE_URL, headers={"Authorization": f"Bearer {api_key}"},
                                    transport=transport, limits=httpx.Limits(keepalive_expiry=KEEPALIVE_S))
        self._lock = threading.Lock()

    def close(self) -> None:
        self._client.close()

    def warm(self) -> None:
        """Opens the connection before the first turn needs it. Free: a HEAD that asks nothing."""
        try:
            self._client.head(DECISIONS, timeout=5.0)
        except (httpx.HTTPError, RuntimeError) as exc:
            log.info("could not open the small models' connection: %s", type(exc).__name__)

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        try:
            response = self._client.post(path, json=body, timeout=timeout)
            data = response.json()
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:   # RuntimeError: the client was closed
            raise SmallModelError(type(exc).__name__) from exc
        if response.is_error or not isinstance(data, dict) or data.get("error"):
            raise SmallModelError(f"HTTP {response.status_code}")
        return data

    def decide(self, model: str, state: dict, questions: dict[str, dict], timeout: float,
               spend: Spend | None = None) -> dict[str, Answer]:
        data = self._post(DECISIONS, {"model": model, "state": state, "questions": questions}, timeout)
        self._count(spend, model, data)
        answers = data.get("answers")
        if not isinstance(answers, dict) or set(questions) - set(answers):
            raise SmallModelError("unanswered questions")
        return {name: _answer(answers[name]) for name in questions}

    def chat(self, model: str, system: str, user: str, *, max_tokens: int, timeout: float, as_json: bool = False,
             spend: Spend | None = None) -> str:
        body = {"model": model, "temperature": 0.3, "max_tokens": max_tokens, "usage": {"include": True},
                "provider": {"sort": "latency"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if QUICK_MODELS.get(model):
            body["reasoning"] = QUICK_MODELS[model]
        if as_json:
            body["response_format"] = {"type": "json_object"}
        data = self._post(CHAT, body, timeout)
        self._count(spend, model, data)
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise SmallModelError("no text") from exc
        if choice.get("finish_reason") == "length":
            raise SmallModelError("cut off")
        return text

    def _count(self, spend: Spend | None, model: str, data: dict) -> None:
        if spend is None:
            return
        cost = float((data.get("usage") or {}).get("cost") or 0.0)
        with self._lock:
            spend.cost += cost
            spend.calls.append({"model": model, "cost": cost})


def _answer(raw) -> Answer:
    try:
        choice = raw.get("choice")
        if isinstance(choice, str):
            probabilities = raw.get("probabilities") or {}
            return Answer(choice, float(probabilities.get(choice, raw.get("confidence") or 0.0)))
        return Answer(None, float(raw.get("probability", raw.get("noul"))))
    except (TypeError, ValueError, AttributeError) as exc:
        raise SmallModelError("malformed answer") from exc


def json_object(text: str) -> dict:
    """The JSON object in a chat answer, also inside a code fence."""
    start, end = text.find("{"), text.rfind("}")
    try:
        value = json.loads(text[start:end + 1])
    except ValueError as exc:
        raise SmallModelError("not JSON") from exc
    if not isinstance(value, dict):
        raise SmallModelError("not an object")
    return value
