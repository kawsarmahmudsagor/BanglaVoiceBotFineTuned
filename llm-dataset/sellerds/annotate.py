"""gemma4:26b annotation and grounding judge through Ollama."""
from __future__ import annotations

import json
import urllib.request
from typing import Protocol

from .model import Call, Conversation
from .prompt import ANNOTATE_PROMPT, JUDGE_PROMPT


class Chat(Protocol):
    def __call__(self, system: str, user: str) -> str: ...


class Ollama:
    def __init__(self, host: str = "http://localhost:11434", model: str = "gemma4:26b", temperature: float = 0.2,
                 num_ctx: int = 8192, timeout: float = 900):
        self.host, self.model, self.temperature, self.num_ctx, self.timeout = host, model, temperature, num_ctx, timeout

    def __call__(self, system: str, user: str) -> str:
        body = {"model": self.model, "stream": False, "format": "json", "think": False,
                "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)["message"]["content"]


def chat_text(conv: Conversation) -> str:
    return "\n".join(f"[{i}] ক্রেতা: {t.buyer}\n[{i}] বিক্রেতা: {t.seller}" for i, t in enumerate(conv.turns))


def annotate(conv: Conversation, chat: Chat, feedback: list[str] | None = None) -> Conversation:
    """Returns a copy of conv with calls filled. Raises ValueError on unusable output."""
    user = chat_text(conv)
    if feedback:
        user += ("\n\nYour previous answer had these problems; fix all of them:\n- " + "\n- ".join(feedback))
    raw = chat(ANNOTATE_PROMPT, user)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"annotator returned invalid JSON: {e}") from e
    turns = data.get("turns") if isinstance(data, dict) else None
    if not isinstance(turns, list):
        raise ValueError("annotator JSON has no 'turns' list")
    calls: dict[int, list[Call]] = {}
    for t in turns:
        if not isinstance(t, dict) or not isinstance(t.get("i"), int):
            continue
        cs = []
        for c in t.get("tool_calls") or []:
            if isinstance(c, dict) and isinstance(c.get("name"), str):
                args = c.get("arguments") if isinstance(c.get("arguments"), dict) else {}
                cs.append(Call(c["name"], args, c.get("result")))
        calls[t["i"]] = cs
    out = Conversation(conv.id, conv.product, [])
    from copy import deepcopy
    out.turns = deepcopy(conv.turns)
    for i, t in enumerate(out.turns):
        t.calls = calls.get(i, [])
    return out


def judged_text(conv: Conversation) -> str:
    lines = []
    for i, t in enumerate(conv.turns):
        lines.append(f"[{i}] buyer: {t.buyer}")
        for c in t.calls:
            lines.append(f"[{i}] tool {c.name}({json.dumps(c.arguments, ensure_ascii=False)}) -> "
                         f"{json.dumps(c.result, ensure_ascii=False)}")
        lines.append(f"[{i}] seller: {t.seller}")
    return "\n".join(lines)


def judge(conv: Conversation, chat: Chat) -> list[str]:
    raw = chat(JUDGE_PROMPT, judged_text(conv))
    try:
        items = json.loads(raw).get("unsupported") or []
    except (json.JSONDecodeError, AttributeError):
        return ["grounding judge returned invalid JSON"]
    return [f"turn {x.get('i')}: fact not supported by any tool result: {x.get('fact')}"
            for x in items if isinstance(x, dict)]
