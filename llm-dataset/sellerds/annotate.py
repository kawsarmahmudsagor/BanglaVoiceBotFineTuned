"""gemma4:26b annotation, grounding judge and off-topic check through Ollama."""
from __future__ import annotations

import copy
import json
import time
import urllib.error
import urllib.request
from typing import Protocol

from .model import Call, Conversation
from .prompt import ANNOTATE_PROMPT, EXAMPLE_CHAT, EXAMPLE_JSON, JUDGE_PROMPT, NOISE_PROMPT, REPAIR_NOTE


class Chat(Protocol):
    def __call__(self, system: str, user: str, shots: list[tuple[str, str]] | None = None) -> str: ...


class Ollama:
    def __init__(self, host: str = "http://localhost:11434", model: str = "gemma4:26b", temperature: float = 0.2,
                 num_ctx: int = 12288, timeout: float = 900, tries: int = 4):
        self.host, self.model, self.temperature, self.num_ctx = host, model, temperature, num_ctx
        self.timeout, self.tries = timeout, tries

    def __call__(self, system: str, user: str, shots: list[tuple[str, str]] | None = None) -> str:
        msgs = [{"role": "system", "content": system}]
        for u, a in shots or []:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": user})
        body = {"model": self.model, "stream": False, "format": "json", "think": False,
                "options": {"temperature": self.temperature, "num_ctx": self.num_ctx}, "messages": msgs}
        last: Exception | None = None
        for k in range(self.tries):  # Ollama answers 500 now and then (e.g. while reloading the model)
            try:
                req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)["message"]["content"]
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
                time.sleep(5 * (k + 1))
        raise RuntimeError(f"Ollama failed {self.tries} times: {last}")


def chat_text(conv: Conversation) -> str:
    return "\n".join(f"[{i}] ক্রেতা: {t.buyer}\n[{i}] বিক্রেতা: {t.seller}" for i, t in enumerate(conv.turns))


def annotation_json(conv: Conversation) -> str:
    return json.dumps({"turns": [{"i": i, "tool_calls": [{"name": c.name, "arguments": c.arguments, "result": c.result}
                                                          for c in t.calls]} for i, t in enumerate(conv.turns)]},
                      ensure_ascii=False)


def annotate(conv: Conversation, chat: Chat, feedback: list[str] | None = None,
             previous: Conversation | None = None) -> Conversation:
    """Returns a copy of conv with calls filled. With previous + feedback, asks for a repair of previous.
    Raises ValueError on unusable output."""
    user = chat_text(conv)
    if feedback:
        if previous is not None:
            user += f"\n\n{REPAIR_NOTE}\n\nPrevious JSON:\n{annotation_json(previous)}"
        user += "\n\nProblems:\n- " + "\n- ".join(feedback)
    raw = chat(ANNOTATE_PROMPT, user, [(EXAMPLE_CHAT, EXAMPLE_JSON)])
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
    out = Conversation(conv.id, conv.product, copy.deepcopy(conv.turns))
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


def off_topic(conv: Conversation, chat: Chat) -> list[int]:
    raw = chat(NOISE_PROMPT, f"Product: {conv.product}\n\n" + chat_text(conv))
    try:
        idx = json.loads(raw).get("off_topic") or []
    except (json.JSONDecodeError, AttributeError):
        return []
    return sorted({i for i in idx if isinstance(i, int) and 0 <= i < len(conv.turns)})


def drop_turns(conv: Conversation, idx: list[int]) -> Conversation:
    out = copy.deepcopy(conv)
    out.turns = [t for i, t in enumerate(out.turns) if i not in set(idx)]
    return out
