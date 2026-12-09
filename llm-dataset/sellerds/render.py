"""Platform rows (OpenAI-style messages + tools) and a readable review."""
from __future__ import annotations

import json

from .model import Conversation
from .prompt import STYLE_PROMPT, SYSTEM_PROMPT
from .tools import TOOLS


def _strings(obj) -> list[str]:
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v)]
    return [str(obj)] if isinstance(obj, (str, int)) and not isinstance(obj, bool) and len(str(obj)) >= 3 else []


def stages(calls: list[tuple[str, dict, str]], context: str) -> list[int]:
    """Step number of each (name, arguments, result_json) call: a call whose arguments use a value that first
    appears in an earlier call's result (a product_id from search_products) runs one step after that call.
    Calls in the same step are emitted together (parallel)."""
    out: list[int] = []
    for i, (_, args, _) in enumerate(calls):
        step = 0
        for v in _strings(args):
            if v in context:
                continue
            for j in range(i):
                if v in calls[j][2]:
                    step = max(step, out[j] + 1)
        out.append(step)
    return out


def staged(calls: list[tuple[str, str, dict, str]], context: str) -> list[dict]:
    """Messages for one exchange's (id, name, arguments, result_json) calls: assistant tool_calls + tool results,
    one block per step, so dependent calls come after the results they need."""
    st = stages([(n, a, r) for _, n, a, r in calls], context)
    msgs: list[dict] = []
    for s in sorted(set(st)):
        group = [c for c, k in zip(calls, st) if k == s]
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": n, "arguments": a}} for cid, n, a, _ in group]})
        msgs += [{"role": "tool", "tool_call_id": cid, "name": n, "content": r} for cid, n, _, r in group]
    return msgs


def restage(messages: list[dict]) -> list[dict]:
    """Re-split already rendered rows (v1 put every call of an exchange in one step)."""
    out: list[dict] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            res = {}
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                res[messages[j]["tool_call_id"]] = messages[j]["content"]
                j += 1
            calls = [(tc["id"], tc["function"]["name"], tc["function"]["arguments"], res[tc["id"]])
                     for tc in m["tool_calls"]]
            out += staged(calls, json.dumps(out, ensure_ascii=False))
            i = j
        else:
            out.append(m)
            i += 1
    return out


def to_messages(conv: Conversation) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    n = 0
    for t in conv.turns:
        msgs.append({"role": "user", "content": t.buyer})
        if t.calls:
            calls = []
            for c in t.calls:
                n += 1
                calls.append((f"call_{n}", c.name, c.arguments, json.dumps(c.result, ensure_ascii=False)))
            msgs += staged(calls, json.dumps(msgs, ensure_ascii=False))
        msgs.append({"role": "assistant", "content": t.seller})
    return msgs


def row(conv: Conversation, split: str, source_id: str, copy_no: int) -> dict:
    return {"sample_id": conv.id, "split": split, "source_id": source_id, "copy": copy_no,
            "messages": to_messages(conv), "tools": TOOLS}


def style_row(conv: Conversation, split: str) -> dict:
    msgs = [{"role": "system", "content": STYLE_PROMPT}]
    for t in conv.turns:
        msgs += [{"role": "user", "content": t.buyer}, {"role": "assistant", "content": t.seller}]
    return {"sample_id": conv.id, "split": split, "source_id": conv.id, "copy": 0, "messages": msgs}


def review_md(conv: Conversation, split: str) -> str:
    out = [f"### {conv.id} ({split})", ""]
    for i, t in enumerate(conv.turns):
        out.append(f"**[{i}] ক্রেতা:** {t.buyer}  ")
        for c in t.calls:
            out.append(f"&nbsp;&nbsp;🔧 `{c.name}({json.dumps(c.arguments, ensure_ascii=False)})` → "
                       f"`{json.dumps(c.result, ensure_ascii=False)}`  ")
        out.append(f"**[{i}] বিক্রেতা:** {t.seller}")
        out.append("")
    return "\n".join(out)
