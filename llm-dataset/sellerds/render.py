"""Platform rows (OpenAI-style messages + tools) and a readable review."""
from __future__ import annotations

import json

from .model import Conversation
from .prompt import STYLE_PROMPT, SYSTEM_PROMPT
from .tools import TOOLS


def to_messages(conv: Conversation) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    n = 0
    for t in conv.turns:
        msgs.append({"role": "user", "content": t.buyer})
        if t.calls:
            ids = []
            for _ in t.calls:
                n += 1
                ids.append(f"call_{n}")
            msgs.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for cid, c in zip(ids, t.calls)]})
            for cid, c in zip(ids, t.calls):
                msgs.append({"role": "tool", "tool_call_id": cid, "name": c.name,
                             "content": json.dumps(c.result, ensure_ascii=False)})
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
