"""Tool-call parsing, argument matching and number grounding for LLM tool-use evaluation.

Parses the raw (special tokens kept) output of the formats the platform's chat models use:
- Gemma 4: `<|tool_call>call:NAME{key:<|"|>text<|"|>,n:4500}<tool_call|>` (one or more)
- Hermes/Qwen: `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`
Everything else is the visible text reply.
"""
from __future__ import annotations

import json
import re
from itertools import combinations_with_replacement

GEMMA_CALL = re.compile(r"<\|tool_call>call:([\w.-]+)(\{.*?\})<tool_call\|>", re.S)
HERMES_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
CALL_MARKERS = ("<|tool_call>", "<tool_call>")
THOUGHT = re.compile(r"<\|channel>.*?<channel\|>|<think>.*?</think>", re.S)
END_MARKERS = ("<turn|>", "<end_of_turn>", "<|im_end|>", "<eos>", "<|eot_id|>", "</s>", "<|tool_response>")
SPECIAL = re.compile(r"<\|[^<>]{0,40}>|<[^<>\s]{0,40}\|>")
GQ = '<|"|>'


class ParseError(ValueError):
    pass


def _gemma_value(s: str, i: int):
    """Parse one Gemma 4 value at s[i:]; returns (value, next index)."""
    if s.startswith(GQ, i):
        j = s.find(GQ, i + len(GQ))
        if j < 0:
            raise ParseError("unterminated string")
        return s[i + len(GQ):j], j + len(GQ)
    c = s[i] if i < len(s) else ""
    if c == "{":
        out, i = {}, i + 1
        while i < len(s) and s[i] != "}":
            m = re.match(r"\s*([\w.-]+)\s*:", s[i:])
            if not m:
                raise ParseError(f"bad key at {s[i:i + 20]!r}")
            i += m.end()
            out[m.group(1)], i = _gemma_value(s, i)
            if i < len(s) and s[i] == ",":
                i += 1
        if i >= len(s):
            raise ParseError("unterminated object")
        return out, i + 1
    if c == "[":
        out, i = [], i + 1
        while i < len(s) and s[i] != "]":
            v, i = _gemma_value(s, i)
            out.append(v)
            if i < len(s) and s[i] == ",":
                i += 1
        if i >= len(s):
            raise ParseError("unterminated array")
        return out, i + 1
    m = re.match(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null|[^,}\]]+", s[i:])
    if not m:
        raise ParseError(f"bad value at {s[i:i + 20]!r}")
    tok = m.group().strip()
    i += m.end()
    if tok in ("true", "false"):
        return tok == "true", i
    if tok == "null":
        return None, i
    try:
        return (float(tok) if any(ch in tok for ch in ".eE") else int(tok)), i
    except ValueError:
        return tok, i


def parse_gemma_args(body: str) -> dict:
    v, i = _gemma_value(body, 0)
    if not isinstance(v, dict) or body[i:].strip():
        raise ParseError("arguments are not one object")
    return v


def clean_text(raw: str) -> str:
    text = THOUGHT.sub("", raw)
    cut = min((p for p in (text.find(m) for m in END_MARKERS) if p >= 0), default=len(text))
    return SPECIAL.sub("", text[:cut]).strip()


def parse_output(raw: str) -> tuple[list[dict], str, bool]:
    """(calls [{"name", "arguments"}], visible text, parse_error)."""
    raw = THOUGHT.sub("", raw)
    calls: list[dict] = []
    error = False
    for m in GEMMA_CALL.finditer(raw):
        try:
            calls.append({"name": m.group(1), "arguments": parse_gemma_args(m.group(2))})
        except ParseError:
            error = True
    for m in HERMES_CALL.finditer(raw):
        try:
            d = json.loads(m.group(1))
            args = d.get("arguments", {})
            calls.append({"name": d["name"], "arguments": json.loads(args) if isinstance(args, str) else args})
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            error = True
    if not calls and any(mk in raw for mk in CALL_MARKERS):
        error = True
    text = "" if calls else clean_text(raw)
    return calls, text, error


# ---------- argument matching ----------

BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
FREE_TEXT_KEYS = {"query", "reason", "note", "item", "category", "address"}


def _norm(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = " ".join(v.translate(BN).casefold().split())
        try:
            return float(s.replace(",", ""))
        except ValueError:
            return s
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items() if x not in (None, "", [], {})}
    if isinstance(v, list):
        return sorted((_norm(x) for x in v), key=lambda x: json.dumps(x, sort_keys=True, default=str))
    return v


def _tokens(v) -> set[str]:
    return set(re.findall(r"\w+", str(v).translate(BN).casefold()))


def value_match(key: str, gold, pred) -> bool:
    if key in FREE_TEXT_KEYS and isinstance(gold, str) and isinstance(pred, str):
        g, p = _tokens(gold), _tokens(pred)
        return bool(g | p) and len(g & p) / len(g | p) >= 0.5
    return _norm(gold) == _norm(pred)


def match_calls(gold: list[dict], pred: list[dict]) -> dict:
    """Name-level and argument-level agreement of one turn's calls (order-insensitive)."""
    left = list(pred)
    pairs = []
    for g in gold:
        k = next((i for i, p in enumerate(left) if p["name"] == g["name"]), None)
        if k is not None:
            pairs.append((g, left.pop(k)))
    matched = len(pairs)
    keys_total = keys_ok = 0
    exact = 0
    for g, p in pairs:
        ga, pa = g.get("arguments") or {}, p.get("arguments") or {}
        ok = [value_match(k, v, pa.get(k)) for k, v in ga.items()]
        keys_total += len(ok)
        keys_ok += sum(ok)
        extra = [k for k in pa if k not in ga and pa[k] not in (None, "", [], {})]
        exact += all(ok) and not extra
    prec = matched / len(pred) if pred else 0.0
    rec = matched / len(gold) if gold else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    names_exact = sorted(c["name"] for c in gold) == sorted(c["name"] for c in pred)
    return {"name_f1": f1, "names_exact": names_exact, "keys_total": keys_total, "keys_ok": keys_ok,
            "calls_exact": names_exact and exact == len(gold)}


# ---------- number grounding ----------

NUM = re.compile(r"[0-9০-৯]+(?:,[0-9০-৯]{2,3})*(?:\.[0-9০-৯]+)?")
SMALL = 10


def numbers(text) -> list[float]:
    out = []
    for m in NUM.finditer(str(text or "")):
        try:
            out.append(float(m.group().translate(BN).replace(",", "")))
        except ValueError:
            pass
    return out


def _walk(obj) -> list[float]:
    if isinstance(obj, bool) or obj is None:
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, str):
        try:
            return _walk(json.loads(obj)) if obj[:1] in "[{" else numbers(obj)
        except json.JSONDecodeError:
            return numbers(obj)
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _walk(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in _walk(v)]
    return []


def context_numbers(messages: list[dict]) -> list[float]:
    """Numbers a reply may legitimately use: user text, tool results, earlier assistant text and call arguments."""
    pool: list[float] = []
    for m in messages:
        if m.get("role") in ("user", "tool", "assistant"):
            pool += _walk(m.get("content"))
        for tc in m.get("tool_calls") or []:
            pool += _walk((tc.get("function") or {}).get("arguments"))
    return pool


def ungrounded_numbers(reply: str, pool: list[float]) -> list[float]:
    big = sorted({v for v in pool if v > SMALL})
    have = set(pool)
    bad = []
    for n in numbers(reply):
        if n <= SMALL or n in have:
            continue
        if any(abs(v * k - n) < 1e-6 for v in big for k in range(2, SMALL + 1)):
            continue
        if any(abs(sum(c) - n) < 1e-6 for r in (2, 3) for c in combinations_with_replacement(big, r)):
            continue
        if any(abs(a - b - n) < 1e-6 for a in big for b in big if a > b):
            continue
        bad.append(n)
    return bad
