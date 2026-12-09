"""Map annotator output onto the canonical tool shapes, then merge repeated product-detail calls."""
from __future__ import annotations

import copy

from .model import Call, Conversation
from .tools import ARG_ALIASES, BY_NAME, ENUM_ALIASES, ITEM_ALIASES, RESULT_ALIASES

_EMPTY = (None, "", [], {})


def _empty(v) -> bool:
    return any(v is e or v == e for e in _EMPTY) or (isinstance(v, str) and v.strip().lower() in {"unknown", "n/a", "none"})


def _rename(d: dict, aliases: dict[str, str]) -> dict:
    out = {}
    for k, v in d.items():
        k2 = aliases.get(k, k)
        if k2 not in out:
            out[k2] = v
    return out


def _enum(key: str, value):
    table = ENUM_ALIASES.get(key)
    if table is None or not isinstance(value, str):
        return value
    return table.get(value.strip().lower(), value)


def _int_like(v):
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def normalize_args(name: str, args: dict) -> dict:
    args = _rename(dict(args or {}), {**ARG_ALIASES["*"], **ARG_ALIASES.get(name, {})})
    props = BY_NAME.get(name, {}).get("parameters", {}).get("properties", {})
    out = {}
    for k, v in args.items():
        if _empty(v):
            continue
        v = _enum(k, v)
        if props.get(k, {}).get("type") == "integer":
            v = _int_like(v)
        out[k] = v
    if name == "create_order" and isinstance(out.get("items"), list):
        items = []
        for it in out["items"]:
            if isinstance(it, dict):
                it = {k: v for k, v in _rename(it, ITEM_ALIASES).items() if not _empty(v)}
                it["qty"] = _int_like(it.get("qty", 1))
                items.append(it)
        out["items"] = items
    if name == "get_delivery_quote" and isinstance(out.get("items"), list):
        out["items"] = [it.get("product_id") if isinstance(it, dict) else it for it in out["items"]]
        out["items"] = [i for i in out["items"] if i]
        if not out["items"]:
            del out["items"]
    if name == "search_products" and "max_price" in out and out.get("min_price") == 0:
        out.pop("min_price")
    return out


def normalize_result(name: str, args: dict, result):
    if name == "search_products" and isinstance(result, list):
        result = {"products": result}
    if name == "get_offers" and isinstance(result, list):
        result = {"offers": result}
    if not isinstance(result, dict):
        return result
    result = _rename(result, RESULT_ALIASES.get(name, {}))
    if name == "send_product_media":
        result = {"sent": True}
    if name == "get_shop_policy":
        result.setdefault("topic", args.get("topic"))
        result["topic"] = _enum("topic", result.get("topic"))
        if "text" not in result:  # fold other fields into one text
            parts = [f"{k}: {v}" for k, v in result.items() if k != "topic"]
            result = {"topic": result["topic"], "text": "; ".join(parts)}
    if name == "get_delivery_quote":
        result.setdefault("area", args.get("area"))
    if name == "check_availability" and isinstance(result.get("in_stock"), str):
        result["in_stock"] = result["in_stock"].strip().lower() in {"in_stock", "in stock", "yes", "true", "available"}
    if name == "create_order" and "order_id" in result:
        result["order_id"] = str(result["order_id"])
    return result


def _merge(a, b):
    """Merge b into a: missing keys added, nested dicts merged, lists unioned."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for k, v in b.items():
            out[k] = _merge(out[k], v) if k in out else v
        return out
    if isinstance(a, list) and isinstance(b, list):
        return a + [x for x in b if x not in a]
    return a


def normalize(conv: Conversation) -> Conversation:
    conv = copy.deepcopy(conv)
    for t in conv.turns:
        calls = []
        for c in t.calls:
            args = normalize_args(c.name, c.arguments)
            calls.append(Call(c.name, args, normalize_result(c.name, args, c.result)))
        seen, t.calls = [], []
        for c in calls:  # identical calls within one turn
            key = (c.name, repr(sorted(c.arguments.items())))
            if key not in seen:
                seen.append(key)
                t.calls.append(c)
    # One get_product_details per product: later results merge into the first, later calls drop.
    first: dict[str, Call] = {}
    for t in conv.turns:
        keep = []
        for c in t.calls:
            pid = c.arguments.get("product_id") if c.name == "get_product_details" else None
            if pid and pid in first:
                first[pid].result = _merge(first[pid].result, c.result)
                continue
            if pid:
                first[pid] = c
            keep.append(c)
        t.calls = keep
    return conv
