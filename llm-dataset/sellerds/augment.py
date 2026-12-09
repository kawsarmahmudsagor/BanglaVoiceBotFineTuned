"""Value shuffling: scaled money values, recomputed totals, new order numbers. Train conversations only."""
from __future__ import annotations

import copy
import random
import re
from itertools import combinations_with_replacement

from .digits import NUM_RE, fmt, parse
from .model import Conversation

MONEY_FIELDS = {"price", "sale_price", "charge", "item_total", "delivery_charge", "grand_total", "min_price",
                "max_price", "discount", "discount_amount", "amount"}
TAKA_RE = re.compile(r"([0-9০-৯]+(?:,[0-9০-৯]{2,3})*)\s*(?:টাকা|tk|Tk|taka|৳)")
MIN_MONEY = 20


def _round(v: float) -> int:
    step = 50 if v > 1000 else 10
    return max(step, int(round(v / step) * step))


def _money_in(obj, out: set[float]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in MONEY_FIELDS and isinstance(v, (int, float)) and not isinstance(v, bool):
                out.add(float(v))
            else:
                _money_in(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _money_in(v, out)


def money_values(conv: Conversation) -> set[float]:
    vals: set[float] = set()
    for t in conv.turns:
        for text in (t.buyer, t.seller):
            vals.update(parse(m.group(1)) for m in TAKA_RE.finditer(text))
        for c in t.calls:
            _money_in(c.arguments, vals)
            _money_in(c.result, vals)
    return {v for v in vals if v >= MIN_MONEY}


def build_map(values: set[float], factor: float) -> dict[float, float]:
    """old -> new. Values that are sums of 2-3 smaller values (totals) get the sum of the new parts."""
    m: dict[float, float] = {}
    for v in sorted(values):
        smaller = sorted(u for u in m if u < v)
        total = None
        for k in (2, 3):
            for combo in combinations_with_replacement(smaller, k):
                if abs(sum(combo) - v) < 1e-6:
                    total = sum(m[u] for u in combo)
                    break
            if total is not None:
                break
        if total is None:  # quantity x price
            for u in smaller:
                k = v / u
                if k.is_integer() and 2 <= k <= 10:
                    total = m[u] * k
                    break
        m[v] = total if total is not None else _round(v * factor)
    return m


def _sub_text(text: str, m: dict[float, float]) -> str:
    def rep(mt):
        tok = mt.group()
        v = parse(tok)
        return fmt(m[v], tok) if v in m else tok
    return NUM_RE.sub(rep, text)


def _sub_obj(obj, m: dict[float, float]):
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float)):
        v = float(obj)
        return (int(m[v]) if float(m[v]).is_integer() else m[v]) if v in m else obj
    if isinstance(obj, str):
        return _sub_text(obj, m)
    if isinstance(obj, dict):
        return {k: _sub_obj(v, m) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sub_obj(v, m) for v in obj]
    return obj


def augment(conv: Conversation, rng: random.Random, copy_no: int) -> Conversation:
    conv = copy.deepcopy(conv)
    factor = rng.uniform(0.75, 1.35)
    m = build_map(money_values(conv), factor)
    # New order numbers (and other ids that are plain digit strings in create_order results).
    for t in conv.turns:
        for c in t.calls:
            if c.name == "create_order" and isinstance(c.result, dict) and str(c.result.get("order_id", "")).isdigit():
                old = float(c.result["order_id"])
                new = float(rng.randint(1000, 9999))
                while new == old or new in m.values():
                    new = float(rng.randint(1000, 9999))
                m.setdefault(old, new)
    conv.id = f"{conv.id}#{copy_no}"
    for t in conv.turns:
        t.buyer = _sub_text(t.buyer, m)
        t.seller = _sub_text(t.seller, m)
        for c in t.calls:
            c.arguments = _sub_obj(c.arguments, m)
            c.result = _sub_obj(c.result, m)
            if c.name == "create_order" and isinstance(c.result, dict) and "order_id" in c.result:
                c.result["order_id"] = str(c.result["order_id"])
    return conv
