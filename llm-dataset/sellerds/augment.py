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


def discount_amounts(conv: Conversation) -> set[float]:
    out: set[float] = set()
    for t in conv.turns:
        for c in t.calls:
            if c.name == "get_offers" and isinstance(c.result, dict):
                for o in c.result.get("offers") or []:
                    if isinstance(o, dict) and isinstance(o.get("amount"), (int, float)):
                        out.add(float(o["amount"]))
    return out


def build_map(values: set[float], factor: float, discounts: set[float] = frozenset(), *,
              decline: bool = False) -> dict[float, float]:
    """old -> new. Discount amounts stay as they are (0 when declined); a value that is another value minus a
    discount follows that value; values that are sums of 2-3 other values (totals) or a small multiple of one get
    the same arithmetic on the new values; everything else is scaled by factor."""
    values = set(values) | set(discounts)
    diff_of = {}
    for v in values:
        if v in discounts:
            continue
        for d in discounts:
            if v + d in values and v + d not in discounts:
                diff_of[v] = (v + d, d)
                break
    bases = {c for c, _ in diff_of.values()}
    m: dict[float, float] = {}

    def resolve(v: float, depth: int = 0) -> float:
        if v in m:
            return m[v]
        if v in discounts:
            m[v] = 0.0 if decline else v
            return m[v]
        if v in diff_of and depth < 8:
            c, d = diff_of[v]
            m[v] = resolve(c, depth + 1) - (0.0 if decline else d)
            return m[v]
        if v not in bases:
            parts = sorted(u for u in values if u < v and u not in discounts)
            for k in (2, 3):
                for combo in combinations_with_replacement(parts, k):
                    if abs(sum(combo) - v) < 1e-6:
                        m[v] = sum(resolve(u, depth + 1) for u in combo)
                        return m[v]
            for u in parts:
                q = v / u
                if q.is_integer() and 2 <= q <= 10:
                    m[v] = resolve(u, depth + 1) * q
                    return m[v]
        m[v] = float(_round(v * factor))
        return m[v]

    for v in sorted(values):
        resolve(v)
    for d in discounts:  # a discount amount itself is never rewritten in text (a "২০" elsewhere may mean anything)
        m.pop(d, None)
    return m


DECLINE = {
    "delivery_discount": ["দুঃখিত, delivery charge-টা fixed, এটা কমানোর সুযোগ নেই।",
                          "সরি, delivery charge-এ এখন কোনো ছাড় দেওয়া যাচ্ছে না।"],
    "price_discount": ["দুঃখিত, এটা already best price, এর চেয়ে কমানো যাচ্ছে না।",
                       "সরি, এই product-এ এখন কোনো offer নেই, দামটা fixed।"],
}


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


def has_concession(conv: Conversation) -> bool:
    return bool(discount_amounts(conv))


def augment(conv: Conversation, rng: random.Random, copy_no: int, *, decline: bool = False) -> Conversation:
    """A value-shuffled copy. decline=True: every get_offers discount comes back empty and the seller's
    concession reply becomes a polite refusal; values that depended on the discount revert."""
    conv = copy.deepcopy(conv)
    factor = rng.uniform(0.75, 1.35)
    m = build_map(money_values(conv), factor, discount_amounts(conv), decline=decline)
    if decline:
        for t in conv.turns:
            for c in t.calls:
                if c.name == "get_offers" and isinstance(c.result, dict) and any(
                        isinstance(o, dict) and "amount" in o for o in c.result.get("offers") or []):
                    kind = next((o.get("type") for o in c.result["offers"] if isinstance(o, dict)), "price_discount")
                    c.result = {"offers": []}
                    t.seller = rng.choice(DECLINE.get(kind, DECLINE["price_discount"]))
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
