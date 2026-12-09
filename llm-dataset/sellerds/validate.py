"""Code-side checks of an annotated conversation. Each problem is a readable string; [] means valid."""
from __future__ import annotations

from itertools import combinations_with_replacement

from .digits import numbers, walk_numbers
from .model import Conversation
from .tools import BY_NAME, RESULT_FIELDS

CUSTOMER_FIELDS = ("customer_name", "phone", "address")
SMALL = 10  # quantities and counts up to this need no source


def _schema_problems(i: int, name: str, args: dict, result, *, customer_filled: bool) -> list[str]:
    fn = BY_NAME.get(name)
    if fn is None:
        return [f"turn {i}: unknown tool '{name}'"]
    p = []
    params = fn["parameters"]
    props = params["properties"]
    for k in args:
        if k not in props:
            p.append(f"turn {i}: {name} has unknown argument '{k}'")
    for k in params["required"]:
        if k in CUSTOMER_FIELDS and not customer_filled:
            continue
        if k not in args:
            p.append(f"turn {i}: {name} is missing required argument '{k}'")
    for k, spec in props.items():
        if "enum" in spec and k in args and args[k] not in spec["enum"]:
            p.append(f"turn {i}: {name}.{k} = {args[k]!r} is not one of {spec['enum']}")
    if name == "create_order":
        for it in args.get("items") or []:
            if not isinstance(it, dict) or "product_id" not in it or not isinstance(it.get("qty"), int):
                p.append(f"turn {i}: create_order item {it!r} needs product_id and an integer qty")
    if not isinstance(result, dict):
        p.append(f"turn {i}: {name} result must be a JSON object")
        return p
    for k in RESULT_FIELDS[name]:
        if k not in result:
            p.append(f"turn {i}: {name} result is missing '{k}'")
    if name == "create_order" and all(isinstance(result.get(k), (int, float)) for k in ("item_total", "delivery_charge", "grand_total")):
        if result["item_total"] + result["delivery_charge"] != result["grand_total"]:
            p.append(f"turn {i}: create_order grand_total {result['grand_total']} != item_total + delivery_charge")
    return p


def _grounded(n: float, pool: list[float], discounts: list[float] = ()) -> bool:
    if n <= SMALL or n in pool:
        return True
    big = sorted({v for v in pool if v > SMALL})
    for k in (2, 3):
        for combo in combinations_with_replacement(big, k):
            if abs(sum(combo) - n) < 1e-6:
                return True
    if any(abs(v * m - n) < 1e-6 for v in big for m in range(2, SMALL + 1)):
        return True
    return any(abs(a - d - n) < 1e-6 for a in big for d in discounts)  # a charge or price minus a get_offers discount


def validate(conv: Conversation, *, customer_filled: bool = False) -> list[str]:
    problems: list[str] = []
    pool: list[float] = []
    discounts: list[float] = []
    for i, t in enumerate(conv.turns):
        pool.extend(numbers(t.buyer))
        for c in t.calls:
            problems += _schema_problems(i, c.name, c.arguments, c.result, customer_filled=customer_filled)
            pool.extend(walk_numbers(c.arguments))
            pool.extend(walk_numbers(c.result))
            if c.name == "get_offers" and isinstance(c.result, dict):
                discounts += [float(o["amount"]) for o in c.result.get("offers") or []
                              if isinstance(o, dict) and isinstance(o.get("amount"), (int, float))]
        for n in numbers(t.seller):
            if not _grounded(n, pool, discounts):
                problems.append(f"turn {i}: number {n:g} in the seller reply is not in any tool result or buyer message")
        pool.extend(numbers(t.seller))
    return problems
