"""A mock shop that answers the trained tools (voicebot.shop.tools_v1) for testing the seller LLM in the voice agent.

The data (mock_shop.json) is the shop of voice-agent/mock_rag.txt: the same 8 products, prices, delivery charges,
discounts and policies, plus stock per colour and size and a few existing orders. Each MockShop is a fresh copy:
orders placed and cancelled during a session live in memory only.

Results follow the training data: dicts with ASCII digits, shaped like llm-dataset/sellerds/tools.py RESULT_EXAMPLES.
A failure is {"error": "..."} (plus the canonical fields where the tool has them) so the model can tell the buyer.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from voicebot.shop.tools_v1 import TOOLS

DATA_PATH = Path(__file__).with_name("mock_shop.json")
MAX_RESULTS = 5
GENERIC = ("পোশাক", "জামাকাপড়", "কাপড়", "প্রোডাক্ট", "product", "কী কী", "কি কি", "সব ", "all", "clothes",
           "collection", "কালেকশন", "আইটেম", "item")
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_TOKEN = re.compile(r"[\s,;/।.]+")


def _norm(s: Any) -> str:
    return str(s or "").translate(_BN_DIGITS).lower().strip()


def _tokens(s: str) -> list[str]:
    return [t for t in _TOKEN.split(_norm(s)) if t]


def _int(v: Any, name: str, *, default: int | None = None) -> int:
    if v is None and default is not None:
        return default
    if isinstance(v, bool):
        raise ValueError(f"{name} must be a whole number")
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and _norm(v).isdigit():
        return int(_norm(v))
    raise ValueError(f"{name} must be a whole number")


class MockShop:
    def __init__(self, data: dict) -> None:
        self.data = data
        self._by_id = {p["product_id"]: p for p in data["products"]}

    @classmethod
    def load(cls, path: Path | str | None = None) -> "MockShop":
        return cls(json.loads(Path(path or DATA_PATH).read_text(encoding="utf-8")))

    def copy(self) -> "MockShop":
        return MockShop(copy.deepcopy(self.data))

    def schemas(self) -> list[dict]:
        return TOOLS

    # ---------- dispatch ----------

    def call(self, name: str, args: dict | None) -> dict:
        """Run one tool. Never raises: bad input or an unknown tool returns {"error": ...}."""
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        if not isinstance(args, dict):
            return {"error": "arguments must be a JSON object"}
        try:
            return fn(args)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            return {"error": f"bad arguments: {e}"}

    # ---------- helpers ----------

    def _product(self, pid: Any) -> dict | None:
        return self._by_id.get(_norm(pid).removeprefix("p-").upper()) or self._by_id.get(_norm(pid))

    @staticmethod
    def _sizes(p: dict) -> list[str]:
        return list(p["variants"][0]["stock"])

    def _category(self, text: str) -> str | None:
        t = _norm(text)
        for cat, aliases in self.data["categories"].items():
            if any(_norm(a) in t for a in aliases):
                return cat
        return None

    def _parse_variant(self, p: dict, variant: str) -> tuple[str | None, str | None]:
        """(colour, size) named in a free-text variant such as "সাদা লার্জ" or "white L"; None where not named."""
        t, toks = _norm(variant), _tokens(variant)
        colour = next((c for c, al in self.data["colors"].items() if c in {v["color"] for v in p["variants"]}
                       and any(_norm(a) in t if len(a) > 2 else _norm(a) in toks for a in al)), None)
        size = None
        for s in self._sizes(p):
            aliases = self.data["sizes"].get(s, [s])
            if any((_norm(a) in toks) if len(a) <= 2 else (_norm(a) in t) for a in aliases):
                size = s
                break
        return colour, size

    @staticmethod
    def _label(colour: str | None, size: str | None) -> str:
        return " ".join(x for x in (colour, None if size == "ফ্রি সাইজ" else size) if x)

    def _stock(self, p: dict, colour: str | None, size: str | None) -> int:
        return sum(n for v in p["variants"] if colour in (None, v["color"])
                   for s, n in v["stock"].items() if size in (None, s))

    def _zone(self, area: str) -> dict | None:
        """The delivery zone of an area; None: no delivery there."""
        a = _norm(area)
        if any(_norm(x) in a for x in self.data["no_delivery_areas"]):
            return None
        for z in self.data["delivery_zones"]:
            if any(_norm(x) in a for x in z["areas"]):
                return z
        return self.data["other_district"]

    def _discount(self, item_total: int) -> int:
        best = max((o for o in self.data["offers"] if item_total >= o["min_bill"]), key=lambda o: o["percent"], default=None)
        return round(item_total * best["percent"] / 100) if best else 0

    def _order(self, args: dict) -> dict | None:
        oid, phone = _norm(args.get("order_id")).lstrip("#"), self._phone(args.get("phone"))
        for o in reversed(self.data["orders"]):
            if (oid and o["order_id"] == oid) or (not oid and phone and o["phone"] == phone):
                return o
        return None

    @staticmethod
    def _phone(v: Any) -> str:
        p = re.sub(r"[\s\-()]", "", _norm(v))
        return p[3:] if p.startswith("+88") else p[2:] if p.startswith("8801") else p

    # ---------- tools ----------

    def _t_search_products(self, a: dict) -> dict:
        q = _norm(a.get("query"))
        lo, hi = _int(a.get("min_price"), "min_price", default=0), _int(a.get("max_price"), "max_price", default=10**9)
        cat = self._category(a["category"]) if a.get("category") else None
        q_cat = self._category(q)
        generic = any(g in q + " " for g in GENERIC)
        if generic:
            for g in GENERIC:
                q = q.replace(g.strip(), " ")
        scored = []
        for p in self.data["products"]:
            score = sum(2 for al in p["aliases"] if _norm(al) in q) + (3 if _norm(p["name"]) in q else 0)
            if q_cat == p["category"]:
                score += 1
            scored.append((score, p))
        if any(s > 1 for s, _ in scored):          # a product named: those products, best first
            hits = [p for s, p in sorted(scored, key=lambda x: -x[0]) if s > 1]
        elif q_cat or cat or generic:               # a category or "what do you have"
            hits = [p for p in self.data["products"] if (q_cat or cat) in (None, p["category"])]
        else:
            hits = []
        hits = [p for p in hits if (cat is None or p["category"] == cat) and lo <= p["price"] <= hi
                and (not a.get("in_stock_only") or self._stock(p, None, None) > 0)]
        return {"products": [{"product_id": p["product_id"], "name": p["name"], "price": p["price"],
                              "summary": p["summary"]} for p in hits[:MAX_RESULTS]]}

    def _t_get_product_details(self, a: dict) -> dict:
        p = self._product(a.get("product_id"))
        if p is None:
            return {"error": "product not found", "product_id": a.get("product_id")}
        details = {**p["details"], "colors": ", ".join(v["color"] for v in p["variants"]),
                   "sizes": ", ".join(self._sizes(p))}
        variants = [{"color": v["color"], "stock": v["stock"]} for v in p["variants"]]
        return {"product_id": p["product_id"], "name": p["name"], "price": p["price"], "category": p["category"],
                "details": details, "variants": variants, "warranty": self.data["warranty"]}

    def _t_check_availability(self, a: dict) -> dict:
        p = self._product(a.get("product_id"))
        if p is None:
            return {"error": "product not found", "product_id": a.get("product_id"), "in_stock": False}
        qty = _int(a.get("quantity"), "quantity", default=1)
        colour = size = None
        if a.get("variant"):
            colour, size = self._parse_variant(p, a["variant"])
            if colour is None and size is None:
                return {"error": f"variant not found; colours: {', '.join(v['color'] for v in p['variants'])}; "
                                 f"sizes: {', '.join(self._sizes(p))}", "product_id": p["product_id"], "in_stock": False}
        available = self._stock(p, colour, size)
        out = {"product_id": p["product_id"], "variant": self._label(colour, size) or None,
               "in_stock": available >= qty, "available": available, "alternatives": []}
        if available < qty:
            alts = []
            for v in p["variants"]:
                for s, n in v["stock"].items():
                    if n >= qty and (v["color"], s) != (colour, size) and (size is None or s == size or colour == v["color"]):
                        alts.append(self._label(v["color"], s))
            out["alternatives"] = alts[:4]
        return out

    def _t_send_product_media(self, a: dict) -> dict:
        return {"sent": True} if self._product(a.get("product_id")) else {"sent": False, "error": "product not found"}

    def _t_get_delivery_quote(self, a: dict) -> dict:
        area = a.get("area") or ""
        if not str(area).strip():
            return {"error": "area দরকার", "area": area, "charge": None, "days": None, "cod_available": False}
        z = self._zone(area)
        if z is None:
            return {"area": area, "charge": None, "days": None, "cod_available": False,
                    "error": "শুধু বাংলাদেশের ভেতরে ডেলিভারি হয়"}
        return {"area": area, "charge": z["charge"], "days": z["days"], "cod_available": True}

    def _t_get_offers(self, a: dict) -> dict:
        return {"offers": copy.deepcopy(self.data["offers"]), "note": self.data["offers_note"]}

    def _t_get_shop_policy(self, a: dict) -> dict:
        topic = a.get("topic")
        if topic not in self.data["policies"]:
            return {"error": f"topic must be one of {', '.join(self.data['policies'])}", "topic": topic}
        return {"topic": topic, "text": self.data["policies"][topic]}

    def _t_create_order(self, a: dict) -> dict:
        items = a.get("items")
        if not isinstance(items, list) or not items:
            return {"error": "items দরকার"}
        missing = [k for k in ("customer_name", "address") if not str(a.get(k) or "").strip()]
        phone = self._phone(a.get("phone"))
        if not re.fullmatch(r"01\d{9}", phone):
            missing.append("phone (01 দিয়ে শুরু 11 digit)")
        if not str(a.get("area") or "").strip():
            missing.append("area")
        if missing:
            return {"error": "missing or invalid: " + ", ".join(missing)}
        if a.get("payment_method") not in self.data["payment_methods"]:
            return {"error": f"payment_method must be one of {', '.join(self.data['payment_methods'])}; card নেওয়া হয় না"}
        zone = self._zone(a["area"])
        if zone is None:
            return {"error": "শুধু বাংলাদেশের ভেতরে ডেলিভারি হয়"}
        lines = []
        for it in items:
            p = self._product(it.get("product_id"))
            if p is None:
                return {"error": f"product not found: {it.get('product_id')}"}
            qty = _int(it.get("qty"), "qty", default=1)
            colour, size = self._parse_variant(p, it["variant"]) if it.get("variant") else (None, None)
            have = self._stock(p, colour, size)
            if have < qty or qty < 1:
                return {"error": f"{p['name']} {self._label(colour, size)}: stock {have}".replace("  ", " ")}
            lines.append((p, colour, size, qty))
        for p, colour, size, qty in lines:   # all checked: take the stock
            left = qty
            for v in p["variants"]:
                for s in v["stock"]:
                    if left and colour in (None, v["color"]) and size in (None, s):
                        take = min(left, v["stock"][s])
                        v["stock"][s] -= take
                        left -= take
        item_total = sum(p["price"] * q for p, _, _, q in lines)
        discount = self._discount(item_total)
        oid = str(self.data["next_order_id"])
        self.data["next_order_id"] += 1
        result = {"order_id": oid, "item_total": item_total, "discount": discount, "delivery_charge": zone["charge"],
                  "grand_total": item_total - discount + zone["charge"], "payment_method": a["payment_method"],
                  "expected_delivery": zone["days"]}
        self.data["orders"].append({
            "order_id": oid, "phone": phone, "customer_name": a["customer_name"], "area": a["area"],
            "items": [{"product_id": p["product_id"], "variant": self._label(c, s), "qty": q} for p, c, s, q in lines],
            **{k: result[k] for k in ("item_total", "discount", "delivery_charge", "grand_total", "payment_method")},
            "status": "processing", "status_text": "অর্ডার কনফার্ম হয়েছে, প্যাকিং চলছে",
            "expected_delivery": zone["days"], "delivered_days_ago": None})
        return result

    def _t_get_order_status(self, a: dict) -> dict:
        if not a.get("order_id") and not a.get("phone"):
            return {"error": "order_id or phone দরকার"}
        o = self._order(a)
        if o is None:
            return {"error": "order not found", "order_id": a.get("order_id")}
        out = {"order_id": o["order_id"], "status": o["status"], "status_text": o["status_text"],
               "items": [f"{self._by_id[i['product_id']]['name']} {i['variant']} x{i['qty']}".replace("  ", " ")
                         for i in o["items"]], "grand_total": o["grand_total"]}
        if o.get("expected_delivery"):
            out["expected_delivery"] = o["expected_delivery"]
        return out

    def _t_cancel_order(self, a: dict) -> dict:
        o = self._order({"order_id": a.get("order_id")})
        if o is None:
            return {"error": "order not found", "order_id": a.get("order_id"), "cancelled": False}
        if o["status"] != "processing":
            why = {"shipped": "অর্ডার শিপ হয়ে গেছে, এখন ক্যানসেল করা যাবে না; হাতে পেয়ে রিটার্ন করা যাবে",
                   "delivered": "অর্ডার ডেলিভারি হয়ে গেছে; 7 দিনের মধ্যে রিটার্ন করা যায়",
                   "cancelled": "অর্ডার আগেই ক্যানসেল হয়েছে"}[o["status"]]
            return {"order_id": o["order_id"], "cancelled": False, "reason": why}
        o.update(status="cancelled", status_text="অর্ডার ক্যানসেল হয়েছে", expected_delivery=None)
        return {"order_id": o["order_id"], "cancelled": True}

    def _t_request_return_or_exchange(self, a: dict) -> dict:
        o = self._order({"order_id": a.get("order_id")})
        if o is None:
            return {"error": "order not found", "order_id": a.get("order_id")}
        if o["status"] != "delivered":
            return {"error": "অর্ডার এখনো ডেলিভারি হয়নি, তাই রিটার্ন বা এক্সচেঞ্জ করা যাবে না", "order_id": o["order_id"]}
        if o["delivered_days_ago"] > 7:
            return {"error": f"ডেলিভারির {o['delivered_days_ago']} দিন হয়ে গেছে; রিটার্ন বা এক্সচেঞ্জ শুধু 7 দিনের মধ্যে",
                    "order_id": o["order_id"]}
        tid = f"R-{self.data['next_ticket_id']}"
        self.data["next_ticket_id"] += 1
        return {"ticket_id": tid, "order_id": o["order_id"],
                "next_steps": "কুরিয়ার 2 দিনের মধ্যে প্রোডাক্ট নিয়ে যাবে; চেক করার পর এক্সচেঞ্জ পাঠানো হবে বা 3-5 ওয়ার্কিং ডে-তে রিফান্ড"}

    def _t_handoff_to_human(self, a: dict) -> dict:
        return {"handed_off": True, "hotline": self.data["support_hotline"]}
