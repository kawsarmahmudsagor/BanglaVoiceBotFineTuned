"""The trained tool set and the mock shop that answers it (voicebot.shop)."""
import importlib.util
import json
from pathlib import Path

import pytest

from voicebot.shop.mock_shop import MockShop
from voicebot.shop.tools_v1 import SELLER_SYSTEM_PROMPT, TOOL_NAMES, TOOLS

REPO = Path(__file__).resolve().parents[3]


def _sellerds(name):
    path = REPO / "llm-dataset" / "sellerds" / f"{name}.py"
    if not path.exists():
        pytest.skip("llm-dataset is not in this checkout")
    import sys
    sys.path.insert(0, str(path.parents[1]))
    try:
        return importlib.import_module(f"sellerds.{name}")
    finally:
        sys.path.pop(0)


def test_tools_and_prompt_match_training_data():
    assert TOOLS == _sellerds("tools").TOOLS
    assert SELLER_SYSTEM_PROMPT == _sellerds("prompt").SYSTEM_PROMPT
    assert len(TOOL_NAMES) == 12


@pytest.fixture
def shop():
    return MockShop.load()


def test_every_tool_answers_and_results_are_json(shop):
    for name in TOOL_NAMES:
        out = shop.call(name, {})
        json.dumps(out, ensure_ascii=False)   # results go to the model as JSON strings
        assert isinstance(out, dict)


def test_stock_totals_match_the_rag_notes(shop):
    totals = {p["product_id"]: sum(sum(v["stock"].values()) for v in p["variants"]) for p in shop.data["products"]}
    assert totals == {"101": 30, "102": 50, "103": 20, "201": 25, "202": 15, "203": 35, "301": 40, "302": 12}


def test_search_by_bangla_or_english_name(shop):
    names = lambda r: [p["name"] for p in r["products"]]
    assert names(shop.call("search_products", {"query": "শাড়ি"})) == ["সিল্ক শাড়ি"]
    assert names(shop.call("search_products", {"query": "saree"})) == ["সিল্ক শাড়ি"]
    kids = shop.call("search_products", {"query": "বাচ্চাদের পাঞ্জাবি"})
    assert names(kids)[0] == "বাচ্চাদের পাঞ্জাবি" and "কটন পাঞ্জাবি" in names(kids)
    assert shop.call("search_products", {"query": "mobile phone"}) == {"products": []}
    r = shop.call("search_products", {"query": "panjabi", "max_price": 1000})
    assert [p["product_id"] for p in r["products"]] == ["302"]
    assert set(r["products"][0]) == {"product_id", "name", "price", "summary"}


def test_search_by_category_and_generic_query(shop):
    r = shop.call("search_products", {"query": "মেয়েদের পোশাক"})
    assert {p["product_id"] for p in r["products"]} == {"201", "202", "203"}
    r = shop.call("search_products", {"query": "জামাকাপড়", "category": "kids"})
    assert {p["product_id"] for p in r["products"]} == {"301", "302"}
    assert len(shop.call("search_products", {"query": "কী কী আছে"})["products"]) == 5   # at most 5


def test_product_details(shop):
    d = shop.call("get_product_details", {"product_id": "101"})
    assert d["name"] == "কটন পাঞ্জাবি" and d["price"] == 1200 and d["details"]["fabric"] == "100% কটন"
    assert d["details"]["colors"] == "সাদা, কালো, নীল, মেরুন" and d["details"]["sizes"] == "স্মল, মিডিয়াম, লার্জ, এক্সএল"
    assert "warranty" in d
    assert shop.call("get_product_details", {"product_id": "999"})["error"]


def test_availability_of_a_variant(shop):
    r = shop.call("check_availability", {"product_id": "101", "variant": "মেরুন এক্সএল", "quantity": 1})
    assert r["in_stock"] is False and r["variant"] == "মেরুন এক্সএল"
    assert "সাদা এক্সএল" in r["alternatives"]                    # same size, other colours
    r = shop.call("check_availability", {"product_id": "101", "variant": "white L", "quantity": 2})
    assert r["in_stock"] is True and r["variant"] == "সাদা লার্জ"
    r = shop.call("check_availability", {"product_id": "101", "variant": "সাদা লার্জ", "quantity": 4})
    assert r["in_stock"] is False and r["available"] == 3
    r = shop.call("check_availability", {"product_id": "302", "variant": "কালো", "quantity": 1})
    assert r["in_stock"] is False and r["alternatives"]


def test_delivery_quote_by_zone(shop):
    assert shop.call("get_delivery_quote", {"area": "Mirpur"}) == {
        "area": "Mirpur", "charge": 60, "days": "1-2 ওয়ার্কিং ডে", "cod_available": True}
    assert shop.call("get_delivery_quote", {"area": "সাভার"})["charge"] == 80
    assert shop.call("get_delivery_quote", {"area": "রাজশাহী"})["charge"] == 120
    r = shop.call("get_delivery_quote", {"area": "Kolkata"})
    assert r["charge"] is None and r["cod_available"] is False and r["error"]


def test_offers_and_policies(shop):
    assert [o["percent"] for o in shop.call("get_offers", {})["offers"]] == [5, 10]
    assert shop.call("get_shop_policy", {"topic": "hours"})["text"].startswith("কাস্টমার সাপোর্ট")
    assert shop.call("get_shop_policy", {"topic": "refund"})["error"]


def test_create_order_totals_discount_and_stock(shop):
    args = {"items": [{"product_id": "101", "variant": "সাদা লার্জ", "qty": 2}], "customer_name": "আরিফ",
            "phone": "০১৭১২৩৪৫৬৭৮", "address": "বাসা 5, রোড 2", "area": "মিরপুর", "payment_method": "cod"}
    r = shop.call("create_order", args)
    assert r == {"order_id": "1301", "item_total": 2400, "discount": 120, "delivery_charge": 60, "grand_total": 2340,
                 "payment_method": "cod", "expected_delivery": "1-2 ওয়ার্কিং ডে"}
    after = shop.call("check_availability", {"product_id": "101", "variant": "সাদা লার্জ", "quantity": 2})
    assert after["available"] == 1 and after["in_stock"] is False
    assert shop.call("get_order_status", {"phone": "01712345678"})["order_id"] == "1301"


def test_create_order_refuses_bad_input(shop):
    base = {"items": [{"product_id": "102", "qty": 1}], "customer_name": "আরিফ", "phone": "01712345678",
            "address": "বাসা 5", "area": "মিরপুর", "payment_method": "cod"}
    assert "phone" in shop.call("create_order", {**base, "phone": ""})["error"]
    assert "phone" in shop.call("create_order", {**base, "phone": "12345"})["error"]
    assert shop.call("create_order", {**base, "payment_method": "card"})["error"]
    assert shop.call("create_order", {**base, "items": [{"product_id": "202", "variant": "সবুজ", "qty": 1}]})["error"]
    assert shop.call("create_order", {**base, "area": "দুবাই"})["error"]
    assert shop.call("create_order", base)["order_id"] == "1301"   # failures used no order number


def test_order_status_cancel_and_return(shop):
    assert shop.call("get_order_status", {"order_id": "1201"})["status"] == "shipped"
    assert shop.call("get_order_status", {"order_id": "9999"})["error"]
    assert shop.call("cancel_order", {"order_id": "1201", "reason": "x"})["cancelled"] is False
    assert shop.call("cancel_order", {"order_id": "1202", "reason": "x"}) == {"order_id": "1202", "cancelled": True}
    assert shop.call("get_order_status", {"order_id": "1202"})["status"] == "cancelled"
    r = shop.call("request_return_or_exchange", {"order_id": "1203", "item": "পাঞ্জাবি", "reason": "সাইজ ছোট"})
    assert r["ticket_id"] == "R-501" and r["next_steps"]
    assert shop.call("request_return_or_exchange", {"order_id": "1204", "item": "কুর্তি", "reason": "x"})["error"]
    assert shop.call("request_return_or_exchange", {"order_id": "1201", "item": "টি-শার্ট", "reason": "x"})["error"]
    assert shop.call("handoff_to_human", {"reason": "x"})["handed_off"] is True
    assert shop.call("send_product_media", {"product_id": "101"}) == {"sent": True}


def test_unknown_tool_and_bad_arguments(shop):
    assert shop.call("fly_to_moon", {})["error"]
    assert shop.call("check_availability", {"product_id": "101", "quantity": "two"})["error"]


def test_each_load_is_a_fresh_copy():
    a, b = MockShop.load(), MockShop.load()
    a.call("cancel_order", {"order_id": "1202", "reason": "x"})
    assert b.call("get_order_status", {"order_id": "1202"})["status"] == "processing"
