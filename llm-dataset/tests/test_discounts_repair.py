import json
import random

from sellerds.annotate import annotate, drop_turns, off_topic
from sellerds.augment import augment, build_map
from sellerds.customer import add_customer_details
from sellerds.digits import numbers
from sellerds.model import Call, Conversation, Turn
from sellerds.validate import validate


def _bargain():
    return Conversation("165_Cerelac", "Cerelac", [
        Turn("cereal চাই।", "GrowBowl আছে, দাম ৫৫০ টাকা।",
             [Call("search_products", {"query": "baby cereal"},
                   {"products": [{"product_id": "P-GB", "name": "GrowBowl", "price": 550}]})]),
        Turn("বাসা Khilkhet. Delivery charge কত?", "Khilkhet-এ delivery charge ৮০ টাকা। সাধারণত ১-২ দিন লাগে।",
             [Call("get_delivery_quote", {"area": "Khilkhet"}, {"area": "Khilkhet", "charge": 80, "days": "1-2", "cod_available": True})]),
        Turn("Charge-টা একটু কমান না ভাই।", "আচ্ছা আপু, আপনার জন্য ২০ টাকা কম রাখলাম, ৬০ টাকা দিলেই হবে।",
             [Call("get_offers", {}, {"offers": [{"type": "delivery_discount", "amount": 20}]})]),
        Turn("order-টা confirm করে দেন।", "Order confirm. Delivery charge সহ total ৬১০ টাকা। Order number: ১৩৯৫।",
             [Call("create_order", {"items": [{"product_id": "P-GB", "qty": 1}], "area": "Khilkhet", "payment_method": "cod"},
                   {"order_id": "1395", "item_total": 550, "delivery_charge": 60, "grand_total": 610})]),
    ])


def test_discounted_charge_is_grounded():
    assert validate(_bargain()) == []


def test_build_map_follows_discount():
    m = build_map({550.0, 80.0, 60.0, 610.0}, 1.2, {20.0})
    assert m[60.0] == m[80.0] - 20 and m[610.0] == m[550.0] + m[60.0] and 20.0 not in m
    d = build_map({550.0, 80.0, 60.0, 610.0}, 1.2, {20.0}, decline=True)
    assert d[60.0] == d[80.0] and d[610.0] == d[550.0] + d[80.0]


def test_grant_and_decline_copies_validate():
    c, _ = add_customer_details(_bargain(), random.Random(0))
    grant = augment(c, random.Random(3), 1)
    assert validate(grant, customer_filled=True) == []
    assert "২০ টাকা কম" in grant.turns[2].seller
    dec = augment(c, random.Random(3), 2, decline=True)
    assert validate(dec, customer_filled=True) == []
    assert dec.turns[2].calls[0].result == {"offers": []} and "কম রাখলাম" not in dec.turns[2].seller
    order = dec.turns[-1].calls[0].result
    charge = dec.turns[1].calls[0].result["charge"]
    assert order["delivery_charge"] == charge and order["grand_total"] == order["item_total"] + charge
    assert numbers(dec.turns[-1].seller)[0] == order["grand_total"]


def test_repair_sends_previous_json_and_example():
    seen = {}

    def fake(system, user, shots=None):
        seen["user"], seen["shots"] = user, shots
        return json.dumps({"turns": [{"i": 0, "tool_calls": []}]})
    prev = Conversation("c", "x", [Turn("b", "s", [Call("get_offers", {}, {"offers": []})])])
    annotate(Conversation("c", "x", [Turn("b", "s")]), fake, ["turn 0: bad"], prev)
    assert "Previous JSON" in seen["user"] and '"get_offers"' in seen["user"] and "turn 0: bad" in seen["user"]
    assert seen["shots"] and "rice cooker" in seen["shots"][0][0]


def test_off_topic_and_drop():
    c = Conversation("165_Cerelac", "Cerelac", [Turn("a", "b"), Turn("ধোয়া যাবে?", "জি"), Turn("c", "d")])
    idx = off_topic(c, lambda s, u, shots=None: json.dumps({"off_topic": [1, 7, "x"]}))
    assert idx == [1]
    assert [t.buyer for t in drop_turns(c, idx).turns] == ["a", "c"]
