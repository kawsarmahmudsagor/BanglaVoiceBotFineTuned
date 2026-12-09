import random

from sellerds.augment import augment, build_map, money_values
from sellerds.customer import add_customer_details, reroll_customer
from sellerds.digits import numbers
from sellerds.validate import validate


def test_customer_exchange_inserted_before_order(backpack):
    c, inserted = add_customer_details(backpack, random.Random(0))
    assert inserted and len(c.turns) == len(backpack.turns) + 1
    ask, details = c.turns[4], c.turns[5]
    assert ask.buyer == backpack.turns[4].buyer and ask.calls == [] and "phone" in ask.seller
    assert details.seller == backpack.turns[4].seller
    a = details.calls[0].arguments
    assert a["customer_name"] in details.buyer and a["phone"] in details.buyer and a["address"] in details.buyer
    assert a["address"].endswith("Mirpur") and a["phone"].startswith("01") and len(a["phone"]) == 11
    assert validate(c, customer_filled=True) == []


def test_no_order_no_insert(backpack):
    backpack.turns = backpack.turns[:3]
    c, inserted = add_customer_details(backpack, random.Random(0))
    assert not inserted and len(c.turns) == 3


def test_build_map_recomputes_totals():
    m = build_map({2200.0, 250.0, 2450.0, 80.0, 2530.0, 4400.0}, 1.2)
    assert m[2200.0] == 2650 and m[250.0] == 300 and m[80.0] == 100
    assert m[2450.0] == m[2200.0] + m[250.0]
    assert m[2530.0] == m[2450.0] + m[80.0]
    assert m[4400.0] == 2 * m[2200.0]


def test_augment_is_consistent_and_valid(backpack):
    c, _ = add_customer_details(backpack, random.Random(0))
    assert money_values(c) >= {2500.0, 2200.0, 2450.0, 250.0, 80.0, 2530.0}
    a = augment(c, random.Random(5), 1)
    assert a.id == "011_Backpack#1"
    assert validate(a, customer_filled=True) == []
    order = a.turns[-1].calls[0].result
    assert order["order_id"] != "1241" and order["grand_total"] == order["item_total"] + order["delivery_charge"]
    assert numbers(a.turns[-1].seller)[0] == order["grand_total"]  # Bangla digits rewritten
    assert "২" in a.turns[0].seller or "৩" in a.turns[0].seller  # still Bangla script digits
    assert a.turns[0].calls[0].arguments["max_price"] == numbers(a.turns[0].buyer)[1]


def test_reroll_customer_changes_details_consistently(backpack):
    c, _ = add_customer_details(backpack, random.Random(0))
    r = reroll_customer(c, random.Random(9))
    a0, a1 = c.turns[5].calls[0].arguments, r.turns[5].calls[0].arguments
    assert a1["customer_name"] != a0["customer_name"] and a1["phone"] != a0["phone"]
    assert a1["address"].endswith("Mirpur")
    assert r.turns[5].buyer == f"{a1['customer_name']}, {a1['phone']}, {a1['address']}"
    assert validate(r, customer_filled=True) == []
