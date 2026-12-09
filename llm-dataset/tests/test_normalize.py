from sellerds.model import Call, Conversation, Turn
from sellerds.normalize import normalize, normalize_args, normalize_result


def test_args_aliases_enums_and_empties():
    a = normalize_args("create_order", {"items": [{"product_id": "P1", "quantity": "2"}], "payment_method": "COD",
                                        "customer_name": "Unknown", "coupon": "", "note": None, "area": "Mirpur"})
    assert a == {"items": [{"product_id": "P1", "qty": 2}], "payment_method": "cod", "area": "Mirpur"}
    assert normalize_args("get_shop_policy", {"topic": "delivery days"}) == {"topic": "delivery_days"}
    assert normalize_args("search_products", {"query": "bag", "min_price": 0, "max_price": 2500}) == {"query": "bag", "max_price": 2500}
    assert normalize_args("get_delivery_quote", {"area": "Uttara", "items": [{"product_id": "P1", "quantity": 1}]}) == {"area": "Uttara", "items": ["P1"]}


def test_results_aliases_and_shapes():
    assert normalize_result("get_delivery_quote", {"area": "Mirpur"}, {"delivery_charge": 80, "delivery_days": "1-2"}) == \
        {"charge": 80, "days": "1-2", "area": "Mirpur"}
    assert normalize_result("create_order", {}, {"order_id": 1241, "total_amount": 2530}) == {"order_id": "1241", "grand_total": 2530}
    assert normalize_result("search_products", {}, [{"product_id": "P1"}]) == {"products": [{"product_id": "P1"}]}
    assert normalize_result("send_product_media", {}, {"status": "media_sent"}) == {"sent": True}
    assert normalize_result("get_shop_policy", {"topic": "payment"}, {"payment_methods": ["COD"]}) == \
        {"topic": "payment", "text": "payment_methods: ['COD']"}


def test_product_details_merged_into_first_call():
    c = Conversation("x", "x", [
        Turn("b0", "s0", [Call("get_product_details", {"product_id": "P1"}, {"product_id": "P1", "name": "A", "colors": ["black"]})]),
        Turn("b1", "s1", [Call("get_product_details", {"product_id": "P1"}, {"strap": "padded", "colors": ["blue"]})]),
        Turn("b2", "s2", [Call("get_product_details", {"product_id": "P2"}, {"product_id": "P2", "name": "B"})]),
    ])
    n = normalize(c)
    assert n.turns[0].calls[0].result == {"product_id": "P1", "name": "A", "colors": ["black", "blue"], "strap": "padded"}
    assert n.turns[1].calls == []
    assert len(n.turns[2].calls) == 1
