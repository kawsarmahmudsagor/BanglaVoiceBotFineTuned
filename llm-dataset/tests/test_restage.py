import json

from sellerds.render import restage, stages, to_messages


def test_details_after_search_is_a_later_step(backpack):
    msgs = to_messages(backpack)
    steps = [[c["function"]["name"] for c in m["tool_calls"]] for m in msgs if m.get("tool_calls")]
    first = steps[0]
    assert first == ["search_products"], steps
    # every product_id used in a call appears in a tool result before that call
    seen = ""
    for m in msgs:
        if m.get("tool_calls"):
            for c in m["tool_calls"]:
                pid = c["function"]["arguments"].get("product_id")
                if pid and c["function"]["name"] == "get_product_details":
                    assert pid in seen
        seen += json.dumps(m, ensure_ascii=False)


def test_independent_calls_stay_parallel():
    calls = [("get_delivery_quote", {"area": "Mirpur"}, '{"charge": 60}'),
             ("get_shop_policy", {"topic": "payment"}, '{"text": "cod"}')]
    assert stages(calls, "Mirpur") == [0, 0]


def test_known_id_is_not_a_dependency():
    calls = [("search_products", {"query": "bag"}, '{"products": [{"product_id": "P-1"}]}'),
             ("get_offers", {"product_id": "P-1"}, '{"offers": []}')]
    assert stages(calls, "earlier P-1 mention") == [0, 0]
    assert stages(calls, "") == [0, 1]


def test_restage_rewrites_v1_rows():
    tc = lambda i, n, a: {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
    v1 = [{"role": "user", "content": "bag?"},
          {"role": "assistant", "content": None, "tool_calls": [
              tc("c1", "search_products", {"query": "bag"}), tc("c2", "get_product_details", {"product_id": "P-9"})]},
          {"role": "tool", "tool_call_id": "c1", "name": "search_products", "content": '{"products": [{"product_id": "P-9"}]}'},
          {"role": "tool", "tool_call_id": "c2", "name": "get_product_details", "content": '{"price": 500}'},
          {"role": "assistant", "content": "500"}]
    out = restage(v1)
    assert [m["role"] for m in out] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert out[1]["tool_calls"][0]["id"] == "c1" and out[3]["tool_calls"][0]["id"] == "c2"
    assert restage(out) == out
