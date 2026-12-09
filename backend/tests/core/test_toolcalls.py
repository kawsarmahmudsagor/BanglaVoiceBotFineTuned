import pytest

from app.core.toolcalls import (
    clean_text, context_numbers, match_calls, parse_gemma_args, parse_output, ungrounded_numbers,
)

Q = '<|"|>'


def test_parse_gemma_call_with_types():
    raw = (f"<|tool_call>call:search_products{{query:{Q}school bag, blue{Q},max_price:2500,in_stock_only:true}}"
           f"<tool_call|><|tool_response>")
    calls, text, err = parse_output(raw)
    assert not err and text == ""
    assert calls == [{"name": "search_products",
                      "arguments": {"query": "school bag, blue", "max_price": 2500, "in_stock_only": True}}]


def test_parse_gemma_nested_and_parallel():
    raw = (f"<|tool_call>call:create_order{{items:[{{product_id:{Q}P-1{Q},qty:2}}],area:{Q}Mirpur{Q}}}<tool_call|>"
           f"<|tool_call>call:get_offers{{product_id:{Q}P-1{Q}}}<tool_call|>")
    calls, _, err = parse_output(raw)
    assert not err
    assert calls[0]["arguments"] == {"items": [{"product_id": "P-1", "qty": 2}], "area": "Mirpur"}
    assert calls[1]["name"] == "get_offers"


def test_parse_hermes_call():
    calls, _, err = parse_output('<tool_call>\n{"name": "get_offers", "arguments": {"product_id": "P-1"}}\n</tool_call>')
    assert not err and calls == [{"name": "get_offers", "arguments": {"product_id": "P-1"}}]


def test_broken_call_is_a_parse_error():
    calls, _, err = parse_output(f"<|tool_call>call:get_offers{{product_id:{Q}P-1}}<tool_call|>")
    assert err and calls == []


def test_text_reply_strips_thoughts_and_markers():
    raw = "<|channel>thought\nhmm<channel|>জি, দাম ৫০০ টাকা।<turn|>\n<|turn>user\nextra"
    calls, text, err = parse_output(raw)
    assert calls == [] and not err and text == "জি, দাম ৫০০ টাকা।"
    assert clean_text("ok<eos>") == "ok"


def test_parse_gemma_args_rejects_trailing():
    with pytest.raises(ValueError):
        parse_gemma_args("{a:1}x")


def test_match_calls_scores():
    gold = [{"name": "search_products", "arguments": {"query": "school bag", "max_price": 2500}}]
    same = [{"name": "search_products", "arguments": {"query": "School  Bag", "max_price": "২৫০০"}}]
    assert match_calls(gold, same)["calls_exact"]
    off = [{"name": "search_products", "arguments": {"query": "bag for school", "max_price": 3000}}]
    m = match_calls(gold, off)
    assert m["name_f1"] == 1.0 and m["keys_ok"] == 1 and m["keys_total"] == 2 and not m["calls_exact"]
    extra = same + [{"name": "get_offers", "arguments": {}}]
    m = match_calls(gold, extra)
    assert m["name_f1"] == pytest.approx(2 / 3) and not m["calls_exact"]
    assert match_calls(gold, [])["name_f1"] == 0.0


def test_ungrounded_numbers():
    ctx = [{"role": "user", "content": "২টা দেন, Mirpur"},
           {"role": "assistant", "content": None, "tool_calls": [
               {"function": {"name": "get_delivery_quote", "arguments": {"area": "Mirpur"}}}]},
           {"role": "tool", "content": '{"charge": 60, "price": 1250}'}]
    pool = context_numbers(ctx)
    assert ungrounded_numbers("দাম ১২৫০, ২টা ২৫০০, delivery সহ ২৫৬০ টাকা", pool) == []
    assert ungrounded_numbers("দাম ১৩০০ টাকা", pool) == [1300.0]
    assert ungrounded_numbers("৩ দিনে পাবেন", pool) == []  # small counts are not checked
