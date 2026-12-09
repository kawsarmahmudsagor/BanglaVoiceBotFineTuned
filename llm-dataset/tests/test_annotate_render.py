import json

import pytest

from sellerds.annotate import annotate, judge
from sellerds.model import Conversation, Turn
from sellerds.render import row, style_row, to_messages
from sellerds.tools import TOOLS


def test_annotate_parses_and_feeds_back():
    seen = {}

    def fake(system, user, shots=None):
        seen["user"] = user
        return json.dumps({"turns": [{"i": 0, "tool_calls": [{"name": "search_products", "arguments": {"query": "x"},
                                                               "result": {"products": []}}]},
                                     {"i": 1, "tool_calls": []}]})
    c = Conversation("c", "x", [Turn("b0", "s0"), Turn("b1", "s1")])
    a = annotate(c, fake, feedback=["turn 0: bad"])
    assert [len(t.calls) for t in a.turns] == [1, 0] and c.turns[0].calls == []
    assert "turn 0: bad" in seen["user"] and "[1] বিক্রেতা: s1" in seen["user"]


def test_annotate_bad_json_raises():
    with pytest.raises(ValueError):
        annotate(Conversation("c", "x", [Turn("b", "s")]), lambda s, u, shots=None: "not json")


def test_judge_problems():
    out = judge(Conversation("c", "x", [Turn("b", "s")]), lambda s, u, shots=None: json.dumps({"unsupported": [{"i": 0, "fact": "COD"}]}))
    assert out == ["turn 0: fact not supported by any tool result: COD"]


def test_render_messages(backpack):
    m = to_messages(backpack)
    assert m[0]["role"] == "system" and m[1] == {"role": "user", "content": backpack.turns[0].buyer}
    assert m[2]["tool_calls"][0]["function"] == {"name": "search_products", "arguments": {"query": "laptop backpack", "max_price": 2500}}
    assert m[3]["role"] == "tool" and m[3]["tool_call_id"] == m[2]["tool_calls"][0]["id"] and json.loads(m[3]["content"])["products"]
    assert m[4] == {"role": "assistant", "content": backpack.turns[0].seller}
    # a turn without calls: user then assistant directly
    i = m.index({"role": "user", "content": backpack.turns[2].buyer})
    assert m[i + 1] == {"role": "assistant", "content": backpack.turns[2].seller}
    r = row(backpack, "train", "011_Backpack", 0)
    assert r["tools"] == TOOLS and r["split"] == "train"
    s = style_row(backpack, "val")
    assert all("tool_calls" not in x for x in s["messages"]) and "tools" not in s
