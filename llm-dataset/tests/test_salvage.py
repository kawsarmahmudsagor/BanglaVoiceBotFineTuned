from sellerds.model import Call, Conversation, Turn
from sellerds.pipeline import salvage


def _c():
    return Conversation("x", "x", [Turn("b0", "s0", [Call("send_product_media", {"product_id": "P"}, {"sent": True})]),
                                   Turn("b1", "s1"), Turn("b2", "s2")])


def test_salvage_drops_call_free_turns():
    out = salvage(_c(), ["turn 1: fact not supported by any tool result: x"])
    assert [t.buyer for t in out.turns] == ["b0", "b2"]


def test_salvage_refuses_other_problems_and_tool_turns():
    assert salvage(_c(), ["turn 0: fact not supported by any tool result: x"]) is None
    assert salvage(_c(), ["turn 1: number 5 in the seller reply is not in any tool result or buyer message"]) is None
