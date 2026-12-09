import copy

from sellerds.model import Call
from sellerds.validate import validate


def test_valid_conversation_passes(backpack):
    assert validate(backpack) == []


def test_ungrounded_number_reported(backpack):
    b = copy.deepcopy(backpack)
    b.turns[1].seller = "চাইলে ৩০০ টাকায় আলাদা rain cover add করতে পারি।"
    assert validate(b) == ["turn 1: number 300 in the seller reply is not in any tool result or buyer message"]


def test_totals_and_small_numbers_allowed(backpack):
    b = copy.deepcopy(backpack)
    b.turns[2].seller = "২টা নিলে ৪৪০০ টাকা, সাথে rain cover মিলিয়ে ৪৬৫০ টাকা।"  # 2x2200, 2x2200+250
    assert validate(b) == []


def test_schema_problems(backpack):
    b = copy.deepcopy(backpack)
    b.turns[3].calls = [Call("get_delivery_quote", {"zone": "Mirpur"}, {"charge": 80})]
    b.turns[0].calls.append(Call("teleport", {}, {}))
    p = validate(b)
    assert "turn 0: unknown tool 'teleport'" in p
    assert "turn 3: get_delivery_quote has unknown argument 'zone'" in p
    assert "turn 3: get_delivery_quote is missing required argument 'area'" in p
    assert "turn 3: get_delivery_quote result is missing 'days'" in p


def test_customer_fields_required_only_after_fill(backpack):
    assert validate(backpack) == []
    assert any("customer_name" in x for x in validate(backpack, customer_filled=True))


def test_grand_total_arithmetic(backpack):
    b = copy.deepcopy(backpack)
    b.turns[4].calls[0].result["grand_total"] = 2600
    assert "turn 4: create_order grand_total 2600 != item_total + delivery_charge" in validate(b)
