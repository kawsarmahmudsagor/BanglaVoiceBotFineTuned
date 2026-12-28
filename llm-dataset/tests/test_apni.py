import json
import random

import pytest

from sellerds import apni

SYSTEM = {"role": "system", "content": "s"}
CHAT = [SYSTEM, {"role": "user", "content": "ব্যাগ লাগবে"}, {"role": "assistant", "content": "আপনার budget কত?"},
        {"role": "user", "content": "২০০০"}, {"role": "assistant", "content": "ঠিক আছে, দেখাচ্ছি।"}]
TOOLS = [SYSTEM, {"role": "user", "content": "ব্যাগ লাগবে"}, {"role": "assistant", "content": "আপনার budget কত?"},
         {"role": "user", "content": "২০০০"},
         {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}, {"role": "tool", "content": "{}"},
         {"role": "assistant", "content": "ঠিক আছে, দেখাচ্ছি।"}]


def job(kind="tumi", turn=1, title="স্যার"):
    return apni.Job(kind, title, "polite", ("ক।", "খ।") if kind == "insist" else ("ক।",), turn)


def ex(customer="আমাকে তুমি করে বলেন", carry_on="আপনার budget কত?"):
    return {"customer": customer, "carry_on": carry_on}


DONE = {"customer": "আমাকে তুমি করে বলেন", "assistant": "আপনি করেই বলি। আপনার budget কত?"}


def test_an_exchange_never_goes_inside_a_tool_step():
    assert apni.places(CHAT) == apni.places(TOOLS) == [0, 1, 2]
    for turn in (0, 1, 2):
        roles = [m["role"] for m in apni.splice(TOOLS, turn, [DONE])]
        assert roles.count("user") == 3
        i = roles.index("tool")
        assert roles[i - 1] == "assistant" and roles[i + 1] == "assistant"


def test_the_rest_of_the_conversation_is_unchanged():
    out = apni.splice(CHAT, 1, [DONE])
    assert out[:3] == CHAT[:3] and out[5:] == CHAT[3:]
    assert [m["role"] for m in out[1:]] == ["user", "assistant"] * 3


def test_a_good_refusal_passes():
    assert apni.check(job(), [ex()], CHAT[1:3]) == []


@pytest.mark.parametrize("carry_on, problem", [
    ("তোমার budget কত?", "familiar"),
    ("এবার বলো budget কত?", "familiar"),
    ("এখন থেকে তাই হবে। আপনার budget কত?", "agree"),
    ("আপনাকে এভাবেই সম্বোধন করি। budget কত?", "still on it"),
    ("আর কিছু লাগলে বলবেন।", "open question"),
    ("৫০০ টাকার ব্যাগটা দেখবেন?", "number"),
])
def test_a_bad_carry_on_is_caught(carry_on, problem):
    assert any(problem in p for p in apni.check(job(), [ex(carry_on=carry_on)], CHAT[1:3]))


def test_the_customer_must_ask_about_themselves():
    assert apni.check(job(), [ex("আমি কি তুমি বলতে পারি?")], CHAT[1:3])
    assert apni.check(job("title"), [ex("আমাকে স্যার বলবেন")], CHAT[1:3]) == []
    assert apni.check(job("title"), [ex("আমাকে তুমি বলবেন")], CHAT[1:3])


def test_a_customer_who_wants_apni_is_not_refused():
    assert apni.check(job(), [ex("আমাকে তুমি করে ডাকবেন না, আপনি করেই বলুন।")], CHAT[1:3])
    assert apni.check(job(), [ex("আমাকে তুমি করে ডাকবেন না কেন?")], CHAT[1:3]) == []


def test_insisting_needs_two_different_messages():
    assert apni.check(job("insist"), [ex()], CHAT[1:3])
    assert apni.check(job("insist"), [ex(), ex()], CHAT[1:3])
    assert apni.check(job("insist"), [ex(), ex("না, তুমিই বলেন")], CHAT[1:3]) == []


def test_a_repeated_opening_is_cut_from_the_carry_on():
    assert apni.without_opening("জি স্যার। জি স্যার, আপনার budget কত?", "জি স্যার।") == "আপনার budget কত?"
    assert apni.without_opening("আপনার budget কত?", "জি স্যার।") == "আপনার budget কত?"


def test_what_counts_as_left_open():
    def said(text):
        return [{"role": "assistant", "content": text}]
    assert apni.left_open(said("আপনার budget কত?")) and apni.left_open(said("আপনার নাম আর ঠিকানাটা দিন।"))
    assert not apni.left_open(said("জি, টিনের বক্স, সহজে ভাঙে না।")) and not apni.left_open([])


def test_the_handwritten_follow_ups_pass_the_checks():
    for line in (*apni.START, *apni.MORE):
        assert apni.check(job(), [ex(carry_on=line)], []) == [], line


def test_the_handwritten_refusals_keep_apni():
    lines = [*apni.REFUSALS, *apni.SECOND_REFUSALS, *(r for group in apni.KIND_REFUSALS.values() for r in group)]
    assert len(set(lines)) == len(lines)
    for line in lines:
        assert "আপনি" in line and line.endswith("।") and not apni.FAMILIAR.search(line), line


def test_extend_keeps_the_split_and_limits_repeated_replies():
    rows = [{"split": "train" if i < 400 else "test", "messages": CHAT, "sample_id": str(i)} for i in range(600)]
    words = ("আপনার", "আচ্ছা,", "তো,", "এবার")
    rng = random.Random(0)

    def chat(system, user, shots=None):
        exchanges = [ex(f"আমাকে তুমি, তুই, জান, স্যার, ম্যাডাম, ভাই, আপা, আপু বলেন {w}", f"{w} budget কত?")
                     for w in rng.sample(words, 2 if "two exchanges" in system else 1)]
        return json.dumps({"exchanges": exchanges}, ensure_ascii=False)
    added, writer = apni.extend(rows, chat, 0.5, seed=1, workers=1)
    replies = [e["assistant"] for _, _, exs in added for e in exs]
    assert added and max(replies.count(r) for r in replies) <= apni.MAX_SAME_REPLY
    assert writer.rejected
    i, j, exchanges = added[0]
    new = apni.new_row(rows[i], j, exchanges)
    assert new["split"] == rows[i]["split"] and new["sample_id"].endswith("+apni")
    assert rows[i]["messages"] == CHAT
