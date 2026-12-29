import json
import threading
import time

import pytest

from voicebot.jev import intent, turn_assist
from voicebot.jev.quick_line import safe_line
from voicebot.jev.shop import SHOP
from voicebot.jev.small_models import Answer, SmallModelError
from voicebot.jev.turn_assist import CallAssist

SCHEMAS = [{"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": props}}}
           for name, props in (("search_apartments", {"location": {"type": "string"}}),
                               ("update_booking_form", {"name": {"type": "string"}}), ("end_call", {}))]
PROFILE = intent.Profile(role="agent", lookups={"search_apartments": "homes"},
                         steps={"booking": (("update_booking_form",), "a viewing")}, small_talk="", several="",
                         argument_rules="", line_rules="", names={"Uttara": ("Uttara", "উত্তরা"), "Mirpur": ("Mirpur", "মিরপুর")})
MESSAGES = [{"role": "system", "content": "prompt"}, {"role": "user", "content": "উত্তরায় ফ্ল্যাট আছে?"}]
LINE = "উত্তরায় ফ্ল্যাট দেখছি।"


class FakeModels:
    def __init__(self, next="search_apartments", p=0.95, args=None, lines=(LINE,)) -> None:
        self.answer, self.args, self.lines = (next, p), args or {"search_apartments": {"location": "Uttara"}}, list(lines)
        self.jev, self.writer = threading.Event(), threading.Event()   # hold the answer back until set
        self.jev.set(), self.writer.set()
        self.asked: list[str] = []

    def warm(self): ...

    def decide(self, model, state, questions, timeout, spend=None):
        self.jev.wait(3)
        if self.answer[0] is None:
            raise SmallModelError("HTTP 500")
        return {name: Answer(self.answer[0], self.answer[1]) if q["type"] == "choice" else Answer(None, 0.1)
                for name, q in questions.items()}

    def chat(self, model, system, user, *, max_tokens, timeout, as_json=False, spend=None):
        if as_json:
            return json.dumps(self.args)
        self.asked.append(user)
        line = self.lines.pop(0) if self.lines else ""
        self.writer.wait(3)
        return line


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end and not cond():
        time.sleep(0.01)
    assert cond()


def start(models):
    said, plans = [], []
    call = CallAssist(models, PROFILE, SCHEMAS)
    turn = call(MESSAGES, lambda text: said.append(text) or True)
    turn.plan(plans.append)
    return turn, said, plans


def tool(tool_name="search_apartments", **args):
    return [{"name": tool_name, "arguments": json.dumps(args)}]


def test_a_sure_search_is_planned_and_announced():
    turn, said, plans = start(FakeModels())
    wait_for(lambda: plans and said)
    assert plans[0]["name"] == "search_apartments" and json.loads(plans[0]["arguments"]) == {"location": "Uttara"}
    turn.tools(tool(location="Uttara"))
    time.sleep(0.05)
    assert said == [LINE]
    record = turn.record()
    assert record["next"] == "search_apartments" and record["lines"] == [LINE] and "failed" not in record


@pytest.mark.parametrize("models", [FakeModels(p=0.6), FakeModels("update_booking_form"), FakeModels("booking"),
                                    FakeModels("small_talk"), FakeModels(None)])
def test_only_a_sure_search_is_planned(models):
    _, _, plans = start(models)
    wait_for(lambda: plans)
    assert plans == [None]


def test_without_quick_replies_the_search_is_still_planned_and_no_line_is_written():
    models, plans = FakeModels(), []
    turn = CallAssist(models, PROFILE, SCHEMAS)(MESSAGES, None)
    turn.plan(plans.append)
    wait_for(lambda: plans)
    turn.tools(tool(location="Uttara"))
    time.sleep(0.05)
    assert plans[0]["name"] == "search_apartments" and models.asked == []
    assert "lines" not in turn.record() and "failed" not in turn.record()


def test_small_talk_gets_no_line():
    turn, said, plans = start(FakeModels("small_talk"))
    wait_for(lambda: plans and "line_ms" in turn.record())
    turn.tools(tool("end_call"))
    time.sleep(0.05)
    assert said == []


def test_another_tool_than_expected_gets_its_own_line():
    models = FakeModels(p=0.6, lines=[LINE, "আপনার নামটা লিখছি।"])
    models.writer.clear()
    turn, said, plans = start(models)
    wait_for(lambda: plans and models.asked)
    turn.tools(tool("update_booking_form", name="Rahim"))
    models.writer.set()
    wait_for(lambda: said)
    time.sleep(0.05)
    assert said == ["আপনার নামটা লিখছি।"] and "update_booking_form" in models.asked[1]


def test_a_later_round_may_say_one_more_line_after_a_silence_but_not_a_third(monkeypatch):
    models = FakeModels(lines=[LINE, "আরো কিছু ফ্ল্যাট দেখছি।", "মিলিয়ে দেখছি।"])
    turn, said, _ = start(models)
    wait_for(lambda: said)
    turn.tools(tool(location="Uttara"))
    time.sleep(0.05)
    assert len(said) == 1                       # the first line has only just been said
    monkeypatch.setattr(turn_assist, "SECOND_LINE_AFTER_S", 0.0)
    for _ in range(3):
        turn.tools(tool(location="Uttara"))
        time.sleep(0.05)
    wait_for(lambda: len(said) == 2)
    time.sleep(0.05)
    assert len(said) == 2


def test_the_tools_still_get_a_line_when_jev_fails():
    turn, said, plans = start(FakeModels(None))
    wait_for(lambda: plans and "line_ms" in turn.record())
    assert said == []
    turn.tools(tool(location="Uttara"))
    assert said == [LINE] and turn.record()["failed"] == ["decide"]


def test_an_ended_reply_stays_silent():
    models = FakeModels()
    models.jev.clear()
    turn, said, plans = start(models)
    turn.stop()
    models.jev.set()
    wait_for(lambda: plans)
    assert plans == [None] and said == []


@pytest.mark.parametrize("line", ["উত্তরায় ৩টি ফ্ল্যাট আছে।", "মিরপুরে ফ্ল্যাট দেখছি।", "বুকিং ঠিক করে নিচ্ছি।", "কোন বাজেট চান?",
                                  "ফ্ল্যাট পেয়েছি।", "Just a moment.", LINE, ""])
def test_unsafe_lines_are_dropped(line):
    assert safe_line(line, "উত্তরায় ফ্ল্যাট আছে?", PROFILE.names, (LINE,)) is None


def test_the_small_models_never_see_a_phone_number():
    state = intent.turn_state([{"role": "user", "content": "আমার নম্বর 01711234567"}])
    assert "01711234567" not in json.dumps(state)


def test_the_shop_profile_names_only_its_tools():
    from voicebot.shop.tools_v1 import TOOL_NAMES
    assert set(SHOP.lookups) <= set(TOOL_NAMES) and all(set(names) <= set(TOOL_NAMES) for names, _ in SHOP.steps.values())


def test_a_line_waits_for_the_llm_unless_a_tool_is_nearly_certain():
    lookups, step = dict(p=0.75, several=0.1), dict(next="booking", several=0.1)
    assert PROFILE.wants_line(intent.Decision("search_apartments", **lookups))
    assert not PROFILE.wants_line(intent.Decision("search_apartments", 0.6, 0.1))
    assert PROFILE.wants_line(intent.Decision(p=1.0, **step)) and not PROFILE.wants_line(intent.Decision(p=0.9, **step))
