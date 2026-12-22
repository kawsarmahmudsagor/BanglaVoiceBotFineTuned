from reapp.agent.tools.registry import ToolSpec
from reapp.agent.userdata import Channel, SessionUserdata
from revoice.reply_filter import GOODBYE, NOT_UNDERSTOOD, ListingFocusFilter
from revoice.tools import RealEstateTools


class Recorder:
    def add(self, *a, **kw) -> None:
        pass


def make(names=("end_call",)):
    userdata = SessionUserdata(channel=Channel.inbound_chat)
    events = []
    userdata.emit = events.append
    specs = [ToolSpec(n, {"type": "function", "function": {"name": n}}, lambda ud, a: "ok", frozenset(Channel)) for n in names]
    tools = RealEstateTools(userdata, specs, Recorder())
    return ListingFocusFilter(userdata, tools), tools, events


def run(reply_filter, *chunks):
    return "".join([reply_filter.feed(c) for c in chunks] + [reply_filter.finish()])


def test_dashes_and_devanagari_are_made_speakable():
    f, _, _ = make()
    assert run(f, "সেক্টর ১৮\N{NON-BREAKING HYPHEN}এ, ৩\N{EN DASH}৪টি ", "**ফ্ল্যাট** \N{DEVANAGARI LETTER KA}") == "সেক্টর ১৮-এ, ৩-৪টি ফ্ল্যাট ক"


def test_a_goodbye_without_end_call_ends_the_call():
    f, _, events = make()
    assert run(f, "ধন্যবাদ, ভালো থাকবেন!") == "ধন্যবাদ, ভালো থাকবেন!"
    assert [e["type"] for e in events] == ["end_call"]


def test_a_reply_that_still_asks_something_does_not_end_the_call():
    f, _, events = make()
    run(f, "ভালো থাকবেন। আর কিছু লাগবে?")
    assert events == []


def test_a_farewell_after_an_action_does_not_hang_up():
    f, tools, events = make(names=("end_call", "schedule_followup"))
    tools.call("schedule_followup", {})
    run(f, "পরে কথা হবে। ভালো থাকবেন!")   # the caller has not agreed to the time yet
    assert events == []


def test_no_hang_up_when_the_call_has_no_end_call_tool():
    f, _, events = make(names=())
    run(f, "ভালো থাকবেন!")
    assert events == []


def test_end_call_alone_gets_a_goodbye_and_an_empty_reply_a_line():
    f, tools, _ = make()
    tools.call("end_call", {})
    assert run(f) == GOODBYE
    assert run(make()[0]) == NOT_UNDERSTOOD


def test_end_call_alone_ends_the_reply():
    assert RealEstateTools.ends_reply(["end_call"])
    assert not RealEstateTools.ends_reply(["search_apartments", "end_call"]) and not RealEstateTools.ends_reply([])
