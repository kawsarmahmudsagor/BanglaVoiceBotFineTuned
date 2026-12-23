import json, threading
from voicebot.llm.base import GenerationParams
from voicebot.shop.mock_shop import MockShop
from voicebot.tool_loop import MAX_ROUNDS, ToolTurn

P = GenerationParams(0.7, 0.8, 128)


class ScriptedBackend:
    """Each stream() call plays the next step: a list of text chunks, or a list of tool calls (dicts)."""
    supports_tools = True
    def __init__(self, steps):
        self.steps, self.calls, self.last_tool_calls = list(steps), [], []
    def stream(self, messages, params, stop_event, *, tools=None, tool_choice=None):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools, "tool_choice": tool_choice})
        step = self.steps.pop(0) if self.steps else ["(empty)"]
        self.last_tool_calls = [s for s in step if isinstance(s, dict)]
        for s in step:
            if isinstance(s, str):
                yield s


def call(name, args, id="c1"):
    return {"id": id, "name": name, "arguments": json.dumps(args, ensure_ascii=False)}


def test_plain_reply_needs_one_round():
    b = ScriptedBackend([["জি", " বলুন।"]]); t = ToolTurn(b, MockShop.load(), [{"t": 1}])
    assert list(t.stream([{"role": "user", "content": "হাই"}], P, threading.Event())) == ["জি", " বলুন।"]
    assert t.steps == [] and t.calls == [] and b.calls[0]["tools"] == [{"t": 1}]


def test_tool_call_then_grounded_reply():
    seen = []
    b = ScriptedBackend([[call("search_products", {"query": "শাড়ি"})], ["সিল্ক শাড়ি 2500 টাকা।"]])
    t = ToolTurn(b, MockShop.load(), [{"t": 1}], on_call=seen.append)
    out = list(t.stream([{"role": "user", "content": "শাড়ি আছে?"}], P, threading.Event()))
    assert out == ["সিল্ক শাড়ি 2500 টাকা।"]
    assert t.steps[0] == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "search_products", "arguments": '{"query": "শাড়ি"}'}}]}
    tool_msg = t.steps[1]
    assert (tool_msg["role"], tool_msg["tool_call_id"], tool_msg["name"]) == ("tool", "c1", "search_products")
    assert json.loads(tool_msg["content"])["products"][0]["product_id"] == "202"
    assert b.calls[1]["messages"][-2:] == t.steps            # the second round sees the call and its result
    assert seen[0]["name"] == "search_products" and seen[0]["arguments"] == {"query": "শাড়ি"}
    assert seen[0]["result"]["products"] and isinstance(seen[0]["ms"], int) and t.calls == seen


def test_dependent_calls_over_two_rounds():
    b = ScriptedBackend([[call("search_products", {"query": "কুর্তি"})],
                         [call("get_product_details", {"product_id": "203"}, id="c2")], ["ok"]])
    t = ToolTurn(b, MockShop.load(), [{}])
    assert list(t.stream([], P, threading.Event())) == ["ok"]
    assert [c["name"] for c in t.calls] == ["search_products", "get_product_details"] and len(t.steps) == 4


def test_bad_json_arguments_reach_the_model_as_an_error():
    b = ScriptedBackend([[{"id": "c1", "name": "get_offers", "arguments": "{oops"}], ["ok"]])
    t = ToolTurn(b, MockShop.load(), [{}])
    list(t.stream([], P, threading.Event()))
    assert "error" in json.loads(t.steps[1]["content"]) and t.calls[0]["arguments"] == "{oops"


def test_missing_call_id_gets_one():
    b = ScriptedBackend([[{"id": None, "name": "get_offers", "arguments": ""}], ["ok"]])
    t = ToolTurn(b, MockShop.load(), [{}]); list(t.stream([], P, threading.Event()))
    cid = t.steps[0]["tool_calls"][0]["id"]
    assert cid and t.steps[1]["tool_call_id"] == cid and t.steps[0]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_rounds_are_capped_and_the_last_round_forbids_tools():
    loop = [[call("get_offers", {}, id=f"c{i}")] for i in range(MAX_ROUNDS)] + [["শেষ।"]]
    b = ScriptedBackend(loop); t = ToolTurn(b, MockShop.load(), [{}])
    assert list(t.stream([], P, threading.Event())) == ["শেষ।"]
    assert len(b.calls) == MAX_ROUNDS + 1 and b.calls[-1]["tool_choice"] == "none"
    assert all(c["tool_choice"] is None for c in b.calls[:-1])


def test_stop_event_ends_before_running_tools():
    ev = threading.Event(); ev.set()
    b = ScriptedBackend([[call("cancel_order", {"order_id": "1202", "reason": "x"})], ["x"]])
    shop = MockShop.load(); t = ToolTurn(b, shop, [{}])
    assert list(t.stream([], P, ev)) == [] and t.calls == []
    assert shop.call("get_order_status", {"order_id": "1202"})["status"] == "processing"


def test_text_before_a_tool_call_is_spoken_once():
    b = ScriptedBackend([["একটু দেখছি। ", call("get_offers", {})], ["কোনো অফার নেই।"]])
    t = ToolTurn(b, MockShop.load(), [{}])
    assert "".join(t.stream([], P, threading.Event())) == "একটু দেখছি। কোনো অফার নেই।"
    assert t.steps[0]["content"] is None


def test_on_tools_names_each_round_before_it_runs():
    order = []
    class Shop:
        def call(self, name, args): order.append(("run", name)); return {"result": "ok"}
    b = ScriptedBackend([[call("a", {}), call("b", {}, id="c2")], ["শেষ।"]])
    t = ToolTurn(b, Shop(), [{}], on_tools=lambda calls: order.append(("about", [c["name"] for c in calls])))
    assert list(t.stream([], P, threading.Event())) == ["শেষ।"]
    assert order == [("about", ["a", "b"]), ("run", "a"), ("run", "b")]


def test_an_executor_can_end_the_reply_after_its_tools():
    class Shop:
        def call(self, name, args): return {"result": "bye"}
        def ends_reply(self, names): return names == ["end_call"]
    b = ScriptedBackend([["ভালো থাকবেন।", call("end_call", {})], ["again?"]])
    t = ToolTurn(b, Shop(), [{}])
    assert list(t.stream([], P, threading.Event())) == ["ভালো থাকবেন।"]
    assert len(b.calls) == 1 and [m["role"] for m in t.steps] == ["assistant", "tool"]


def test_text_after_the_tools_is_kept_apart_from_text_before_them():
    b = ScriptedBackend([["দেখছি।", call("get_offers", {})], ["অফার", " আছে।"]]); t = ToolTurn(b, MockShop.load(), [{}])
    assert "".join(t.stream([], P, threading.Event())) == "দেখছি। অফার আছে।"


def test_every_llm_request_is_noted_with_what_the_backend_reported():
    b = ScriptedBackend([[call("get_offers", {})], ["ok"]]); b.last_call = {"model": "m", "cost": 0.1}; seen = []
    t = ToolTurn(b, MockShop.load(), [{}], on_llm=seen.append)
    list(t.stream([], P, threading.Event()))
    assert seen == t.llm_calls and [c["tools"] for c in seen] == [["get_offers"], []]
    assert seen[0]["first_text_ms"] is None and isinstance(seen[1]["first_text_ms"], int) and seen[1]["cost"] == 0.1


class SlowBackend(ScriptedBackend):
    """Answers its first request only when gate is set, or when the request is dropped."""
    def __init__(self, steps):
        super().__init__(steps); self.asked = []; self.gate, self.dropped = threading.Event(), threading.Event()
    def stream(self, messages, params, stop_event, **kw):
        if not self.asked:                  # a list: the first round runs on a copy of the backend
            self.asked.append(True)
            while not self.gate.wait(0.01):
                if stop_event.is_set():
                    self.dropped.set(); return
        yield from super().stream(messages, params, stop_event, **kw)


def test_a_call_planned_first_replaces_the_first_request():
    b = SlowBackend([["শাড়ি আছে।"]]); about = []
    planned = call("search_products", {"query": "শাড়ি"}, id=None)
    t = ToolTurn(b, MockShop.load(), [{}], on_tools=about.append, first_plan=lambda done: done(planned))
    assert list(t.stream([], P, threading.Event())) == ["শাড়ি আছে।"]
    assert b.dropped.wait(2) and len(t.llm_calls) == 1       # the dropped request is not in the log
    assert t.calls[0]["planned"] is True and about == [[{"name": "search_products", "arguments": planned["arguments"]}]]
    assert t.steps[1]["tool_call_id"] == t.steps[0]["tool_calls"][0]["id"]


def test_without_a_plan_the_llm_chooses():
    b = ScriptedBackend([[call("get_offers", {})], ["আছে।"]])
    t = ToolTurn(b, MockShop.load(), [{}], first_plan=lambda done: done(None))
    assert list(t.stream([], P, threading.Event())) == ["আছে।"]
    assert t.calls[0]["name"] == "get_offers" and "planned" not in t.calls[0] and len(t.llm_calls) == 2


def test_a_plan_after_the_llm_has_answered_is_ignored():
    late = []
    b = ScriptedBackend([["জি।"]]); t = ToolTurn(b, MockShop.load(), [{}], first_plan=late.append)
    out = t.stream([], P, threading.Event())
    assert next(out) == "জি।"
    late[0](call("get_offers", {}))
    assert list(out) == [] and t.calls == []


def test_a_failing_first_request_still_raises():
    class Broken(ScriptedBackend):
        def stream(self, *a, **kw):
            raise RuntimeError("down")
            yield
    t = ToolTurn(Broken([]), MockShop.load(), [{}], first_plan=lambda done: None)
    try:
        list(t.stream([], P, threading.Event()))
    except RuntimeError as exc:
        assert str(exc) == "down"
    else:
        raise AssertionError("not raised")
