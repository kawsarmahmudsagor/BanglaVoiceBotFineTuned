import threading
import time

from reapp.agent.tools.registry import ToolSpec
from reapp.agent.tools.errors import ToolFailure
from reapp.agent.userdata import Channel, SessionUserdata
from voicebot.tools_api import ToolExecutor

from revoice.tools import UNKNOWN_TOOL_ERROR, RealEstateTools


class Recorder:
    def __init__(self) -> None:
        self.rows: list[tuple] = []

    def add(self, role, text, tool_name=None, tool_args=None) -> None:
        self.rows.append((role, text, tool_name, tool_args))


def spec(name: str, fn) -> ToolSpec:
    schema = {"type": "function", "function": {"name": name, "description": name,
                                               "parameters": {"type": "object", "properties": {}}}}
    return ToolSpec(name, schema, fn, frozenset(Channel))


def make(*specs, lock=None):
    userdata = SessionUserdata(channel=Channel.inbound_chat)
    recorder = Recorder()
    kwargs = {"booking_lock": lock} if lock is not None else {}
    return RealEstateTools(userdata, list(specs), recorder, **kwargs), userdata, recorder


def test_schemas_in_spec_order_and_is_an_executor():
    tools, _, _ = make(spec("a", lambda ud, a: "x"), spec("b", lambda ud, a: "y"))
    assert [s["function"]["name"] for s in tools.schemas()] == ["a", "b"]
    assert isinstance(tools, ToolExecutor)


def test_tools_adapter_records_transcript():
    tools, userdata, recorder = make(spec("search_apartments", lambda ud, a: f"found {a['location']}"),
                                     spec("search_offers", lambda ud, a: {"offers": ["৫% ছাড়"]}))
    assert tools.call("search_apartments", {"location": "Mirpur"}) == {"result": "found Mirpur"}
    assert tools.call("search_offers", {}) == {"result": {"offers": ["৫% ছাড়"]}}
    assert recorder.rows == [
        ("tool", "found Mirpur", "search_apartments", {"location": "Mirpur"}),
        ("tool", '{"offers": ["৫% ছাড়"]}', "search_offers", {}),
    ]


def test_tool_failure_is_recorded_as_its_error():
    def refuse(ud, a):
        raise ToolFailure("ফর্ম নেই।")
    tools, _, recorder = make(spec("book_appointment", refuse))
    assert tools.call("book_appointment", {}) == {"error": "ফর্ম নেই।"}
    assert recorder.rows == [("tool", "ফর্ম নেই।", "book_appointment", {})]


def test_unknown_tool_is_error_result():
    tools, _, recorder = make(spec("a", lambda ud, a: "x"))
    assert tools.call("nope", {"x": 1}) == {"error": UNKNOWN_TOOL_ERROR}
    assert recorder.rows == [("tool", UNKNOWN_TOOL_ERROR, "nope", {"x": 1})]


def test_bind_emit_sets_userdata_emit_and_ignores_none():
    tools, userdata, _ = make()
    got = []
    tools.bind_emit(got.append)
    userdata.emit({"type": "shortlist"})
    tools.bind_emit(None)
    userdata.emit({"type": "booking_form"})
    assert got == [{"type": "shortlist"}, {"type": "booking_form"}]


def test_booking_tools_wait_for_the_booking_lock():
    lock = threading.Lock()
    tools, _, _ = make(spec("book_appointment", lambda ud, a: "booked"),
                       spec("search_apartments", lambda ud, a: "found"), lock=lock)
    results = []
    with lock:
        assert tools.call("search_apartments", {}) == {"result": "found"}   # not a booking tool: no wait
        worker = threading.Thread(target=lambda: results.append(tools.call("book_appointment", {})))
        worker.start()
        time.sleep(0.2)
        assert results == []
    worker.join(2)
    assert results == [{"result": "booked"}]
