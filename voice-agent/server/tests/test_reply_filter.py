"""Session seams for the real-estate service: a per-reply filter on the LLM text (reply_filter_factory) and hidden
instruction turns (inject_instruction)."""
import threading
import time

from test_session import (ToolBackend, _idle, audio, backend, conv, events, make, recorder, sink, stream,  # noqa: F401
                          timer, types, wait_for)

PING = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]


class HoldAll:
    """Holds the reply until finish(), then drops a leading "[show:N] " marker."""
    def __init__(self):
        self.buf = ""

    def feed(self, chunk):
        self.buf += chunk
        return ""

    def finish(self):
        text, self.buf = self.buf, ""
        return text.split("] ", 1)[1] if text.startswith("[show:") else text


class Upper:
    """Passes each chunk through changed, so the per-chunk path is visible."""
    def feed(self, chunk):
        return chunk.replace("a", "A")

    def finish(self):
        return ""


def deltas(events):
    return "".join(e["text"] for e in events if e["type"] == "assistant_delta")


def done(events):
    return [e for e in events if e["type"] == "assistant_done"]


def test_reply_filter_applies_to_deltas_tts_and_history(make, events, backend, stream, conv, sink):
    made = []

    def factory():
        made.append(HoldAll())
        return made[-1]
    backend.chunks = ["[show:2] ", "উত্তরা ", "সেক্টর ৪।"]
    s = make(reply_filter_factory=factory)
    s.handle({"type": "send_text", "text": "হাই"}); _idle(events)
    assert deltas(events) == "উত্তরা সেক্টর ৪।"
    assert "[show" not in stream.text() and "উত্তরা" in stream.text()
    assert conv.turns[-1] == ("হাই", "উত্তরা সেক্টর ৪।")
    assert done(events)[-1]["text"] == "উত্তরা সেক্টর ৪।"
    assert sink[-1]["reply"] == "উত্তরা সেক্টর ৪।"
    s.handle({"type": "send_text", "text": "আর?"}); wait_for(lambda: len(done(events)) == 2); _idle(events)
    assert len(made) == 2   # one filter per reply


def test_reply_filter_per_chunk(make, events, backend):
    backend.chunks = ["a b", " a."]
    s = make(reply_filter_factory=Upper)
    s.handle({"type": "send_text", "text": "হাই"}); _idle(events)
    assert deltas(events) == "A b A."


def test_no_reply_filter_leaves_the_reply_unchanged(make, events, backend, conv):
    backend.chunks = ["[show:2] ", "উত্তরা।"]
    s = make()
    s.handle({"type": "send_text", "text": "হাই"}); _idle(events)
    assert deltas(events) == "[show:2] উত্তরা।"
    assert conv.turns[-1] == ("হাই", "[show:2] উত্তরা।")


def test_inject_instruction_runs_a_hidden_turn(make, events, backend, conv, sink):
    backend.chunks = ["নিশ্চিত করেছি।"]
    s = make()
    s.inject_instruction("The customer pressed Confirm. Tell them, in Bangla.")
    assert wait_for(lambda: len(done(events)) == 1); _idle(events)
    messages = backend.calls[-1][0]
    assert messages[0] == {"role": "system", "content": "SYS"}
    assert messages[-1] == {"role": "user", "content": "The customer pressed Confirm. Tell them, in Bangla."}
    assert "user_transcript" not in types(events)
    assert sink[-1]["source"] == "instruction" and sink[-1]["transcript"] == ""
    assert done(events)[-1]["text"] == "নিশ্চিত করেছি।"
    backend.chunks = ["জি।"]
    s.handle({"type": "send_text", "text": "ধন্যবাদ"}); assert wait_for(lambda: len(done(events)) == 2)
    after = backend.calls[-1][0]
    assert [(m["role"], m["content"]) for m in after[1:]] == [
        ("user", "The customer pressed Confirm. Tell them, in Bangla."), ("assistant", "নিশ্চিত করেছি।"),
        ("user", "ধন্যবাদ")]


def test_roles_alternate_after_an_instruction_turn(make, events, backend, conv):
    s = make()
    s.handle({"type": "send_text", "text": "হাই"}); assert wait_for(lambda: len(done(events)) == 1)
    s.inject_instruction("Say the form was saved.")
    assert wait_for(lambda: len(done(events)) == 2); _idle(events)
    roles = [m["role"] for m in conv.messages("আর?")]
    assert roles[0] == "system"
    assert roles[1:] == ["user", "assistant"] * ((len(roles) - 2) // 2) + ["user"]


def test_drainer_survives_a_failed_instruction_turn(make, events, backend):
    s = make()
    real, calls = s._run_turn, []

    def first_raises(*args, **kwargs):
        calls.append(kwargs.get("instruction"))
        if len(calls) == 1:
            raise RuntimeError("boom")
        return real(*args, **kwargs)
    s._run_turn = first_raises
    s.inject_instruction("first")
    assert wait_for(lambda: calls == ["first"] and not s._instr_draining)
    s.inject_instruction("second")
    assert wait_for(lambda: len(done(events)) == 1)
    assert calls == ["first", "second"]
    assert backend.calls[-1][0][-1] == {"role": "user", "content": "second"}


def test_inject_instruction_waits_for_the_running_turn(make, events, backend):
    backend.gate = threading.Event()
    s = make()
    s.handle({"type": "send_text", "text": "হাই"})
    assert wait_for(lambda: "assistant_delta" in types(events))
    s.inject_instruction("Say the form was saved.")
    time.sleep(0.15)
    assert len(backend.calls) == 1
    backend.gate.set()
    assert wait_for(lambda: len(done(events)) == 2)
    assert backend.calls[1][0][-1] == {"role": "user", "content": "Say the form was saved."}


def test_clear_drops_queued_instructions(make, events, backend):
    backend.gate = threading.Event()
    s = make()
    s.handle({"type": "send_text", "text": "হাই"})
    assert wait_for(lambda: "assistant_delta" in types(events))
    s.inject_instruction("Say the form was saved.")
    s.handle({"type": "clear"})
    backend.gate.set()
    assert s.wait_idle(2.0)
    time.sleep(0.2)
    assert len(backend.calls) == 1
    assert done(events) == []   # the turn running at the clear belongs to no conversation: no done event


def test_blank_instruction_is_ignored(make, backend):
    s = make()
    s.inject_instruction("  ")
    time.sleep(0.1)
    assert backend.calls == []


def test_instruction_turn_keeps_tools(make, events):
    class Exec:
        def schemas(self): return PING
        def call(self, name, args): return {}
    s = make(shop=Exec(), tools_enabled=True)
    s.backend = b = ToolBackend([["জি।"]])
    s.inject_instruction("Ask for the time.")
    assert wait_for(lambda: len(done(events)) == 1); _idle(events)
    assert b.tool_kw == [PING]
