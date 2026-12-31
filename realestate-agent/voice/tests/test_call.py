import sys
import threading
from types import SimpleNamespace
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from reapp.agent.booking import ALREADY_BOOKED
from reapp.services.phone_numbers import bd_mobile_local
from reapp.repositories import booking_repo
from reapp.services import agent_config_service

from dbdata import (booking_count, client_row, conversation_row, delete_rows, first_property, make_lead,
                    message_rows, schedule_row, unused_test_phone)
from fakes import SLOT_PROMPT, FakeCallSession
from revoice import call as call_module
from revoice.app import CloseCall
from revoice.auth import Ticket
from revoice.call import BAD_CALL_TEXT, CallController
from revoice.persist import MetricsDispatcher
from revoice.slots import Slot
from revoice.tools import RealEstateTools

_conversations: list = []
_clients: list = []
_calls: list = []


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    for c in _calls:
        c.end("test_cleanup")
    for c in _calls:
        if c.userdata is not None:
            _conversations.append(c.userdata.conversation_id)
            _clients.append(c.userdata.client_id)
    delete_rows(_conversations, _clients)
    _conversations.clear()
    _clients.clear()
    _calls.clear()


class Call:
    def __init__(self, channel="inbound", call_schedule_id=None, *, session=None, metrics=None, **kwargs) -> None:
        self.session = FakeCallSession() if session is None else session
        self.emitted: list = []
        self.session.attach(self.emitted.append, self.emitted.append)   # as app.py does before the controller
        self.metrics = MetricsDispatcher() if metrics is None else metrics
        ticket = Ticket(channel=channel, visitor_id=uuid.uuid4() if channel == "inbound" else None,
                        call_schedule_id=call_schedule_id)
        self.controller = CallController(Slot(id=0, session=self.session, version=1, state="in_call"), ticket,
                                         self.emitted.append, metrics=self.metrics, **kwargs)
        _calls.append(self.controller)

    def start_call(self) -> dict:
        return next(c for c in self.session.commands if c["type"] == "start_call")

    def events(self, kind: str) -> list[dict]:
        return [e for e in self.emitted if isinstance(e, dict) and e.get("type") == kind]

    def closes(self) -> list:
        return [e for e in self.emitted if isinstance(e, CloseCall)]


def wait_for(cond, timeout=3.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def future_time() -> str:
    day = datetime.now(timezone.utc) + timedelta(days=3)
    return day.strftime("%Y-%m-%dT11:00:00")


def lead_call(name="রহিম") -> Call:
    client_id, entry_id = make_lead(name)
    _clients.append(client_id)
    return Call("coldcall", entry_id)


def form_in_review(c: Call) -> str:
    """Fills the inbound call's booking form by voice up to the read-back; returns the form_id."""
    tools = c.session.shop
    c.controller.userdata.shown_listings[1] = first_property()
    result = tools.call("update_booking_form", {"listing_number": 1, "proposed_datetime": future_time(),
                                                "full_name": "করিম", "phone": unused_test_phone()})
    assert "result" in result, result
    pending = c.controller.userdata.pending_booking
    assert pending.state.value == "review"
    return pending.form_id


def agree(c: Call) -> None:
    """The caller hears the form (at 11) read back and says yes."""
    phone = bd_mobile_local(c.controller.userdata.pending_booking.phone)
    c.session.play({"type": "assistant_done", "text": f"সকাল ১১টায় আসছেন, নম্বর {phone}, ঠিক আছে তো?", "interrupted": False,
                    "heard": None})
    c.session.play({"type": "user_transcript", "text": "হ্যাঁ", "turn_id": 2})


def test_inbound_start_uses_clip_with_text_fallback():
    c = Call()
    c.controller.start()
    cmd = c.start_call()
    config = agent_config_service.load()
    assert cmd["greeting_mode"] == "clip"
    assert config.agency_name in cmd["greeting_text"] and config.assistant_name in cmd["greeting_text"]
    assert conversation_row(c.controller.userdata.conversation_id).channel == "inbound_chat"


def test_inbound_clip_that_is_not_a_greeting_gives_way_to_the_template():
    # Fish S2 Pro has no salam clip for the saved voice: its default reference is a long monologue, not an opening line.
    c = Call()
    c.session.stream = SimpleNamespace(greeting=lambda: ("এই পুরা পেজের মধ্যে দেখুন এই লোক যতটুকু জায়গা নিছে।", "ref.wav"))
    c.controller.start()
    cmd = c.start_call()
    assert cmd["greeting_mode"] == "text"
    assert agent_config_service.load().assistant_name in cmd["greeting_text"]


@pytest.mark.parametrize("text", ["আসসালামু আলাইকুম, আমি সোনিয়া। বলুন?", "“আস্\u200cসালামু আলাইকুম”", "— হ্যালো!",
                                  "Hello, I am Sonya"])
def test_inbound_clip_that_greets_is_played(text):
    c = Call()
    c.session.stream = SimpleNamespace(greeting=lambda: (text, "ref.wav"))
    c.controller.start()
    assert c.start_call()["greeting_mode"] == "clip"


def test_config_with_the_output_format_is_emitted_before_the_greeting():
    c = Call()
    c.controller.start()
    configs = c.events("config")
    assert configs == [{"type": "config", "output_format": c.session.audio.output_format}]
    assert configs[0]["output_format"]["sample_rate"] == 32000
    assert "defaults" not in configs[0]   # no prompts to a visitor


def test_coldcall_start_synthesizes_personal_greeting():
    c = lead_call("রহিম")
    c.controller.start()
    cmd = c.start_call()
    assert cmd["greeting_mode"] == "text" and "রহিম" in cmd["greeting_text"]
    entry = schedule_row(c.controller.ticket.call_schedule_id)
    assert entry.answered_at is not None and entry.status == "in_progress"


def test_prompt_set_on_session():
    c = lead_call("রহিম")
    c.controller.start()
    assert "রহিম" in c.session.system_prompt and "cold call" in c.session.system_prompt
    assert isinstance(c.session.shop, RealEstateTools) and c.session.tools_enabled
    names = {s["function"]["name"] for s in c.session.shop.schemas()}
    assert {"confirm_interest", "schedule_followup", "end_call", "book_appointment"} <= names
    assert "reschedule_viewing" not in names                   # no booked viewing
    # Tool events reach the browser through the session's emit.
    c.controller.userdata.emit({"type": "shortlist", "items": []})
    assert c.events("shortlist") == [{"type": "shortlist", "items": []}]


def test_inbound_prompt_has_no_lead_tools():
    c = Call()
    c.controller.start()
    names = {s["function"]["name"] for s in c.session.shop.schemas()}
    assert "confirm_interest" not in names and "search_apartments" in names


def test_unknown_call_schedule_is_bad_call():
    c = Call("coldcall", uuid.uuid4())
    c.controller.start()
    assert c.events("error") == [{"type": "error", "code": "bad_call", "message": BAD_CALL_TEXT}]
    assert [(x.code, x.reason) for x in c.closes()] == [(4400, "bad_call")]
    assert "start_call" not in c.session.types() and c.session.shop is None


def test_outbound_ticket_without_schedule_is_bad_call():
    c = Call("followup", None)
    c.controller.start()
    assert c.events("error")[0]["code"] == "bad_call"


def test_session_commands_are_forwarded_and_others_refused():
    c = Call()
    c.controller.start()
    for kind in ("start_listening", "stop_listening", "stop_speaking", "playback_started", "playback_cut"):
        c.controller.on_command({"type": kind})
    c.controller.on_command({"type": "send_text", "text": "হ্যালো"})
    c.controller.on_command({"type": "ping"})
    c.controller.on_command({"type": "hello"})
    assert c.session.types()[-6:] == ["start_listening", "stop_listening", "stop_speaking", "playback_started",
                                      "playback_cut", "send_text"]
    assert c.events("error")[-1]["code"] == "bad_command"


def test_viewing_command_sets_the_viewed_listing_and_its_prompt_note():
    c = Call()
    c.controller.start()
    base = c.session.system_prompt
    prop = first_property()
    c.controller.on_command({"type": "viewing", "property_id": prop["id"]})
    assert str(c.controller.userdata.viewing_property_id) == prop["id"]
    assert c.session.system_prompt.startswith(base) and "currently viewing listing #1" in c.session.system_prompt
    assert prop["title"] in c.session.system_prompt
    # Leaving the page drops the note again; a second listing replaces, never stacks.
    c.controller.on_command({"type": "viewing", "property_id": ""})
    assert c.controller.userdata.viewing_property_id is None
    assert c.session.system_prompt == base
    c.controller.on_command({"type": "viewing", "property_id": prop["id"]})
    c.controller.on_command({"type": "viewing", "property_id": prop["id"]})
    assert c.session.system_prompt.count("currently viewing") == 1
    assert not c.events("error")


def test_viewing_command_with_a_bad_id_clears_the_note_quietly():
    c = Call()
    c.controller.start()
    base = c.session.system_prompt
    c.controller.on_command({"type": "viewing", "property_id": "not-a-uuid"})
    c.controller.on_command({"type": "viewing"})
    assert c.controller.userdata.viewing_property_id is None
    assert c.session.system_prompt == base and not c.events("error")


def test_commands_before_start_or_after_end_are_ignored():
    c = Call()
    c.controller.on_command({"type": "send_text", "text": "হ্যালো"})
    c.controller.start()
    c.controller.end("disconnect")
    c.controller.on_command({"type": "send_text", "text": "হ্যালো"})
    assert "send_text" not in c.session.types()


def test_booking_form_submit_roundtrip():
    c = Call()
    c.controller.start()
    c.controller.userdata.shown_listings[1] = first_property()
    c.session.shop.call("update_booking_form", {"listing_number": 1, "proposed_datetime": future_time()})
    form_id = c.controller.userdata.pending_booking.form_id
    c.controller.on_command({"type": "booking_form_submit", "values": {"form_id": form_id, "full_name": "করিম",
                                                                       "phone": "12345"}})
    bad = c.events("booking_form_result")[-1]
    assert bad["ok"] is False and set(bad["errors"]) == {"phone"}
    assert c.session.instructions == []                  # errors are shown on the form, not spoken
    c.controller.on_command({"type": "booking_form_submit", "values": {"form_id": form_id, "full_name": "করিম",
                                                                       "phone": unused_test_phone()}})
    assert c.events("booking_form_result")[-1] == {"type": "booking_form_result", "ok": True, "errors": {}}
    assert c.events("booking_form")[-1]["form"]["state"] == "review"
    assert len(c.session.instructions) == 1
    said = c.session.instructions[0]
    assert said.startswith("The customer filled in their name and phone number on the booking form.")
    assert "Read back" in said and said.endswith("Say it in Bangla.")
    c.controller.on_command({"type": "booking_form_submit", "values": {"form_id": "stale"}})
    assert c.events("booking_form_result")[-1]["ok"] is False
    assert len(c.session.instructions) == 1


def test_booking_form_confirm_books_and_edit_reopens():
    c = Call()
    c.controller.start()
    form_id = form_in_review(c)
    c.controller.on_command({"type": "booking_form_edit", "values": {"form_id": form_id}})
    assert c.events("booking_form_result")[-1]["ok"] is True
    assert c.controller.userdata.pending_booking.state.value == "collecting"
    assert c.session.instructions == []                  # an edit says nothing, as before
    c.controller.on_command({"type": "booking_form_confirm", "values": {"form_id": form_id}})
    assert c.events("booking_form_result")[-1]["ok"] is False          # not in review any more
    c.session.shop.call("update_booking_form", {"full_name": "করিম"})  # complete again -> review
    c.controller.on_command({"type": "booking_form_confirm", "values": {"form_id": form_id}})
    assert c.events("booking_form_result")[-1] == {"type": "booking_form_result", "ok": True, "errors": {}}
    assert c.controller.userdata.pending_booking.state.value == "booked"
    assert booking_count(c.controller.userdata.client_id) == 1
    assert len(c.session.instructions) == 1
    said = c.session.instructions[0]
    assert said.startswith("The customer pressed Confirm on the booking form. Booked a viewing")
    assert "Don't call book_appointment." in said
    c.controller.end("disconnect")
    rows = message_rows(c.controller.userdata.conversation_id)
    assert ("tool", "book_appointment") in [(r[1], r[3]) for r in rows]


def test_booking_form_submit_during_reply_books_once(monkeypatch):
    """The LLM's book_appointment (on the session's turn thread, mid-reply) and the browser's submit and Confirm (on
    the command worker) are serialized: one bookings row, and the form commands wait for the booking to finish."""
    c = Call()
    c.controller.start()
    form_id = form_in_review(c)
    agree(c)
    inside, release = threading.Event(), threading.Event()
    real_create = booking_repo.create

    def slow_create(*args, **kwargs):
        inside.set()
        release.wait(5)
        return real_create(*args, **kwargs)
    monkeypatch.setattr(booking_repo, "create", slow_create)

    reply = threading.Thread(target=lambda: c.session.shop.call("book_appointment", {}), name="turn")
    reply.start()
    assert inside.wait(3)
    values = {"form_id": form_id, "full_name": "করিম", "phone": unused_test_phone()}
    commands = threading.Thread(target=lambda: (
        c.controller.on_command({"type": "booking_form_submit", "values": values}),
        c.controller.on_command({"type": "booking_form_confirm", "values": {"form_id": form_id}})))
    commands.start()
    time.sleep(0.3)
    assert c.events("booking_form_result") == []      # waiting for the booking lock
    release.set()
    reply.join(5)
    commands.join(5)
    results = c.events("booking_form_result")
    assert [r["ok"] for r in results] == [False, False]
    assert results[0]["errors"] == {"form": ALREADY_BOOKED}
    assert booking_count(c.controller.userdata.client_id) == 1
    assert c.session.instructions == []                  # the LLM's own reply tells them


def test_end_is_idempotent_and_finalizes():
    c = Call()
    c.controller.start()
    c.session.play({"type": "assistant_done", "text": "আসসালামু আলাইকুম!", "interrupted": False, "heard": None})
    c.metrics({"turn_id": 1, "transcript": "মিরপুরে ফ্ল্যাট খুঁজছি", "reply": "কত বাজেট?", "heard": None})
    c.session.play({"type": "assistant_done", "text": "কত বাজেট?", "interrupted": False, "heard": None})
    c.controller.end("disconnect")
    conversation_id = c.controller.userdata.conversation_id
    first = conversation_row(conversation_id)
    c.controller.end("timeout")
    again = conversation_row(conversation_id)
    assert [r[1:3] for r in message_rows(conversation_id)] == [
        ("assistant", "আসসালামু আলাইকুম!"), ("user", "মিরপুরে ফ্ল্যাট খুঁজছি"), ("assistant", "কত বাজেট?")]
    assert first.status == "ended" and first.ended_at is not None and first.message_count == 3
    assert (again.ended_at, again.message_count) == (first.ended_at, 3)
    assert c.session.types()[-3:] == ["stop_listening", "stop_speaking", "clear"]
    assert c.session.shop is None and not c.session.tools_enabled
    assert c.session.system_prompt == SLOT_PROMPT and c.session.reply_filter_factory is None
    c.metrics({"turn_id": 2, "transcript": "late", "reply": "late"})   # the dispatcher no longer feeds this call
    assert len(message_rows(conversation_id)) == 3


def test_coldcall_end_marks_completed_and_saves_last_search():
    c = lead_call()
    c.controller.start()
    c.controller.userdata.last_search = {"location": "Mirpur 12"}
    c.controller.end("disconnect")
    entry = schedule_row(c.controller.ticket.call_schedule_id)
    assert entry.status == "completed" and entry.completed_at is not None
    assert entry.outcome == "call ended (disconnect)"
    assert client_row(c.controller.userdata.client_id).preferred_location == "Mirpur 12"


def run_start_ended_midway(monkeypatch, c: Call, name: str) -> None:
    """Runs c's start with call_module.<name> held until end("start_timeout") has run."""
    gate = threading.Event()
    real = getattr(call_module, name)

    def held(*args, **kwargs):
        gate.wait(5)
        return real(*args, **kwargs)
    monkeypatch.setattr(call_module, name, held)
    starter = threading.Thread(target=c.controller.start)
    starter.start()
    time.sleep(0.1)
    c.controller.end("start_timeout")
    gate.set()
    starter.join(5)
    assert not starter.is_alive()


def test_start_ended_while_resolving_writes_nothing(monkeypatch):
    c = lead_call()
    run_start_ended_midway(monkeypatch, c, "resolve_call")
    assert c.session.commands == [] and c.session.shop is None and c.session.system_prompt == SLOT_PROMPT
    assert c.controller.userdata is None
    entry = schedule_row(c.controller.ticket.call_schedule_id)
    assert entry.status == "dispatched" and entry.answered_at is None


def test_late_start_after_end_does_not_touch_the_slot(monkeypatch):
    c = lead_call()
    run_start_ended_midway(monkeypatch, c, "mark_answered")
    assert c.session.commands == [] and c.session.shop is None and c.session.system_prompt == SLOT_PROMPT
    assert conversation_row(c.controller.userdata.conversation_id).status == "ended"
    assert schedule_row(c.controller.ticket.call_schedule_id).status == "completed"


def test_end_call_closes_after_done():
    c = Call()
    c.controller.start()
    c.session.play({"type": "assistant_done", "text": "আসসালামু আলাইকুম!", "interrupted": False, "heard": None})
    assert c.session.shop.call("end_call", {"reason": "goodbye"}) == {"result": "কল শেষ করা হচ্ছে।"}
    assert c.events("end_call") == [{"type": "end_call", "reason": "goodbye"}]
    time.sleep(0.2)
    assert c.closes() == []                              # the goodbye is still playing
    c.session.play({"type": "assistant_done", "text": "ধন্যবাদ!", "interrupted": False, "heard": None})
    assert wait_for(lambda: c.closes())
    assert [(x.code, x.reason) for x in c.closes()] == [(1000, "end_call")]
    assert c.emitted.index(c.events("end_call")[0]) < c.emitted.index(c.closes()[0])


def test_end_call_closes_after_the_wait_without_done():
    c = Call(end_call_wait_s=0.2)
    c.controller.start()
    c.session.shop.call("end_call", {})
    assert wait_for(lambda: c.closes(), timeout=2)
    assert c.closes()[0].code == 1000


def test_answered_retry_runs_before_the_call_is_completed(monkeypatch):
    real, calls = call_module.mark_answered, []

    def first_fails(schedule_id):
        calls.append(schedule_id)
        if len(calls) == 1:
            raise RuntimeError("database is down")
        return real(schedule_id)
    monkeypatch.setattr(call_module, "mark_answered", first_fails)
    c = lead_call()
    c.controller.start()
    c.controller.end("disconnect")
    entry = schedule_row(c.controller.ticket.call_schedule_id)
    assert len(calls) == 2
    assert entry.answered_at is not None and entry.status == "completed" and entry.completed_at is not None


def test_commands_after_end_inject_nothing():
    c = Call()
    c.controller.start()
    c.controller.end("disconnect")
    c.controller.on_command({"type": "booking_form_submit", "values": {}})
    assert c.session.instructions == []


def cards() -> dict[int, dict]:
    return {1: {"id": str(uuid.uuid4()), "title": "Mirpur Studio", "price": 15000},
            2: {"id": str(uuid.uuid4()), "title": "Uttara Sector 4 Flat", "price": 22000}}


def run_filter(c: Call, chunks: list[str]) -> str:
    reply_filter = c.session.reply_filter_factory()
    return "".join(reply_filter.feed(chunk) for chunk in chunks) + reply_filter.finish()


def test_show_marker_is_stripped_and_focuses_its_listing():
    c = Call()
    c.controller.start()
    c.controller.userdata.shown_listings.update(cards())
    out = run_filter(c, ["[sh", "ow:২] উত্তরা", " সেক্টর ৪-এর ফ্ল্যাটটি।"])
    assert out == "উত্তরা সেক্টর ৪-এর ফ্ল্যাটটি।" and "[" not in out
    assert [e["card"]["title"] for e in c.events("listing_focus")] == ["Uttara Sector 4 Flat"]
    c.metrics({"turn_id": 1, "transcript": "দ্বিতীয়টার কথা বলেন", "reply": out, "heard": None})
    c.controller.end("disconnect")
    rows = message_rows(c.controller.userdata.conversation_id)
    assert not any("[show" in (r[2] or "") for r in rows)


def test_no_focus_after_a_screen_tool_in_the_reply():
    c = Call()
    c.controller.start()
    c.controller.userdata.shown_listings.update(cards())
    reply_filter = c.session.reply_filter_factory()
    c.session.shop.call("update_booking_form", {"listing_number": 9})   # a screen tool in this reply
    assert reply_filter.feed("[show:2] উত্তরা।") + reply_filter.finish() == "উত্তরা।"
    assert c.events("listing_focus") == []


def test_reply_naming_one_listing_focuses_it_without_a_marker():
    c = Call()
    c.controller.start()
    c.controller.userdata.shown_listings.update(cards())
    assert run_filter(c, ["Mirpur Studio টা ", "ভালো।"]) == "Mirpur Studio টা ভালো।"
    assert [e["card"]["title"] for e in c.events("listing_focus")] == ["Mirpur Studio"]


def test_hang_up_speaks_the_line_then_closes():
    c = Call()
    c.controller.start()
    c.session.play({"type": "assistant_done", "text": "আসসালামু আলাইকুম!", "interrupted": False, "heard": None})
    c.session.commands.clear()
    c.controller.hang_up("দুঃখিত, এখন কলটি শেষ করতে হচ্ছে।", "model_switch")
    assert c.session.types() == ["stop_listening", "stop_speaking", "start_call"]
    assert c.session.commands[-1] == {"type": "start_call", "greeting_mode": "text",
                                      "greeting_text": "দুঃখিত, এখন কলটি শেষ করতে হচ্ছে।"}
    time.sleep(0.2)
    assert c.closes() == []                              # the line is still playing
    c.session.play({"type": "assistant_done", "text": "দুঃখিত, এখন কলটি শেষ করতে হচ্ছে।", "interrupted": False,
                    "heard": None})
    assert wait_for(lambda: c.closes())
    assert [(x.code, x.reason) for x in c.closes()] == [(4000, "model_switch")]


def test_hang_up_before_the_call_is_live_just_closes():
    c = Call()
    c.controller.hang_up("x", "model_switch")
    assert c.session.commands == [] and [(x.code, x.reason) for x in c.closes()] == [(4000, "model_switch")]


# ---------- final review: what reaches the browser, typed text mid-reply, a freed slot ----------

def test_only_public_events_reach_the_browser():
    c = Call()
    c.controller.start()
    for event in ({"type": "tool_call", "turn_id": 1, "name": "search_properties", "args": {"q": "x"},
                   "result": "secret"},
                  {"type": "metrics", "turn_id": 1, "spans": {}},
                  {"type": "assistant_words", "turn_id": 1, "word_s": None, "end_s": 1.0},
                  {"type": "rag_sources", "turn_id": 1, "sources": []},
                  {"type": "status", "state": "thinking"},
                  {"type": "assistant_delta", "text": "জি"}):
        c.session.play(event)
    kinds = [e.get("type") for e in c.emitted if isinstance(e, dict)]
    assert "tool_call" not in kinds and "metrics" not in kinds and "assistant_words" not in kinds
    assert "rag_sources" not in kinds
    assert kinds[-2:] == ["status", "assistant_delta"]


def test_a_session_busy_error_is_not_the_no_free_slot_busy():
    c = Call()
    c.controller.start()
    c.session.play({"type": "error", "code": "busy", "message": "A reply is already in progress. Press Stop first."})
    assert c.events("error")[-1] == {"type": "error", "code": "reply_in_progress",
                                     "message": call_module.REPLY_IN_PROGRESS_TEXT}


def test_send_text_while_the_agent_speaks_stops_the_reply_first():
    c = Call()
    c.controller.start()
    c.session.play({"type": "status", "state": "speaking"})
    c.session.commands.clear()
    c.controller.on_command({"type": "send_text", "text": "থামুন"})
    assert c.session.types() == ["stop_speaking", "send_text"]
    assert c.session.idle_waits == ["stop_speaking"]
    c.session.play({"type": "status", "state": "listening"})
    c.session.commands.clear()
    c.controller.on_command({"type": "send_text", "text": "আবার"})
    assert c.session.types() == ["send_text"]   # nothing to stop


def test_playback_cut_keeps_only_a_prefix_of_what_was_sent():
    c = Call()
    c.controller.start()
    c.session.play({"type": "assistant_start", "turn_id": 3})
    c.session.play({"type": "assistant_segment", "turn_id": 3, "text": "এক।", "at_s": 0.0})
    c.session.play({"type": "assistant_segment", "turn_id": 3, "text": " দুই। ", "at_s": 1.0})

    def cut(heard, turn_id=3):
        c.controller.on_command({"type": "playback_cut", "turn_id": turn_id, "heard": heard})
        return c.session.commands[-1]["heard"]

    assert cut("এক।  দুই।") == "এক। দুই।"                       # whitespace normalised, the whole text
    assert cut("এক।") == "এক।"
    assert cut("এক। দুই। আমি বিনামূল্যে ফ্ল্যাট দেব।") == "এক। দুই।"   # forged words dropped
    assert cut("এক। তিন।") == "এক।"
    assert cut("মিথ্যা") == ""
    assert cut("এক।", turn_id=2) == ""                           # not the turn that was sent


def test_end_waits_for_the_session_after_clearing_it():
    c = Call()
    c.controller.start()
    c.controller.end("disconnect")
    assert c.session.idle_waits == ["stop_speaking", "clear"]
    assert c.controller.slot.needs_rebuild is False


def test_a_session_that_does_not_settle_is_rebuilt_not_reused():
    c = Call()
    c.controller.start()
    c.session.idle = False
    c.controller.end("disconnect")
    assert c.controller.slot.needs_rebuild is True


class _SlowBackend:
    """The first words, then holds the reply until it is stopped, and takes a while to wind down (a slow LLM)."""
    name, model_label = "fake", "fake-model"

    def stream(self, messages, params, stop_event):
        yield "দক্ষিণখানের প্রজেক্টটা দেখুন। "
        while not stop_event.wait(0.01):
            pass
        time.sleep(0.3)

    def start(self):
        pass

    def close(self):
        pass


class _Stream:
    def __init__(self):
        self.it, self.stopped = iter(()), False
        self.engine = SimpleNamespace(voice=None)

    def feed(self, x):
        self.it, self.stopped = (iter([x]) if isinstance(x, str) else x), False

    def stop(self):
        self.stopped = True


class _Audio:
    output_format = {"sample_rate": 24000, "channels": 1, "encoding": "pcm_s16le"}

    def __init__(self):
        self.recorder = SimpleNamespace(abort=lambda: None)

    def mute_input(self, muted):
        pass

    def cut(self):
        pass

    def set_sink(self, sink):
        pass

    def on_client_audio(self, data):
        pass

    def play(self, stream, on_first_audio, on_sentence=None, on_words=None):
        first = True
        for chunk in stream.it:
            if on_sentence:
                on_sentence(chunk, 0.0)
            if first:
                on_first_audio()
                first = False
            if stream.stopped:
                break
        return None


class _SpyDispatcher(MetricsDispatcher):
    def __init__(self):
        super().__init__()
        self.records: list[dict] = []

    def __call__(self, record):
        self.records.append(record)
        super().__call__(record)


def test_a_call_ended_mid_reply_leaves_nothing_for_the_next_call_on_the_slot(monkeypatch):
    try:
        import soundfile  # noqa: F401
    except ImportError:   # a PC venv: the session imports it for greeting clips, which this test never reads
        monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace())
    from voicebot.conversation import Conversation
    from voicebot.llm.base import GenerationParams
    from voicebot.session import VoiceSession

    metrics = _SpyDispatcher()
    session = VoiceSession(backend=_SlowBackend(), audio=_Audio(), stream=_Stream(),
                           conversation=Conversation(SLOT_PROMPT, 10), params=GenerationParams(0.7, 0.8, 256),
                           voice="v", voices=["v"], info={}, metrics_sink=metrics, ack_timeout=0.05)
    try:
        first = Call(session=session, metrics=metrics)
        first.controller.start()
        assert wait_for(lambda: first.events("assistant_done"))   # the greeting
        first.controller.on_command({"type": "send_text", "text": "মিরপুরে ফ্ল্যাট আছে?"})
        assert wait_for(lambda: first.events("assistant_delta"))
        first.controller.end("disconnect")                      # mid-reply
        session.detach()
        old_done = len(first.events("assistant_done"))

        second = Call(session=session, metrics=metrics)          # the slot's next call, at once
        second.controller.start()
        assert wait_for(lambda: second.events("assistant_done"))   # its greeting started and finished
        assert [e["code"] for e in second.events("error")] == []    # start_call was not refused
        leaked = [e for e in second.emitted if "মিরপুরে" in str(e) or "দক্ষিণখান" in str(e)]
        assert leaked == []
        assert len(first.events("assistant_done")) == old_done     # the stopped reply's done went nowhere
        assert session.conversation.turns == []                      # the new call's history: its greeting only
        assert [m["role"] for m in session.conversation.messages("x")] == ["system", "assistant", "user"]
        rows = message_rows(first.controller.userdata.conversation_id)
        assert ("user", "মিরপুরে ফ্ল্যাট আছে?") in [r[1:3] for r in rows]   # what the caller asked last is kept
        second.controller.end("disconnect")
        rows = message_rows(second.controller.userdata.conversation_id)
        assert [r[1] for r in rows] == ["assistant"]
    finally:
        session.close()


class FakeReader:
    def __init__(self) -> None:
        self.awaiting: list[bool] = []

    def fix(self, text, audio, awaiting):
        self.awaiting.append(awaiting)
        return text.replace("১২৩", "01712345678")


def test_spoken_numbers_go_through_the_phone_reader_and_the_turn_end_waits_longer_for_them():
    reader = FakeReader()
    c = Call(phone_reader=reader)
    recorder = c.session.audio.recorder = SimpleNamespace(post_speech_silence_duration=0.6)
    c.controller.start()
    assert c.session.transcript_hook("নম্বর ১২৩", None) == "নম্বর 01712345678"
    c.session.play({"type": "assistant_done", "text": "আপনার মোবাইল নম্বরটি বলবেন?", "heard": None})
    assert recorder.post_speech_silence_duration == call_module.PHONE_SILENCE_S
    c.session.transcript_hook("শূন্য এক", None)
    assert reader.awaiting == [False, True]
    c.session.play({"type": "assistant_done", "text": "কোন দিন আসবেন?", "heard": None})
    assert recorder.post_speech_silence_duration == 0.6
    c.session.play({"type": "assistant_done", "text": "ফোন নম্বরটি বলবেন?", "heard": None})
    c.controller.end("client_closed")
    assert recorder.post_speech_silence_duration == 0.6 and c.session.transcript_hook is None


def test_a_name_given_early_is_kept_for_the_booking_form():
    c = Call()
    c.controller.start()
    c.session.play({"type": "user_transcript", "text": "আমার নাম রহিম উদ্দিন, উত্তরায় বাসা খুঁজছি", "turn_id": 1})
    assert c.controller.userdata.customer_name == "রহিম উদ্দিন"
    c.session.play({"type": "user_transcript", "text": "আমার নাম করিম।", "turn_id": 2})
    assert c.controller.userdata.customer_name == "রহিম উদ্দিন"   # later changes go through the form


def test_the_call_prompt_is_warmed_while_the_greeting_plays():
    c = Call()
    c.controller.start()
    prompt, tools = c.session.warmed
    assert prompt == c.session.system_prompt != SLOT_PROMPT and isinstance(tools, RealEstateTools)


def test_the_last_turn_is_saved_although_its_record_comes_after_the_reply():
    c = Call()
    c.controller.start()
    c.session.play({"type": "assistant_done", "text": "আসসালামু আলাইকুম!", "interrupted": False, "heard": None})
    c.session.shop.call("end_call", {"reason": "goodbye"})

    def record_then_idle(timeout):
        if c.session.idle_waits == []:
            c.metrics({"turn_id": 1, "transcript": "না, আর কিছু লাগবে না", "reply": "ভালো থাকবেন!", "heard": None})
        c.session.idle_waits.append("waited")
        return True
    c.session.wait_idle = record_then_idle
    c.controller.end("end_call")
    rows = [r[1:3] for r in message_rows(c.controller.userdata.conversation_id)]
    assert rows[1] == ("user", "না, আর কিছু লাগবে না") and rows[2][0] == "tool" and rows[3] == ("assistant", "ভালো থাকবেন!")


def test_a_call_leaves_its_log(tmp_path):
    from revoice.call_log import CallLog
    c = Call(call_log=CallLog(tmp_path))
    c.controller.start()
    c.session.play({"type": "assistant_done", "text": "আসসালামু আলাইকুম", "interrupted": False, "heard": None})
    c.metrics({"turn_id": 1, "source": "voice", "transcript": "হ্যালো", "reply": "জি বলুন"})
    c.controller.end("disconnect")
    [path] = (tmp_path / "turns").iterdir()
    text = path.read_text(encoding="utf-8")
    assert str(c.controller.userdata.conversation_id) in path.name
    assert "greeting:" in text and 'Customer: "হ্যালো"' in text and "=== Call summary" in text


def test_the_call_is_recorded_beside_its_transcript(tmp_path):
    call = Call(conversations_dir=tmp_path)
    call.controller.start()
    recording = call.session.audio.recording
    recording.mic(bytes(3200))
    call.metrics({"transcript": "হ্যালো", "reply": "জি বলুন"})
    recording.bot(bytes(6400), 32000)
    call.controller.end("disconnect")
    (text,), (sound,) = tmp_path.glob("*.txt"), tmp_path.glob("*.flac")
    assert sound.stem == text.stem and str(call.controller.userdata.conversation_id) in sound.stem
    assert call.session.audio.recording is None   # the slot's next call has its own
    assert len(list(tmp_path.iterdir())) == 2


def test_no_recording_when_switched_off(tmp_path):
    call = Call(conversations_dir=tmp_path, save_audio=False)
    call.controller.start()
    assert getattr(call.session.audio, "recording", None) is None


# ---------- a booking needs a yes; silent callers; errors ----------

def test_the_agent_books_only_after_a_heard_read_back_and_a_yes():
    c = Call()
    c.controller.start()
    form_in_review(c)
    assert "error" in c.session.shop.call("book_appointment", {})
    phone = bd_mobile_local(c.controller.userdata.pending_booking.phone)
    text = f"সকাল ১১টায় আসছেন, নম্বর {phone}, ঠিক আছে তো?"
    c.session.play({"type": "assistant_done", "text": text, "interrupted": True, "heard": "সকাল ১১টায়"})
    c.session.play({"type": "user_transcript", "text": "হ্যাঁ", "turn_id": 2})
    assert "error" in c.session.shop.call("book_appointment", {})       # they never heard the number
    agree(c)
    assert "result" in c.session.shop.call("book_appointment", {})
    assert booking_count(c.controller.userdata.client_id) == 1


def test_another_speakers_yes_does_not_count():
    c = Call()
    c.controller.start()
    form_in_review(c)
    agree(c)
    c.controller.userdata.last_said = None
    c.session.play({"type": "user_transcript", "text": "হ্যাঁ", "turn_id": None, "ignored": True})
    assert "error" in c.session.shop.call("book_appointment", {})


def test_a_silent_caller_is_asked_once_then_the_call_ends():
    c = Call(silence_s=(0.3, 0.3, 60.0), end_call_wait_s=0.1)
    c.controller.start()
    c.controller.on_command({"type": "start_listening"})
    assert wait_for(lambda: c.session.lines == [call_module.ARE_YOU_THERE_TEXT])
    assert wait_for(lambda: c.closes())
    assert c.session.lines == [call_module.ARE_YOU_THERE_TEXT]
    assert c.session.commands[-1]["greeting_text"] == call_module.NO_ANSWER_TEXT


def test_a_caller_who_speaks_or_only_types_is_not_hung_up_on():
    c = Call(silence_s=(0.4, 0.4, 60.0))
    c.controller.start()
    time.sleep(0.8)                                   # microphone off: reading the listings
    assert c.session.lines == []
    c.controller.on_command({"type": "start_listening"})
    for _ in range(5):
        time.sleep(0.2)
        c.session.play({"type": "user_partial", "text": "আমি"})
    assert c.session.lines == [] and not c.closes()


def test_the_silence_clock_waits_for_the_agent():
    c = Call(silence_s=(0.3, 0.3, 60.0))
    c.controller.start()
    c.controller.on_command({"type": "start_listening"})
    c.session.play({"type": "status", "state": "speaking"})
    time.sleep(0.8)
    assert c.session.lines == []


def test_an_idle_typed_call_ends_too():
    c = Call(silence_s=(0.1, 0.1, 0.4), end_call_wait_s=0.1)
    c.controller.start()
    assert wait_for(lambda: c.closes())
    assert c.session.lines == []


def test_technical_error_text_never_reaches_the_browser():
    c = Call()
    c.controller.start()
    for code in ("llm_error", "something_new"):
        c.session.play({"type": "error", "code": code, "message": "HTTP 402 from openrouter.ai: insufficient credits"})
        assert "openrouter" not in str(c.events("error")[-1])
    assert c.events("error")[-1]["message"] == call_module.ERROR_TEXT
