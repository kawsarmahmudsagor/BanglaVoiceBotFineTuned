"""The tool registry: which tools each channel gets, their OpenAI schemas, and
run_tool's never-raises contract. Search tests use the seeded database."""

import re
from datetime import datetime, timedelta, timezone

import pytest

from reapp.agent.tools.registry import ToolFailure, ToolSpec, run_tool, tools_for
from reapp.agent.tools.search_apartments import listing_card
from reapp.agent.userdata import Channel, SessionUserdata
from reapp.db.session import SessionLocal
from reapp.repositories import property_repo
from reapp.services import agent_config_service

_BENGALI = re.compile(r"[ঀ-৿]")
_BASE = {"search_apartments", "search_offers", "update_booking_form", "book_appointment", "end_call"}
_LEAD = {"confirm_interest", "schedule_followup"}


def _config(rag: bool = False):
    config = agent_config_service.resolve(None)
    config.rag_enabled = rag
    return config


def _names(channel: Channel, rag: bool = False, **flags) -> set[str]:
    return {spec.name for spec in tools_for(channel, _config(rag), **flags)}


def _spec(name: str, channel: Channel = Channel.outbound_followup) -> ToolSpec:
    specs = tools_for(channel, _config(True), has_viewing=True)
    return next(spec for spec in specs if spec.name == name)


def _session(channel: Channel = Channel.inbound_chat):
    events: list[dict] = []
    return SessionUserdata(channel=channel, emit=events.append), events


def test_inbound_tools():
    assert _names(Channel.inbound_chat) == _BASE


def test_coldcall_tools_add_lead_tools():
    assert _names(Channel.outbound_coldcall) == _BASE | _LEAD


@pytest.mark.parametrize("channel", [Channel.outbound_coldcall, Channel.outbound_followup])
def test_reschedule_is_offered_only_with_a_viewing(channel):
    assert "reschedule_viewing" not in _names(channel)
    assert _names(channel, has_viewing=True) == _BASE | _LEAD | {"reschedule_viewing"}


@pytest.mark.parametrize("channel", [Channel.outbound_coldcall, Channel.outbound_followup])
def test_outbound_without_a_client_gets_no_lead_tools(channel):
    assert _names(channel, has_client=False, has_viewing=True) == _BASE


def test_inbound_never_gets_lead_tools_even_with_flags():
    assert _names(Channel.inbound_chat, has_client=True, has_viewing=True) == _BASE


@pytest.mark.parametrize("channel", list(Channel))
def test_knowledge_base_tool_follows_the_rag_switch(channel):
    assert "search_knowledge_base" not in _names(channel, rag=False)
    assert "search_knowledge_base" in _names(channel, rag=True)
    assert _names(channel, rag=True) - {"search_knowledge_base"} == _names(channel, rag=False)


@pytest.mark.parametrize("channel", list(Channel))
def test_schemas_are_openai_functions(channel):
    for spec in tools_for(channel, _config(True)):
        function = spec.schema["function"]
        assert spec.schema["type"] == "function"
        assert function["name"] == spec.name
        assert function["description"]
        parameters = function["parameters"]
        assert parameters["type"] == "object"
        assert set(parameters["required"]) <= set(parameters["properties"])
        assert channel in spec.channels


def _tool_function(name: str):
    from reapp.agent.tools import (
        book_appointment, booking_form, confirm_interest, end_call, reschedule_viewing,
        schedule_followup, search_apartments, search_knowledge_base, search_offers,
    )

    modules = {
        "search_apartments": search_apartments, "search_offers": search_offers,
        "update_booking_form": booking_form, "book_appointment": book_appointment,
        "end_call": end_call, "confirm_interest": confirm_interest,
        "schedule_followup": schedule_followup, "reschedule_viewing": reschedule_viewing,
        "search_knowledge_base": search_knowledge_base,
    }
    return getattr(modules[name], name)


@pytest.mark.parametrize("name", sorted(_BASE | _LEAD | {"reschedule_viewing", "search_knowledge_base"}))
def test_schema_parameters_match_the_function(name):
    import inspect

    spec = next(
        s for s in tools_for(Channel.outbound_followup, _config(True), has_viewing=True) if s.name == name
    )
    params = list(inspect.signature(_tool_function(name)).parameters)[1:]  # minus userdata
    params = [p for p in params if p != "config"]  # bound by the registry
    assert set(spec.schema["function"]["parameters"]["properties"]) == set(params)


def test_tool_errors_become_results():
    userdata, _ = _session(Channel.outbound_followup)
    past = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT11:00:00")
    cases = [
        ("search_apartments", {"budget_max": "পঁচিশ হাজার"}),
        ("search_apartments", {"location": "মোহাম্মদপুর"}),
        ("update_booking_form", {"listing_number": 99}),
        ("update_booking_form", {"proposed_datetime": past}),
        ("update_booking_form", {"unexpected": 1}),
        ("book_appointment", {}),
        ("reschedule_viewing", {"new_datetime": past}),
        ("confirm_interest", {}),
    ]
    for name, args in cases:
        result = run_tool(_spec(name), userdata, args)
        assert set(result) == {"error"}, (name, args, result)
        assert isinstance(result["error"], str) and _BENGALI.search(result["error"]), (name, result)


def test_unexpected_exceptions_are_logged_and_hidden(caplog):
    userdata, _ = _session()
    spec = ToolSpec("boom", {}, lambda ud, args: 1 / 0, frozenset(Channel))
    result = run_tool(spec, userdata, {})
    assert result == {"error": "এই মুহূর্তে তথ্যটা পাওয়া যাচ্ছে না।"}
    assert "tool boom failed" in caplog.text


def test_a_tool_failure_message_is_passed_through():
    def refuse(userdata, args):
        raise ToolFailure("না")

    userdata, _ = _session()
    spec = ToolSpec("refuse", {}, refuse, frozenset(Channel))
    assert run_tool(spec, userdata, {}) == {"error": "না"}


def test_search_emits_shortlist():
    userdata, events = _session()
    result = run_tool(_spec("search_apartments", Channel.inbound_chat), userdata,
                      {"location": "Gulshan", "listing_type": "rent"})
    assert isinstance(result["result"], str) and "Found" in result["result"]

    (event,) = events
    assert event["type"] == "shortlist"
    assert event["items"]
    db = SessionLocal()
    try:
        card_keys = set(listing_card(property_repo.search(db, location="Gulshan")[0]))
    finally:
        db.close()
    for item in event["items"]:
        assert card_keys <= set(item)
    assert {card["id"] for card in userdata.shown_listings.values()} == {i["id"] for i in event["items"]}


def test_end_call_emits():
    userdata, events = _session()
    spec = _spec("end_call", Channel.inbound_chat)
    assert "result" in run_tool(spec, userdata, {"reason": "customer said goodbye"})
    assert events == [{"type": "end_call", "reason": "customer said goodbye"}]
    # The model calling it again from its goodbye does nothing more.
    run_tool(spec, userdata, {})
    assert len(events) == 1


def test_knowledge_base_search_uses_the_session_config(monkeypatch):
    from reapp.agent.tools import search_knowledge_base as kb

    seen = []
    monkeypatch.setattr(kb, "search_text", lambda query, config: seen.append((query, config)) or "answer")
    userdata, _ = _session()
    config = _config(True)
    spec = next(s for s in tools_for(Channel.inbound_chat, config) if s.name == "search_knowledge_base")
    assert run_tool(spec, userdata, {"query": "service charge"}) == {"result": "answer"}
    assert seen == [("service charge", config)]
    assert "error" in run_tool(spec, userdata, {})  # query is required
