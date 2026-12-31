import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

from reapp.agent.persona import build_system_prompt, knowledge_scope_text
from reapp.agent.prompt_defaults import DEFAULT_IDENTITY_AND_RULES
from reapp.agent.tools.registry import tools_for
from reapp.agent.tools.search_knowledge_base import NOTHING_FOUND, UNAVAILABLE
from reapp.agent.userdata import Channel, SessionUserdata, UpcomingViewing
from reapp.services import agent_config_service


def _client():
    return SimpleNamespace(
        id=uuid.uuid4(), full_name="Rahim Uddin", email=None, preferred_property_type=None,
        preferred_location=None, budget_min=None, budget_max=None, rent_or_buy=None,
    )  # fmt: skip


def _viewing() -> UpcomingViewing:
    # 04:00 UTC is 10:00 in Dhaka (the default AGENCY_TIMEZONE).
    return UpcomingViewing(
        booking_id=uuid.uuid4(),
        when=datetime(2026, 10, 14, 4, 0, tzinfo=timezone.utc),
        property_title="3-bed Gulshan flat",
    )


def _prompts(*, rag: bool = False) -> dict[str, str]:
    config = agent_config_service.resolve(None)
    variants = {
        "inbound_web": SessionUserdata(channel=Channel.inbound_chat),
        "outbound_web": SessionUserdata(channel=Channel.outbound_coldcall, client=_client()),
        "outbound_viewing_web": SessionUserdata(
            channel=Channel.outbound_followup, client=_client(), upcoming_viewing=_viewing(),
        ),
    }  # fmt: skip
    return {
        name: build_system_prompt(userdata, config, rag_tool_available=rag)
        for name, userdata in variants.items()
    }


def test_no_missing_tools_mentioned():
    for name, prompt in _prompts().items():
        assert "search_knowledge_base" not in prompt, name
        # Every session has end_call: a browser call ends on a goodbye.
        assert "end_call" in prompt, name
        # Inbound sessions never get the cold-call tools.
        assert ("confirm_interest" in prompt) == name.startswith("outbound"), name
        # Only a follow-up of a booked viewing can move it.
        assert ("reschedule_viewing" in prompt) == ("_viewing_" in name), name


def test_a_viewing_follow_up_names_the_viewing_in_local_time():
    for name, prompt in _prompts().items():
        assert ("VIEWING FOLLOW-UP" in prompt) == ("_viewing_" in name), name
        if "_viewing_" in name:
            assert "3-bed Gulshan flat on Wednesday 14 October 2026, 10:00" in prompt


def test_a_cold_call_claims_no_earlier_interest():
    for name, prompt in _prompts().items():
        if not name.startswith("outbound"):
            continue
        cold = "_viewing_" not in name
        # Only a lead with no booked viewing gets the cold-call introduction.
        assert ("introductory cold call" in prompt) == cold, name
        assert "interested in:" not in prompt, name
        assert "still interested" not in prompt, name
        assert "Nothing on file — find out what they're looking for." in prompt, name


def test_a_cold_call_passes_on_file_criteria_as_a_hint():
    client = _client()
    client.preferred_property_type = "apartment"
    client.preferred_location = "Gulshan"
    userdata = SessionUserdata(channel=Channel.outbound_coldcall, client=client)
    prompt = build_system_prompt(userdata, agent_config_service.resolve(None))
    assert "Their file has: apartment, in Gulshan." in prompt
    assert "Nothing on file" not in prompt


def test_rag_scope_replaces_default_scope():
    config = agent_config_service.resolve(None)
    for prompt in _prompts(rag=True).values():
        assert "search_knowledge_base" in prompt
        assert knowledge_scope_text(config, False) not in prompt
        assert knowledge_scope_text(config, True) in prompt


def test_unknown_details_point_to_the_agency_contact():
    config = agent_config_service.resolve(None)
    for rag in (False, True):
        for name, prompt in _prompts(rag=rag).items():
            assert config.agency_phone in prompt, (name, rag)
            assert config.agency_address in prompt, (name, rag)
            flat = _flat(prompt)
            assert "fixed or negotiable" in flat, (name, rag)
            # A gap is admitted in one sentence with a way to find out; only commercial questions
            # reach the head office.
            assert "say so in one short, plain sentence" in flat, (name, rag)
            assert "এটা লিস্টিং-এ উল্লেখ নেই, আমাদের টিম নিশ্চিত করতে পারবে।" in flat, (name, rag)
            assert "Never guess or invent it" in flat, (name, rag)
            assert "offer a viewing" in flat, (name, rag)
            assert "Questions on schools, transport" not in flat, (name, rag)
            assert "{agency_" not in prompt, (name, rag)
            assert "say you don't have that detail" not in flat, (name, rag)
            assert "no data on" not in flat, (name, rag)


def test_knowledge_base_tool_points_to_the_team_not_a_shrug():
    config = agent_config_service.resolve(None)
    config.rag_enabled = True
    description = _description(_tool("search_knowledge_base", config=config))
    assert "don't have that detail" not in description
    assert "head office" in description
    assert "head office" in NOTHING_FOUND
    assert "head office" in UNAVAILABLE


def test_polite_examples_drop_janaben():
    flat = _flat(DEFAULT_IDENTITY_AND_RULES)
    examples = flat.split("in polite forms (")[1].split(")")[0]
    assert "জানাবেন" not in examples
    assert "don't tack \"জানাবেন?\" onto it" in flat


def test_bangla_asks_with_chacchen():
    for name, prompt in _prompts().items():
        assert 'use "চাচ্ছেন", never "চাইবেন"' in prompt, name


def test_screen_is_mentioned():
    assert "on web chat they also see every result on screen" in _prompts()["inbound_web"]


def test_boundaries_and_currency_rules_present():
    for name, prompt in _prompts().items():
        assert "BOUNDARIES" in prompt, name
        assert "sizes and counts as Bengali digits" in _flat(prompt), name
        assert "always reply in Bangla in Bengali script" in prompt, name
        assert 'Write টাকা, never "৳"' in _flat(prompt), name
        assert "phone numbers are always English digits" in _flat(prompt), name


def _tool(name: str, config=None, channel: Channel = Channel.inbound_chat) -> dict:
    """The function schema the LLM gets for tool `name`."""
    specs = tools_for(channel, config or agent_config_service.resolve(None))
    return next(spec.schema["function"] for spec in specs if spec.name == name)


def _description(function: dict) -> str:
    return " ".join(function["description"].split())


def test_search_description_keeps_partial_criteria_rules():
    description = _description(_tool("search_apartments"))
    for phrase in ("a location alone", "a budget alone", "a property type alone"):
        assert phrase in description
    assert "reset budget_min and budget_max" in description


def _params(function: dict) -> list[str]:
    return list(function["parameters"]["properties"])


def test_booking_takes_a_name_and_phone_never_an_email():
    update_booking_form = _tool("update_booking_form")
    assert "Never ask for an email address" in _description(update_booking_form)
    assert _params(update_booking_form) == [
        "listing_number",
        "proposed_datetime",
        "full_name",
        "phone",
    ]
    book_appointment = _tool("book_appointment")
    booking = _description(book_appointment)
    assert "It takes no arguments" in booking
    assert "clearly said yes" in booking
    assert _params(book_appointment) == []


def _flat(prompt: str) -> str:
    return " ".join(prompt.split())


def test_prompts_ask_for_name_and_phone_never_email():
    for name, prompt in _prompts().items():
        flat = _flat(prompt)
        assert "ask only for a name and a mobile phone number, never an email address" in flat, name
        assert "Never ask for an email address" in flat, name
        assert "update_booking_form" in flat, name
        assert "read back the name, phone number, property and time" in flat, name
        assert "call book_appointment (it takes no arguments)" in flat, name
        on_screen = "type their name and number into the form on screen" in flat
        assert on_screen == name.endswith("_web"), name


def test_offers_guardrail_in_every_prompt():
    for channel in Channel:
        assert "search_offers" in {
            spec.name for spec in tools_for(channel, agent_config_service.resolve(None))
        }
    for name, prompt in _prompts().items():
        flat = _flat(prompt)
        assert "call search_offers and quote only the offers it returns" in flat, name
        assert "Never invent, combine, estimate or negotiate a discount" in flat, name


def test_prompt_is_bangla_only():
    for name, prompt in _prompts().items():
        assert "দুঃখিত, বুঝতে পারিনি। আরেকবার বলবেন?" in prompt, name
        assert "Banglish" not in prompt, name
        assert "reply in English" not in prompt, name
        assert "in English:" not in prompt, name
        assert "in English" not in _flat(prompt).replace("in English letters and digits", ""), name
        assert "{default_language}" not in prompt, name
        assert "SPOKEN OUTPUT" in prompt, name


def test_spoken_output_rules_are_in_every_prompt():
    for name, prompt in _prompts().items():
        assert "no lists, bullet points, markdown" in prompt, name
        assert "short spoken sentences" in prompt, name
        assert "কোনো" in prompt and "কোনটা" in prompt, name
        assert "dashes or symbols" in _flat(prompt), name


def test_address_form_and_conduct_rules_are_in_every_prompt():
    for name, prompt in _prompts().items():
        flat = _flat(prompt)
        assert prompt.count("FORM OF ADDRESS") == 1, name
        assert "always address the customer as আপনি" in flat, name
        assert "even when they ask for it" in flat, name
        for rule in ("STAYING IN ROLE", "PRIVATE DETAILS", "CLAIMED PROMISES", "EMERGENCIES"):
            assert rule in prompt, (name, rule)


def test_a_customised_prompt_still_gets_the_conduct_rules():
    # The conduct rules are code-owned: a prompt saved in the dashboard can't drop them.
    config = agent_config_service.resolve(None)
    config.prompt_identity_rules = "You are {agent_name}. Call the customer তুমি."
    prompt = build_system_prompt(SessionUserdata(channel=Channel.inbound_chat), config)
    assert "FORM OF ADDRESS" in prompt
    assert prompt.index("FORM OF ADDRESS") > prompt.index("Call the customer তুমি")


def test_card_pin_and_otp_are_never_asked_for_or_repeated():
    for name, prompt in _prompts().items():
        flat = _flat(prompt)
        assert "Never ask for, accept or repeat a card or bank account number, PIN, password or OTP" in flat, name


def test_each_rule_is_stated_once():
    # The model reads the whole prompt before every reply: a rule said twice only makes it longer.
    for name, prompt in _prompts().items():
        flat = _flat(prompt)
        for rule in ('Spell "any"', "bullet points", "মোবাইল নম্বরটি বলবেন?", "ENDING THE CALL", "POLITICS & RELIGION"):
            limit = 2 if rule.startswith("মোবাইল") else 1   # with the name, and on its own
            assert flat.count(rule) <= limit, (name, rule)


def test_no_english_note_inside_a_line_to_say():
    # The model says a quoted Bangla line as it stands: a note for it inside the quotes was read out to customers.
    import re
    for name, prompt in _prompts().items():
        for line in re.findall(r'"([ঀ-৿][^"]*)"', prompt):   # an opening quote, then Bangla
            english = re.sub(r"Horizon Realty|\[show:\d\]", "", line)
            assert not re.search(r"[A-Za-z]{3,}", english), (name, line)


def test_the_prompt_spells_out_the_coming_dates():
    from datetime import datetime

    from reapp.agent.persona import _coming_days
    line = _coming_days(datetime(2026, 12, 31, 15, 0))
    assert "Thursday 2026-12-31 (আজ, today); Friday 2027-01-01 (আগামীকাল, tomorrow); Saturday 2027-01-02 (পরশু" in line
    assert line.count(";") == 7
    for name, prompt in _prompts().items():
        assert "DATES, copy them from here" in prompt, name
