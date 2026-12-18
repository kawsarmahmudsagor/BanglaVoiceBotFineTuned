"""Quick replies: routing, the filler line and the small model's answer stream.
Requests go to an httpx.MockTransport or a fake LLM, never the network."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
import pytest
from livekit.agents import llm
from livekit.agents.voice.generation import INSTRUCTIONS_MESSAGE_ID

from app.agent import quick_reply
from app.agent.quick_reply import (
    FAST_RULES,
    HANDOFF,
    Handoff,
    QuickReplyRuntime,
    compose_filler,
    end_call_tools,
    fast_chat_ctx,
    route,
    safe_filler,
    stream_fast,
)
from app.agent.turn_judge import Exchange, Judgement
from app.agent.userdata import BookingState
from app.config import Settings
from app.services.agent_config_service import resolve

_BASE = "https://openrouter.ai/api/v1"


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def _config(**overrides):
    config = resolve(None, _settings())
    config.quick_reply_enabled = True
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


@dataclass
class _Pending:
    state: BookingState


@dataclass
class _Userdata:
    pending_booking: _Pending | None = None


# --- route -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("judgement", "expected"),
    [
        (Judgement(0.9, "none", 0.9), "fast"),
        (Judgement(0.9, "none", 0.5), None),  # not sure enough no lookup is needed
        (Judgement(0.9, "listings", 0.8), "filler"),
        (Judgement(0.9, "knowledge_base", 0.8), "filler"),
        (Judgement(0.9, "offers", 0.4), None),  # weak guess at a search: no "let me find that"
        (Judgement(0.9, None, None), None),  # the lookup question wasn't asked
        (Judgement(None), None),
        (None, None),
    ],
)
def test_route(judgement, expected):
    assert route(judgement, _Userdata(), _config(), _settings()) == expected


def test_route_off_switches():
    s = _settings()
    none, search = Judgement(0.9, "none", 0.9), Judgement(0.9, "listings", 0.9)
    assert route(none, _Userdata(), _config(quick_reply_enabled=False), s) is None
    assert route(search, _Userdata(), _config(quick_reply_enabled=False), s) is None
    assert route(none, _Userdata(), _config(quick_fast_answer=False), s) is None
    assert route(search, _Userdata(), _config(quick_filler=False), s) is None


def test_route_never_fast_while_booking():
    s, none = _settings(), Judgement(0.9, "none", 0.95)
    booking = _Userdata(_Pending(BookingState.collecting))
    assert route(none, booking, _config(), s) is None
    assert route(none, _Userdata(_Pending(BookingState.booked)), _config(), s) == "fast"
    # A userdata without booking state (tests, phone) counts as none in progress.
    assert route(none, object(), _config(), s) == "fast"


def test_a_goodbye_goes_to_the_small_model_without_jev():
    s = _settings()
    assert route(None, _Userdata(), _config(), s, closing=True) == "fast"
    assert route(None, _Userdata(), _config(quick_fast_answer=False), s, closing=True) is None
    assert route(None, _Userdata(), _config(quick_reply_enabled=False), s, closing=True) is None
    booking = _Userdata(_Pending(BookingState.collecting))
    assert route(None, booking, _config(), s, closing=True) is None


def test_avoid_keeps_the_utterance_script():
    runtime = QuickReplyRuntime(_config(), _settings(), "k", httpx.AsyncClient())
    runtime.said = [
        "Let me check.", "দেখছি।", "One moment.", "Looking now.", "Finding those.",
        "Okay.", "Sure, checking.",
    ]
    assert runtime.avoid("any flats?") == [
        "One moment.", "Looking now.", "Finding those.", "Okay.", "Sure, checking.",
    ]
    assert runtime.avoid("ফ্ল্যাট আছে?") == ["দেখছি।"]


# --- filler ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "utterance", "ok"),
    [
        ("Let me find those Gulshan flats for you.", "flats in Gulshan?", True),
        ("আপনার জন্য গুলশানের ফ্ল্যাটগুলো দেখছি।", "গুলশানে ফ্ল্যাট আছে?", True),
        ("Finding 3 bedroom flats for you.", "3 bedroom flats?", True),  # echoes their number
        ("We have 4 flats ready for you.", "any flats?", False),  # a number of its own
        ("Flats from 50 lakh, one moment.", "flats with 50 parking", False),  # money
        ("Call 01711223344 for the details.", "details?", False),  # contact
        ("Do you want rent or buy?", "flats?", False),  # a question
        ("One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen", "x", False),  # too long
        ("", "x", False),
    ],
)
def test_safe_filler(line, utterance, ok):
    assert (safe_filler(line, utterance) is not None) is ok


def test_fast_filler_bangla_location_relevant():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("আমি বারোশো স্কয়ার ফিটের এক ফ্ল্যাট খুঁজছি মিরপুরে", "listings")
    assert line is not None
    assert "মিরপুরে" in line
    assert "দেখাচ্ছি" in line or "দেখছি" in line or "এক মিনিট" in line or "জানাচ্ছি" in line


def test_fast_filler_mohammadpur_stumble():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("আমি মোহামদ আমি মোহামদচরের দিকে বাসা খুঁজছিলাম", "listings")
    assert line is not None
    assert "মোহাম্মদপুরে" in line
    assert "বাসা খুঁজছিলেন" in line
    assert "দেখাচ্ছি" in line


def test_fast_filler_bangla_general_and_avoid():
    from app.agent.quick_reply import fast_filler

    line1 = fast_filler("কোন ভালো ফ্ল্যাট আছে?", "listings", avoid=[])
    assert line1 is not None
    assert "দেখাচ্ছি" in line1 or "দেখছি" in line1

    line2 = fast_filler("কোন ভালো ফ্ল্যাট আছে?", "listings", avoid=[line1])
    assert line2 is not None
    assert line2 != line1


def test_fast_filler_english():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("Looking for 3 bedroom apartments in Banani", "listings")
    assert line is not None
    assert "Banani" in line


def test_fast_filler_never_names_an_area_the_customer_ruled_out():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("মিরপুর ছাড়া অন্য কোথাও ফ্ল্যাট আছে?", "listings")
    assert line is not None
    assert "মিরপুর" not in line


def test_fast_filler_handles_negated_location_and_switch():
    from app.agent.quick_reply import fast_filler

    # Case from user: Caller rules out Uttara and wants Dhanmondi
    line = fast_filler(
        "আচ্ছা না আমি তাহলে উত্তরাতে দেখবো না। আমি ধানমন্ডির দিকে নিতে চাই একটা ফ্ল্যাট",
        "listings",
    )
    assert line is not None
    assert "ধানমন্ডি" in line
    assert "উত্তরা" not in line

    line2 = fast_filler("উত্তরা না, বনানী", "listings")
    assert line2 is not None
    assert "বনানী" in line2
    assert "উত্তরা" not in line2


def test_fast_filler_does_not_confuse_taka_with_size():
    from app.agent.quick_reply import fast_filler

    # "পনেরো হাজার টাকা" is rent, NOT 1000 sqft
    line = fast_filler("ওকে পনেরো হাজার টাকা ঠিক আছে। আমি দেখতে আসতে চাই", "none")
    assert line is not None
    assert "স্কয়ার ফিট" not in line


def test_route_substantive_questions_and_negotiations():
    s = _settings()
    c = _config()

    # Negotiation question about rent discount
    j_offers = Judgement(0.8, "offers", 0.4)
    assert route(j_offers, _Userdata(), c, s, text="ভাড়াটা কি একটু কমানো যায়?") == "filler"

    # Scheduling / visiting question
    j_none = Judgement(0.8, "none", 0.9)
    assert route(j_none, _Userdata(), c, s, text="আমি আগামীকাল আসতে চাই এহ রাত দশটায়") == "filler"
    assert route(j_none, _Userdata(), c, s, text="ওকে, তাহলে আগামীকাল সকাল ছয়টায় আসা যায়?") == "filler"
    assert route(j_none, _Userdata(), c, s, text="সেক্টর দশ আমার পছন্দ") == "filler"


def test_fast_filler_offers():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("কোনো অফার আছে?", "offers")
    assert line is not None
    assert "অফার" in line


def _completion(content: str) -> httpx.Response:
    return httpx.Response(
        200, json={"choices": [{"message": {"content": content}}], "usage": {"cost": 0.00001}}
    )


def _compose(handler, utterance="গুলশানে ফ্ল্যাট আছে?", timeout_s=1.0):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await compose_filler(
                client, _BASE, "or-key", "google/gemini-3.5-flash-lite", utterance, "listings",
                [Exchange("assistant", "কী ধরনের বাসা খুঁজছেন?")], ["দেখছি।"], timeout_s=timeout_s,
            )  # fmt: skip

    return asyncio.run(go())


def test_compose_filler_request_and_line():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return _completion(json.dumps({"text": "আপনার জন্য গুলশানের ফ্ল্যাটগুলো দেখছি।"}))

    assert _compose(handler) == "আপনার জন্য গুলশানের ফ্ল্যাটগুলো দেখছি।"
    assert seen["url"] == f"{_BASE}/chat/completions"
    assert seen["auth"] == "Bearer or-key"
    body = seen["body"]
    assert body["model"] == "google/gemini-3.5-flash-lite"
    assert body["reasoning"] == {"effort": "minimal"}
    assert body["provider"]["data_collection"] == "deny"
    assert body["temperature"] == 0
    user = body["messages"][1]["content"]
    assert "Assistant: কী ধরনের বাসা খুঁজছেন?" in user
    assert "What is being looked up: listings." in user
    assert "Already said (don't repeat): দেখছি।" in user
    assert user.endswith("Customer's new message: গুলশানে ফ্ল্যাট আছে?")


def test_compose_filler_drops_unsafe_and_broken_answers():
    assert _compose(lambda r: _completion(json.dumps({"text": "আমাদের ৪টি ফ্ল্যাট আছে।"}))) is None
    assert _compose(lambda r: _completion("not json")) is None
    assert _compose(lambda r: httpx.Response(500)) is None


def test_compose_filler_times_out():
    async def slow(request):
        await asyncio.sleep(1)
        return _completion(json.dumps({"text": "One moment."}))

    assert _compose(slow, timeout_s=0.05) is None


# --- fast answer -----------------------------------------------------------------------


def _ctx() -> llm.ChatContext:
    ctx = llm.ChatContext()
    ctx.items.append(
        llm.ChatMessage(id=INSTRUCTIONS_MESSAGE_ID, role="system", content=["You are Nadia."])
    )
    ctx.add_message(role="user", content="hello")
    ctx.items.append(llm.FunctionCall(call_id="c1", name="search_apartments", arguments="{}"))
    ctx.items.append(
        llm.FunctionCallOutput(call_id="c1", name="search_apartments", output="[]", is_error=False)
    )
    ctx.add_message(role="assistant", content="Hi! How can I help?")
    return ctx


def test_fast_chat_ctx_adds_rules_without_touching_the_original():
    original = _ctx()
    ctx = fast_chat_ctx(original)
    assert ctx.get_by_id(INSTRUCTIONS_MESSAGE_ID).text_content == "You are Nadia." + FAST_RULES
    assert original.get_by_id(INSTRUCTIONS_MESSAGE_ID).text_content == "You are Nadia."
    assert [item.type for item in ctx.items] == ["message", "message", "message"]
    assert len(original.items) == 5


def test_end_call_tools_is_a_new_list():
    @llm.function_tool
    async def end_call() -> None:
        """End the call."""

    @llm.function_tool
    async def search_apartments() -> None:
        """Search."""

    tools = [search_apartments, end_call]
    picked = end_call_tools(tools)
    assert picked == [end_call]
    assert tools == [search_apartments, end_call]


def _text(content: str) -> llm.ChatChunk:
    return llm.ChatChunk(id="x", delta=llm.ChoiceDelta(role="assistant", content=content))


def _tool_call() -> llm.ChatChunk:
    call = llm.FunctionToolCall(name="end_call", arguments="{}", call_id="t1")
    return llm.ChatChunk(id="x", delta=llm.ChoiceDelta(role="assistant", tool_calls=[call]))


class _FakeLLM:
    def __init__(self, items, delay_s: float = 0.0):
        self.items = items
        self.delay_s = delay_s
        self.tools = None

    @asynccontextmanager
    async def _stream(self):
        async def gen():
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            for item in self.items:
                if isinstance(item, Exception):
                    raise item
                yield item

        yield gen()

    def chat(self, *, chat_ctx, tools, conn_options):
        self.tools = tools
        assert conn_options.max_retry == 0
        return self._stream()


def _run(fake, buffer_chars=24, timeout_s=0.5):
    async def go():
        out = []
        async for item in stream_fast(
            fake, llm.ChatContext(), [], buffer_chars=buffer_chars, first_chunk_timeout_s=timeout_s
        ):
            out.append(item if isinstance(item, str) else "<tool>")
        return out

    return asyncio.run(go())


def test_fast_answer_passes_through():
    out = _run(_FakeLLM([_text("Hello! I'm Nadia, "), _text("how can I help "), _text("you today?")]))
    assert "".join(out) == "Hello! I'm Nadia, how can I help you today?"


def test_short_answer_still_comes_out():
    assert _run(_FakeLLM([_text("জি, বলুন।")])) == ["জি, বলুন।"]


def test_tool_call_flushes_the_buffer():
    assert _run(_FakeLLM([_text("Goodbye!"), _tool_call()])) == ["Goodbye!", "<tool>"]


@pytest.mark.parametrize(
    "items",
    [
        [_text(HANDOFF)],
        [_text("[[MA"), _text("IN]]")],
        [],
        [_text("  ")],
        [RuntimeError("boom")],
        [_text("Sure, "), RuntimeError("boom")],
    ],
)
def test_hands_off_before_speaking(items):
    with pytest.raises(Handoff):
        _run(_FakeLLM(items))


def test_hands_off_when_too_slow_to_start():
    with pytest.raises(Handoff):
        _run(_FakeLLM([_text("Hello there, how can I help?")], delay_s=0.3), timeout_s=0.05)


def test_error_after_speaking_just_ends():
    out = _run(_FakeLLM([_text("Hello! I'm Nadia, how can"), RuntimeError("boom")]))
    assert out == ["Hello! I'm Nadia, how can"]


def test_late_handoff_marker_is_never_spoken():
    out = _run(_FakeLLM([_text("Hello! I'm Nadia, how can"), _text(f" I help?{HANDOFF}")]))
    assert HANDOFF not in "".join(out)


def test_marker_cut_at_the_buffer_edge_is_never_spoken():
    out = _run(_FakeLLM([_text("Let me pass this on now [[MA"), _text("IN]] thanks")]), buffer_chars=24)
    assert "[[" not in "".join(out)
    assert "".join(out) == "Let me pass this on now  thanks"


def test_quick_reply_module_imports_without_a_worker():
    assert quick_reply.FILLER_MAX_WORDS == 12


def test_fast_filler_natural_budget_response():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("আমার বাজেট দশ হাজারের মধ্যে", "none")
    assert line is not None
    assert "বাজেট" in line
    assert "বাজেট সম্পর্কে জানতে চাচ্ছিলেন" not in line
    assert "আপনার আপনার" not in line


def test_fast_filler_size_question_response():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("হ্যাঁ, কত স্কয়ার ফিটের বাসা এটা?", "none")
    assert line is not None
    assert "সাইজ" in line or "স্কয়ার ফিট" in line
    assert "আপনার আপনার" not in line
    assert "আপনার পছন্দের সাইজের" not in line


def test_fast_filler_visit_time_scheduling():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("সকাল আটটায়", "none")
    assert line is not None
    assert "সকাল আটটায়" in line

    line_tomorrow = fast_filler("জি আমি আগামীকাল আসতে যাচ্ছি।", "none")
    assert line_tomorrow is not None
    assert "আপনি আগামীকাল আসতে চাচ্ছিলেন" in line_tomorrow
    assert "রিকোয়েস্ট" in line_tomorrow
    assert "আগামীকাল-এর শিডিউলটা" not in line_tomorrow

    line_sat = fast_filler("শনিবার বিকাল ৩টায় দেখতে চাচ্ছি", "none")
    assert line_sat is not None
    assert "আপনি শনিবার বিকাল ৩টায় দেখতে চাচ্ছিলেন" in line_sat
    assert "রিকোয়েস্ট" in line_sat

    line_after = fast_filler("পরশু আসব", "none")
    assert line_after is not None
    assert "আপনি পরশু আসতে চাচ্ছিলেন" in line_after


def test_fast_filler_booking_confirmation_stays_bangla():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("জি, এহ booking টি confirm করুন।", "none")
    assert line is not None
    assert "বুকিং" in line or "কনফার্ম" in line
    assert "Certainly! Pulling up the finest listings" not in line


def test_fast_filler_clarifying_choice_dohs():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("মিরপুর ডিওএইচএস এর কথা বলছি", "none")
    assert line is not None
    assert "মিরপুর ডিওএইচএস" in line
    assert "আপনি মিরপুরে ফ্ল্যাট সম্পর্কে জানতে চাচ্ছিলেন" not in line


def test_fast_filler_extra_costs_question():
    from app.agent.quick_reply import fast_filler

    # Case from user: asking about extra cost within budget
    line = fast_filler("এটার সাথে কি কোনো আরও এক্সট্রা কস্ট আছে? চাব্বিশ হাজার টাকার মধ্যে", "none")
    assert line is not None
    assert "এক্সট্রা" in line or "অতিরিক্ত" in line or "খরচ" in line or "চার্জ" in line
    assert "বাজেটের মধ্যে অপশনগুলো" not in line

    line2 = fast_filler("সার্ভিস চার্জ কত?", "none")
    assert line2 is not None
    assert "এক্সট্রা" in line2 or "অতিরিক্ত" in line2 or "চার্জ" in line2 or "খরচ" in line2


def test_fast_filler_viewing_request_avoids_schedule_check():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("হ্যাঁ, আমি ফ্ল্যাটটি view করতে চাই।", "none")
    assert line is not None
    assert "ভিউয়িং" in line or "দেখার" in line or "রিকোয়েস্ট" in line
    assert "শিডিউলটা দেখে নিচ্ছি" not in line
    assert "সময়টা চেক করে নিচ্ছি" not in line

    line2 = fast_filler("জি দেখতে চাই", "none")
    assert line2 is not None
    assert "ভিউয়িং" in line2 or "দেখার" in line2 or "রিকোয়েস্ট" in line2
    assert "শিডিউলটা দেখে নিচ্ছি" not in line2


def test_fast_filler_negation_viewing_not_misclassified():
    from app.agent.quick_reply import fast_filler

    # Case 1 from screenshot: user clarifying they didn't say live viewing
    line1 = fast_filler("জি আমি তো আপনাকে বলি নাই যে আমি live viewing করব", "none")
    assert line1 is not None
    assert "ভিউয়িং রিকোয়েস্ট" not in line1
    assert "বুকিং" not in line1
    assert "নিশ্চিত" not in line1
    assert "বুঝতে পেরেছি" in line1 or "দেখছি" in line1 or "বুঝতে পারছি" in line1

    # Case 2 from screenshot: user saying they did not want to come to see
    line2 = fast_filler("জি আমি দেখতে আসতে চাচ্ছিলাম না", "none")
    assert line2 is not None
    assert "দেখার রিকোয়েস্ট" not in line2
    assert "ভিউয়িং রিকোয়েস্ট" not in line2
    assert "বুকিং" not in line2
    assert "বুঝতে পেরেছি" in line2 or "দেখছি" in line2 or "বুঝতে পারছি" in line2

    # Case 3: explicitly saying not viewing / booking
    line3 = fast_filler("না আমি দেখতে যাব না", "none")
    assert line3 is not None
    assert "ভিউয়িং" not in line3
    assert "বুকিং" not in line3

    line4 = fast_filler("না, এখন বুকিং করব না", "none")
    assert line4 is not None
    assert "বুকিংটি নিশ্চিত করছি" not in line4
    assert "বুকিংটা কনফার্ম" not in line4

    # English negation
    line_en = fast_filler("I didn't say I want a viewing", "none")
    assert line_en is not None
    assert "confirming your booking" not in line_en
    assert "processing your viewing request" not in line_en


def test_fast_filler_spec_not_misclassified_as_budget():
    from app.agent.quick_reply import fast_filler

    # Turn 3 case: asking about square feet and bedrooms of a specific option
    line = fast_filler("তের হাজার পাঁচশ টাকা যে option সেটা কত square feet এবং কত কয়টা bedroom?", "none")
    assert line is not None
    assert "আপনার বাজেটের মধ্যে" not in line
    assert "বাজেটের" not in line
    assert "সাইজ" in line or "বেডরুম" in line or "তথ্য" in line or "বিবরণ" in line


def test_fast_filler_size_query_tail_echo():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("আমি বারোশো স্কয়ার ফিটের মধ্যে বাসা খুঁজছিলাম", "listings")
    assert line is not None
    assert line == "ঠিক আছে, বারোশো স্কয়ার ফিটের ফ্ল্যাট-এর তথ্য যাচাই করে জানাচ্ছি।"
    assert "বিষয়টা যাচাই করে নিচ্ছি" not in line


def test_fast_filler_how_to_visit_does_not_mention_price_difference():
    from app.agent.quick_reply import fast_filler, extract_bn_tail_x

    # "আমি কীভাবে দেখতে আসতে পারি?" must NOT trigger price difference
    tail, _ = extract_bn_tail_x("আমি কীভাবে দেখতে আসতে পারি?", None)
    assert tail != "দামের পার্থক্য"

    line = fast_filler("আমি কীভাবে দেখতে আসতে পারি?", "none")
    assert line is not None
    assert "দামের পার্থক্য" not in line
    assert "পার্থক্য" not in line
    assert ("লাইভ ভিউয়িং" in line or "সরাসরি" in line or "লোকেশন" in line or "দেখতে" in line)

    # English variant
    line_en = fast_filler("How can I come to visit the apartment?", "none")
    assert line_en is not None
    assert "price" not in line_en
    assert "different" not in line_en
    assert ("viewing" in line_en or "visit" in line_en or "details" in line_en)







def _has_bengali(text: str) -> bool:
    return any("\u0980" <= c <= "\u09ff" for c in text)


def test_fast_filler_english_after_the_agents_bangla_greeting():
    from app.agent.quick_reply import fast_filler

    # The agent always opens in Bangla; an English caller must still get English.
    history = [Exchange("assistant", "আসসালামু আলাইকুম, হরাইজন রিয়েলটি থেকে বলছি। কীভাবে সাহায্য করতে পারি?")]
    line = fast_filler("I am looking for a two bedroom flat in Banani", "listings", history)
    assert line is not None
    assert not _has_bengali(line)


def test_fast_filler_english_sentence_stays_english_after_bangla_turns():
    from app.agent.quick_reply import fast_filler

    history = [
        Exchange("user", "আমি একটা ফ্ল্যাট খুঁজছি"),
        Exchange("assistant", "জি, কোন এলাকায় খুঁজছেন?"),
    ]
    line = fast_filler("Actually can we continue in English please, what is available in Gulshan", "listings", history)
    assert line is not None
    assert not _has_bengali(line)


def test_fast_filler_banglish_gets_bangla():
    from app.agent.quick_reply import fast_filler

    line = fast_filler("ami Banani te ekta flat khujchi, koto hobe", "listings")
    assert line is not None
    assert _has_bengali(line)


def test_fast_filler_short_loanword_follows_the_customers_bangla():
    from app.agent.quick_reply import fast_filler

    history = [
        Exchange("user", "আমি মিরপুরে একটা ফ্ল্যাট খুঁজছি"),
        Exchange("assistant", "জি, বাজেট কত?"),
    ]
    line = fast_filler("okay", "listings", history)
    assert line is not None
    assert _has_bengali(line)
