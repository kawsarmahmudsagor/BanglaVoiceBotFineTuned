"""The turn router's argument extractor: request shape, parsing and failure
handling. Requests go to an httpx.MockTransport, never the network."""

import asyncio
import json

import httpx
import pytest

from app.agent.turn_judge import Exchange
from app.agent.turn_router import (
    RouterArgs,
    build_request,
    extract,
    fast_extract,
    fast_location,
    parse,
)

_BASE = "https://openrouter.ai/api/v1"

_FULL = {
    "search": {
        "location": "Uttara", "listing_type": "rent", "budget_min": None, "budget_max": 30000,
        "property_type": "apartment", "bedrooms": 3, "bathrooms": None, "amenities": [],
    },
    "offers": {"listing_number": None, "location": "Uttara", "offer_type": None},
    "knowledge_query": None,
}  # fmt: skip


def _completion(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def _extract(handler, timeout_s: float = 1.0) -> RouterArgs | None:
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            payload = build_request("google/gemini-3.1-flash-lite", [], "hi", None)
            return await extract(client, _BASE, "or-key", payload, timeout_s)

    return asyncio.run(go())


def test_request_asks_for_strict_json_with_no_reasoning():
    history = [Exchange("assistant", "উত্তরায় ৪টি ফ্ল্যাট আছে।")]
    body = build_request(
        "m", history, "তিন বেডরুমের কিছু আছে?", {"location": "Uttara", "listing_type": "sale"}, 4
    )
    assert body["model"] == "m"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["reasoning"] == {"effort": "none"}
    assert body["provider"]["require_parameters"] is True
    assert body["provider"]["data_collection"] == "deny"
    assert "temperature" not in body
    user = body["messages"][1]["content"]
    assert "Assistant: উত্তরায় ৪টি ফ্ল্যাট আছে।" in user
    assert "Last search: location=Uttara, listing_type=sale; 4 listings shown" in user
    assert user.endswith("Customer's latest message: তিন বেডরুমের কিছু আছে?")


def test_request_without_a_search_yet():
    user = build_request("m", [], "hi", None)["messages"][1]["content"]
    assert "(none yet)" in user
    assert "No search has been run yet." in user


def test_parse_drops_unset_arguments():
    assert parse(json.dumps(_FULL)) == RouterArgs(
        search={
            "location": "Uttara", "listing_type": "rent", "budget_max": 30000,
            "property_type": "apartment", "bedrooms": 3,
        },
        offers={"location": "Uttara"},
    )  # fmt: skip


def test_parse_drops_false_flags_and_keeps_true_ones():
    content = {
        **_FULL,
        "search": {
            **_FULL["search"], "location": None, "locations": ["Dhanmondi", "Mirpur"],
            "location_mode": "any", "budget_min_strict": False, "budget_max_strict": True,
            "more": False,
        },
    }
    search = parse(json.dumps(content)).search
    assert search["budget_max_strict"] is True
    assert search["locations"] == ["Dhanmondi", "Mirpur"]
    assert "budget_min_strict" not in search and "more" not in search and "location" not in search


@pytest.mark.parametrize(
    "content", ["not json", "{}", json.dumps({"search": None, "offers": {}}), "[]"]
)
def test_parse_rejects_the_wrong_shape(content):
    assert parse(content) is None


def test_extract_returns_the_arguments():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _completion(json.dumps(_FULL))

    args = _extract(handler)
    assert args is not None and args.search["location"] == "Uttara"
    (request,) = seen
    assert str(request.url) == f"{_BASE}/chat/completions"
    assert request.headers["authorization"] == "Bearer or-key"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(404, json={"error": "No endpoints found"}),
        httpx.Response(200, json={"choices": []}),
        _completion("not json"),
    ],
)
def test_failures_return_none(response):
    assert _extract(lambda request: response) is None


def test_timeout_returns_none():
    async def slow(request):
        await asyncio.sleep(1)
        return _completion(json.dumps(_FULL))

    assert _extract(slow, timeout_s=0.05) is None


_GREETING = [
    Exchange("assistant", "আসসালামু আলাইকুম, আমি Anika, Horizon Realty থেকে। আপনি কী ধরনের ফ্ল্যাট বা বাড়ি খুঁজছেন?")
]


@pytest.mark.parametrize(
    ("utterance", "search"),
    [
        # run_5: the size has no argument, "এক" is an article.
        (
            "আমি বারোশো স্কয়ার ফিটের এক ফ্ল্যাট খুঁজছি মিরপুরে",
            {"location": "Mirpur", "property_type": "apartment"},
        ),
        ("মিরপুরে 1200 স্কয়ার ফিটের ফ্ল্যাট চাই", {"location": "Mirpur", "property_type": "apartment"}),
        (
            "উত্তরা সেক্টর ৭ এ ৩ বেডরুমের ফ্ল্যাট ভাড়া হবে?",
            {"location": "Uttara Sector 7", "bedrooms": 3, "property_type": "apartment", "listing_type": "rent"},
        ),
        # router_bench r05
        (
            "উত্তরায় তিন বেডরুমের ফ্ল্যাট ভাড়া নিতে চাই, বাজেট ত্রিশ হাজারের মধ্যে",
            {"location": "Uttara", "listing_type": "rent", "bedrooms": 3, "budget_max": 30000, "property_type": "apartment"},
        ),
        (
            "মিরপুর ১০ এ ২ বেডরুমের ফ্ল্যাট ভাড়া, ২৫ হাজার টাকার মধ্যে",
            {"location": "Mirpur 10", "bedrooms": 2, "property_type": "apartment", "listing_type": "rent", "budget_max": 25000},
        ),
        # "ধানমন্ডিতে" is "in Dhanmondi": the 3 is bedrooms, not a road.
        (
            "ধানমন্ডিতে 3 বেডরুমের ফ্ল্যাট",
            {"location": "Dhanmondi", "bedrooms": 3, "property_type": "apartment"},
        ),
        (
            "মিরপুরে সর্বোচ্চ ১৫০০০ টাকায় ফ্ল্যাট ভাড়া চাই",
            {"location": "Mirpur", "budget_max": 15000, "budget_max_strict": True, "property_type": "apartment", "listing_type": "rent"},
        ),
        (
            "কমপক্ষে ৫০ লাখ টাকা দিয়ে ফ্ল্যাট কিনব",
            {"budget_min": 5000000, "budget_min_strict": True, "property_type": "apartment", "listing_type": "sale"},
        ),
        # router_bench r10 and r14
        ("মিরপুরে প্লট আছে?", {"location": "Mirpur", "property_type": "plot"}),
        (
            "Show me furnished flats for rent with a gym",
            {"listing_type": "rent", "property_type": "apartment", "amenities": ["furnished", "gym"]},
        ),
        # A home in general leaves property_type null, as the extractor's prompt says.
        ("বনানীতে বাসা ভাড়া চাই", {"location": "Banani", "listing_type": "rent"}),
        (
            "I'm looking for a two bedroom apartment in Gulshan to buy, under 1 crore",
            {"bedrooms": 2, "property_type": "apartment", "location": "Gulshan", "listing_type": "sale", "budget_max": 10000000},
        ),
    ],
)
def test_fast_extract_reads_a_plain_first_request(utterance, search):
    args = fast_extract(utterance, _GREETING)
    assert args is not None
    assert args.search == search
    assert args.offers == {} and args.knowledge_query is None


@pytest.mark.parametrize(
    "utterance",
    [
        "মিরপুর ছাড়া অন্য কোথাও ফ্ল্যাট আছে?",  # anywhere but Mirpur
        "লিফট ছাড়া চলবে, উত্তরায় ফ্ল্যাট চাই",  # fine without a lift
        "মিরপুর 2 বেডরুম ফ্ল্যাট",  # section 2, or two bedrooms?
        "মিরপুরে পঁচিশ হাজারের মধ্যে ফ্ল্যাট দেখান",  # rent or sale: the extractor infers it
        "পনেরো হাজার টাকার মধ্যে একটা বাসা খুঁজছি",  # router_bench b01, the same
        "I'm looking for a two bedroom apartment in Gulshan under one crore",  # router_bench r07
        "২০ হাজার টাকার ফ্ল্যাট ভাড়া",  # a ceiling, a floor or a rough figure?
        "৩০ থেকে ৪০ হাজারের মধ্যে ফ্ল্যাট ভাড়া",  # a range
        "a flat in Gulshan near a shopping mall",
        "flat near the Holland embassy in Gulshan",
        "Uttara 3 bed flat with any discount?",  # offers too
        "Do you have any office space for rent in Motijheel?",  # router_bench r11
        "Bashundhara তে একটা duplex কিনতে চাই, দুই কোটির উপরে হলেও চলবে",  # router_bench r12
        "Dhanmondi ba Mirpur e 15000 er moddhe flat dekhao",  # two areas
        "আমার ফ্ল্যাট ভাড়া দিতে চাই",  # letting their own
        "I want to rent my flat",
        "মিরপুরে ফ্ল্যাট, ডুপ্লেক্স না",
        "আপনাদের অফিস কোথায়?",
        "হ্যালো, কেমন আছেন?",
        "আচ্ছা ঠিক আছে",
    ],
)
def test_fast_extract_leaves_anything_else_to_the_extractor(utterance):
    assert fast_extract(utterance, _GREETING) is None


def test_fast_extract_only_reads_the_first_request():
    """Anything earlier can add a criterion the utterance doesn't repeat."""
    text = "মিরপুরে ফ্ল্যাট ভাড়া চাই"
    assert fast_extract(text, _GREETING) is not None
    assert fast_extract(text) is not None
    earlier = [*_GREETING, Exchange("user", "বাজেট ২০ হাজার"), Exchange("assistant", "কোন এলাকায়?")]
    assert fast_extract(text, earlier) is None
    assert fast_extract(text, _GREETING, last_search={"location": "Uttara"}) is None
    assert fast_extract(text, _GREETING, shown_listings=3) is None


def test_fast_location_names_only_a_plain_request():
    assert fast_location("আমি বারোশো স্কয়ার ফিটের এক ফ্ল্যাট খুঁজছি মিরপুরে") == "Mirpur"
    assert fast_location("Looking for 3 bedroom apartments in Banani") == "Banani"
    assert fast_location("মিরপুর ছাড়া অন্য কোথাও ফ্ল্যাট আছে?") is None


def test_fast_extract_refines_multi_turn():
    # Turn 1: user expresses location and purchase intent with filler/or
    turn1_text = "আমি ধানমন্ডির দিকে বা ফ্ল্যাট কিনতে চাচ্ছিলাম"
    t1 = fast_extract(turn1_text, _GREETING, allow_refine=True)
    assert t1 is not None
    assert t1.search == {
        "location": "Dhanmondi",
        "listing_type": "sale",
        "property_type": "apartment",
    }

    # Turn 2: user refines with 2 bedrooms and sqft constraint with filler hesitation
    turn2_text = "হ্যাঁ, আমি দুইটি এএ- bed room এরই করছি। তবে বারোশো sqft এর মধ্যে"
    history = [
        *_GREETING,
        Exchange("user", turn1_text),
        Exchange("assistant", "ধানমন্ডিতে বেশ কয়েকটি ফ্ল্যাট আছে।"),
    ]
    t2 = fast_extract(turn2_text, history, last_search=t1.search, shown_listings=5, allow_refine=True)
    assert t2 is not None
    assert t2.search == {
        "location": "Dhanmondi",
        "listing_type": "sale",
        "property_type": "apartment",
        "bedrooms": 2,
    }

    # Turn 3: user asks for more listings
    turn3_text = "আরও কিছু দেখান"
    t3 = fast_extract(turn3_text, history, last_search=t2.search, shown_listings=2, allow_refine=True)
    assert t3 is not None
    assert t3.search == {
        "location": "Dhanmondi",
        "listing_type": "sale",
        "property_type": "apartment",
        "bedrooms": 2,
        "more": True,
    }

