"""Turn router: fills in a search's arguments so it can run before the LLM.

A search turn used to cost the LLM two round trips: one to pick the tool and its
arguments, one to answer from the result. Jev already judges every finished
turn and, with the router on, says which lookup it needs (turn_judge.LOOKUP_KEY).
Jev can only answer typed questions, not write arguments, so this small, fast
LLM call -- started alongside Jev -- extracts them as JSON. The gate then runs
the search and hands the result to the LLM as if it had called the tool itself,
leaving it one round trip.

Kept free of livekit imports so scripts/router_bench can drive the exact request
the agent sends.
"""

import asyncio
import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field

import httpx

from app.agent.turn_judge import Exchange

logger = logging.getLogger(__name__)
# Same logger as app.agent.usage_log, so all provider usage lines filter together.
usage_logger = logging.getLogger("agent.usage")

_SYSTEM = """You fill in the arguments of a real estate agency's search tools from a \
voice conversation with a customer in Dhaka. The customer speaks Bangla, English or both. \
Fill both objects for the customer's latest message; the caller decides which one runs.

search -- arguments for searching property listings:
- Use only criteria the customer has stated or confirmed in this conversation: the \
latest message plus the earlier ones and the last search shown below, unless they've \
since changed it. Leave everything else null. Never invent a criterion, and never \
take one from what the assistant said (a listing it described is not something the \
customer asked for).
- location: the area or city in English spelling, whatever script they used \
(মোহাম্মদপুর -> "Mohammadpur", উত্তরা -> "Uttara", ধানমন্ডি -> "Dhanmondi"). Keep a \
sector or section number ("Mirpur 12", "Uttara Sector 7", মিরপুর ১২ -> "Mirpur 12") and \
drop words like "near", "kache" or "area". One area only: for two or more, use locations.
- locations / location_mode: two or more separate areas, each in English spelling, with \
location null. location_mode "all" when they want to see each ("A ebong B", "A and B", \
"A o B"), "any" when either will do ("A ba B", "A or B", "ei duitar moddhe", \
"je kono ekta"). An area with its city ("Uttara, Dhaka") is one location, not two.
- listing_type: "sale" for buying, "rent" for renting.
- budget_min / budget_max: plain numbers in taka. 1 lakh (লাখ) = 100000, \
1 crore (কোটি) = 10000000, 1 hajar (হাজার) = 1000. Rent budgets are monthly. When they \
switch between renting and buying, drop the old budget.
- budget_min_strict / budget_max_strict: true when the customer marks that bound as a \
hard limit with a word like minimum / at least / কমপক্ষে / er kom na (budget_min_strict) \
or maximum / max / at most / সর্বোচ্চ / er beshi na / er upore na (budget_max_strict). \
"maximum 15000" -> budget_max 15000, budget_max_strict true. "15000 er moddhe" alone -> \
false.
- property_type: apartment (a flat), studio, duplex, commercial (shop/office) or \
plot (land). বাসা, বাড়ি, বাড়ি ভাড়া, পুরো বাড়ি, ঘর, basa, bari, basha, "house" or \
"a home" all mean a flat: null. We have no separate houses. "villa" means duplex.
- bedrooms / bathrooms: the minimum they want.
- amenities: any of lift, generator_backup, parking, gas_line, gym, security_guard, \
rooftop_access, furnished that they asked for.
- more: true when they ask for more or other options with the same criteria \
("aro dekhao", "show me more", "আর কী আছে"), else false.

offers -- arguments for looking up offers and discounts:
- listing_number: the #number of a listing already shown, if they mean one.
- location: area in English spelling, if they named one.
- offer_type: percent_discount, flat_discount, single_payment_discount, \
installment_plan, reduced_booking_money, fee_waiver or free_parking, if they named a kind.

knowledge_query: the latest message as a short English search query about the \
agency, its process or fees, or null."""

_NULLABLE_STRING = {"type": ["string", "null"]}
_NULLABLE_NUMBER = {"type": ["number", "null"]}
_NULLABLE_INTEGER = {"type": ["integer", "null"]}

_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["search", "offers", "knowledge_query"],
    "properties": {
        "search": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "location", "locations", "location_mode", "listing_type", "budget_min",
                "budget_max", "budget_min_strict", "budget_max_strict", "property_type",
                "bedrooms", "bathrooms", "amenities", "more",
            ],
            "properties": {
                "location": _NULLABLE_STRING,
                "locations": {"type": ["array", "null"], "items": {"type": "string"}},
                "location_mode": {"type": ["string", "null"], "enum": ["all", "any", None]},
                "listing_type": {"type": ["string", "null"], "enum": ["sale", "rent", None]},
                "budget_min": _NULLABLE_NUMBER,
                "budget_max": _NULLABLE_NUMBER,
                "budget_min_strict": {"type": "boolean"},
                "budget_max_strict": {"type": "boolean"},
                "property_type": _NULLABLE_STRING,
                "bedrooms": _NULLABLE_INTEGER,
                "bathrooms": _NULLABLE_NUMBER,
                "amenities": {"type": ["array", "null"], "items": {"type": "string"}},
                "more": {"type": "boolean"},
            },
        },
        "offers": {
            "type": "object",
            "additionalProperties": False,
            "required": ["listing_number", "location", "offer_type"],
            "properties": {
                "listing_number": _NULLABLE_INTEGER,
                "location": _NULLABLE_STRING,
                "offer_type": _NULLABLE_STRING,
            },
        },
        "knowledge_query": _NULLABLE_STRING,
    },
}  # fmt: skip


@dataclass(frozen=True)
class RouterArgs:
    """Arguments for each lookup, with unset (null) ones left out."""

    search: dict = field(default_factory=dict)
    offers: dict = field(default_factory=dict)
    knowledge_query: str | None = None


# ---- fast rules ----
#
# A plain first request ("মিরপুরে ৩ বেডরুমের ফ্ল্যাট ভাড়া চাই") needs no model: these
# rules read it in well under a millisecond, the way _SYSTEM tells the extractor
# to. They answer only when they understand every word and nothing earlier in
# the call could change the arguments. Anything else -- an earlier search to
# build on, a negation ("ছাড়া"), a number they can't place, a budget with no rent
# or buy beside it (the extractor infers that from the amount) -- returns None,
# and the extractor answers as before.


def _nfc(text: str) -> str:
    # য়, ড় and ঢ় each have two encodings; NFC spells both the same.
    return unicodedata.normalize("NFC", text)


@dataclass(frozen=True)
class _Tok:
    kind: str
    value: object = None
    # A Bangla ending was cut off ("মিরপুরে" -> মিরপুর): an area said as "in X",
    # so a number after it is not its section.
    suffixed: bool = False
    # Said as a word ("তিন", "one"), not digits.
    word: bool = False


_WORDS: list[tuple[str, object, str]] = [
    ("loc", "Mirpur", "মিরপুর মীরপুর mirpur"),
    ("loc", "Uttara", "উত্তরা uttara"),
    ("loc", "Gulshan", "গুলশান gulshan"),
    ("loc", "Banani", "বনানী banani"),
    ("loc", "Dhanmondi", "ধানমন্ডি ধানমণ্ডি ধানমন্ডী dhanmondi"),
    ("loc", "Mohammadpur", "মোহাম্মদপুর মোহাম্মাদপুর মোহাম্মদ মোহামদপুর মোহামদ মোহামদচর mohammadpur mohammodpur"),
    ("loc", "Lalmatia", "লালমাটিয়া লালমাটিয়া lalmatia"),
    ("loc", "Baridhara", "বারিধারা baridhara"),
    ("loc", "Bashundhara", "বসুন্ধরা বসুন্দরা bashundhara"),
    ("loc", "Mohakhali", "মহাখালী mohakhali"),
    ("loc", "Badda", "বাড্ডা badda"),
    ("loc", "Rampura", "রামপুরা rampura"),
    ("loc", "Khilgaon", "খিলগাঁও khilgaon"),
    ("loc", "Farmgate", "ফার্মগেট farmgate"),
    ("loc", "Motijheel", "মতিঝিল motijheel"),
    ("loc", "Purbachal", "পূর্বাচল purbachal"),
    ("loc", "Savar", "সাভার savar"),
    ("loc", "Tongi", "টঙ্গী tongi"),
    ("loc", "Pallabi", "পল্লবী pallabi"),
    ("loc", "Shyamoli", "শ্যামলী shyamoli"),
    ("loc", "Kazipara", "কাজীপাড়া কাজিপাড়া kazipara"),
    ("loc", "Shewrapara", "শেওড়াপাড়া শেওরাপাড়া shewrapara"),
    ("loc", "Niketan", "নিকেতন niketan"),
    ("loc", "Aftabnagar", "আফতাবনগর aftabnagar"),
    ("loc", "Malibagh", "মালিবাগ malibagh"),
    ("loc", "Moghbazar", "মগবাজার moghbazar"),
    ("section", None, "সেকশন সেক্টর section sector sec"),
    ("type", "apartment", "ফ্ল্যাট ফ্লাট এপার্টমেন্ট অ্যাপার্টমেন্ট flat flats apartment apartments"),
    ("type", "studio", "স্টুডিও studio"),
    ("type", "duplex", "ডুপ্লেক্স ভিলা duplex villa"),
    ("type", "commercial", "দোকান অফিস শোরুম shop office showroom commercial"),
    ("type", "plot", "প্লট জমি plot land"),
    # A home in general: the extractor leaves property_type null for these.
    ("home", None, "বাসা বাড়ি house home"),
    ("rent", None, "ভাড়া rent rental tolet"),
    # Not "sale" or বিক্রি: "sale my flat" / "বিক্রি করব" is someone selling.
    ("sale", None, "কিনতে কিনব কিনবো কেনার কেনা ক্রয় buy buying purchase"),
    ("bed", None, "বেড বেডরুম bed beds bedroom bedrooms bhk"),
    ("unit", 1000, "হাজার thousand"),
    ("unit", 100000, "লাখ লক্ষ lakh lakhs lac"),
    ("unit", 10000000, "কোটি crore crores"),
    ("taka", None, "টাকা taka tk"),
    ("max", None, "মধ্যে নিচে within under below upto"),
    ("max_strict", None, "সর্বোচ্চ maximum max atmost"),
    ("min_strict", None, "কমপক্ষে minimum atleast"),
    ("budget", None, "বাজেট budget"),
    ("sqft", None, "sqft sft"),
    ("amenity", "lift", "লিফট lift elevator"),
    ("amenity", "generator_backup", "জেনারেটর generator"),
    ("amenity", "parking", "পার্কিং গ্যারেজ parking garage"),
    ("amenity", "gas_line", "গ্যাস gas"),
    ("amenity", "gym", "জিম gym"),
    ("amenity", "furnished", "ফার্নিশড furnished"),
    # Not নয় (9): it is also "not" (নয়টি, নয়টা are unambiguously numbers).
    ("num", 1, "এক একটি একটা one"),
    ("num", 1.5, "দেড়"),
    ("num", 2, "দুই দুইটি দুটো দু two"),
    ("num", 2.5, "আড়াই"),
    ("num", 3, "তিন তিনটি তিনটে three"),
    ("num", 4, "চার চারটি চারটে four"),
    ("num", 5, "পাঁচ পাঁচটি পাঁচটা five"),
    ("num", 6, "ছয় ছয়টি ছটা six"),
    ("num", 7, "সাত সাতটি সাতটা seven"),
    ("num", 8, "আট আটটি আটটা eight"),
    ("num", 9, "নয়টি নয়টা nine"),
    ("num", 10, "দশ দশটি দশটা ten"),
    ("num", 12, "বারো বারোটি বারোটা twelve"),
    ("num", 15, "পনেরো পনের fifteen"),
    ("num", 20, "বিশ কুড়ি twenty"),
    ("num", 25, "পঁচিশ"),
    ("num", 30, "ত্রিশ তিরিশ thirty"),
    ("num", 40, "চল্লিশ forty"),
    ("num", 50, "পঞ্চাশ fifty"),
    ("num", 60, "ষাট sixty"),
    ("num", 70, "সত্তর seventy"),
    ("num", 80, "আশি eighty"),
    ("num", 90, "নব্বই ninety"),
    # Words that add nothing to a search. No possessives ("my flat", "আমার
    # ফ্ল্যাট"): those may be someone letting or selling their own.
    (
        "filler",
        None,
        "আমি আমরা কোনো কোন কি কী খুঁজছি খুঁজতেছি খুঁজছিলাম খুঁজব খুঁজবো খুঁজতে চাই চাচ্ছি "
        "চাইছি চাচ্ছিলাম লাগবে দরকার প্রয়োজন নিতে নেব নেবো নিব নিবো হবে যাবে পাওয়া আছে দেখান "
        "দেখাও দেখাবেন দেখতে দেখাতে জন্য এর এ তে দিকে এলাকা কাছে আশেপাশে দিয়ে সহ জি জ্বি "
        "হ্যাঁ আচ্ছা আসলে একটু ভাই আপু স্যার ম্যাম আপনাদের আপনার আপনি প্লিজ বলেন বলুন জানাবেন "
        "জানান থাকার আ উম হুম বা করছি করব করবো করবেন করছিলা করছিলাম তবে কিন্তু but however "
        "আর আরো আরও এরই এহ এহম অহ ওহ eh uh um room রুম "
        "i im id me we us a an any some the looking look for want wanted need needed would "
        "like to find searching search show see get in at around near area please do you "
        "have is there are available option options hi hello yes ok okay so um uh actually "
        "can could with of am it",
    ),
]

_LEXICON: dict[str, _Tok] = {
    _nfc(word): _Tok(kind, value, word=kind == "num")
    for kind, value, words in _WORDS
    for word in words.split()
}

# Bangla case endings, longest first. Not ও ("also": something else is meant too).
_BN_SUFFIXES = tuple(
    sorted(
        {_nfc(s) for s in ("গুলোর", "গুলো", "সহ", "টার", "টির", "য়ের", "য়ে", "য়", "ের", "তে", "টা", "টি", "র", "ে", "এ")},
        key=len,
        reverse=True,
    )
)

_TO_ASCII_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_DIGITS_RE = re.compile(_nfc(r"^(\d+(?:\.\d+)?)(?:টা|টি|টার|টির)?$"))
# Hundreds said as a word ("বারোশো" = 1200): only ever a size here.
_HUNDREDS_RE = re.compile(_nfc(r"^\S+শো$"))

# Multi-word phrases folded to one lexicon word before splitting.
_PHRASES = [
    (re.compile(r"\bbed\s*rooms?\b", re.I), " bedroom "),
    (re.compile(_nfc(r"\bবেড\s*রুম\S*"), re.I), " বেডরুম "),
    (re.compile(_nfc(r"(?:স্কয়ার|স্কোয়ার|square|sq)\.?\s*(?:ফিট|ফুট|feet|foot|ft)\S*|বর্গ\s*ফুট\S*")), " sqft "),
    (re.compile(r"\bat\s+least\b"), " atleast "),
    (re.compile(r"\bat\s+most\b"), " atmost "),
    (re.compile(r"\bup\s*to\b"), " upto "),
    (re.compile(_nfc(r"\bto[\s-]*let\b|টু[\s-]*লেট")), " tolet "),
    (re.compile(_nfc(r"\bgas\s+line\b|গ্যাস\s+লাইন\S*")), " gas "),
    (re.compile(_nfc(r"\bcar\s+parking\b|কার\s+পার্কিং\S*")), " parking "),
    (re.compile(r"(\d+(?:\.\d+)?)\s*k\b"), r"\1 thousand "),
]

_SECTIONS = {"Mirpur": range(1, 15), "Uttara": range(1, 19), "Gulshan": range(1, 3)}


def _tokens(utterance: str) -> list[_Tok] | None:
    """The utterance as lexicon words, or None if any word isn't one."""
    text = _nfc(utterance).translate(_TO_ASCII_DIGITS).lower()
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"['’\"“”]", "", text)
    for pattern, repl in _PHRASES:
        text = pattern.sub(repl, text)
    # Sentence and clause ends are kept: "মিরপুর, ২ বেডরুম" is not section 2.
    text = re.sub(r"[,;:!?।॥]|(?<!\d)\.|\.(?!\d)", " , ", text)
    text = re.sub(r"[()\[\]/\-–—]", " ", text)
    out: list[_Tok] = []
    for raw in text.split():
        if raw == ",":
            out.append(_Tok("break"))
            continue
        tok = _token(raw)
        if tok is None:
            return None
        out.append(tok)
    return out


def _token(raw: str) -> _Tok | None:
    if m := _DIGITS_RE.match(raw):
        return _Tok("num", float(m.group(1)))
    if tok := _LEXICON.get(raw):
        return tok
    for suffix in _BN_SUFFIXES:
        if raw.endswith(suffix) and len(raw) > len(suffix):
            if tok := _LEXICON.get(raw[: -len(suffix)]):
                return _Tok(tok.kind, tok.value, suffixed=True, word=tok.word)
    if _HUNDREDS_RE.match(raw):
        return _Tok("hundreds")
    return None


def _criteria(utterance: str) -> dict | None:
    """The search arguments the utterance states on its own, in the extractor's
    shape (unset ones left out), or None unless every word is understood."""
    toks = _tokens(utterance)
    if toks is None:
        return None
    n = len(toks)

    def kind(j: int) -> str | None:
        return toks[j].kind if j < n else None

    location: str | None = None
    property_type: str | None = None
    home = False
    listing_type: str | None = None
    bedrooms: int | None = None
    amount: float | None = None
    markers: set[str] = set()
    budget_word = False
    amenities: list[str] = []

    i = 0
    while i < n:
        tok = toks[i]
        k = tok.kind
        if k == "loc":
            name = str(tok.value)
            i += 1
            if not tok.suffixed:
                section_word = kind(i) == "section"
                if section_word:
                    i += 1
                if kind(i) == "num":
                    # "Mirpur 2 bedroom": its section, or two bedrooms?
                    if toks[i].word or kind(i + 1) in ("bed", "unit", "taka", "sqft"):
                        return None
                    name = _section(name, float(toks[i].value))
                    if name is None:
                        return None
                    i += 1
                elif section_word:
                    return None
            if location not in (None, name):
                return None
            location = name
            continue
        if k in ("num", "hundreds", "unit"):
            j = i if k == "unit" else i + 1
            while kind(j) == "filler":
                j += 1
            unit = None
            if kind(j) == "unit":
                unit = float(toks[j].value)
                j += 1
                while kind(j) == "filler":
                    j += 1
            if kind(j) == "sqft":
                # A size: the extractor has no argument for it.
                i = j + 1
                continue
            if k != "num":
                return None
            value = float(tok.value)
            if kind(j) == "bed" and unit is None:
                if bedrooms is not None or value != int(value) or not 1 <= value <= 9:
                    return None
                bedrooms = int(value)
                i = j + 1
                continue
            if unit is None and tok.word:
                if value == 1:
                    # "এক ফ্ল্যাট", "one flat": an article, not a number.
                    i += 1
                    continue
                return None
            total = value * (unit or 1)
            if amount is not None or (unit is None and total < 1000):
                return None
            amount = total
            if kind(j) == "taka":
                j += 1
            i = j
            continue
        if k == "type":
            if property_type not in (None, tok.value):
                return None
            property_type = str(tok.value)
        elif k == "home":
            home = True
        elif k in ("rent", "sale"):
            if listing_type not in (None, k):
                return None
            listing_type = k
        elif k in ("max", "max_strict", "min_strict"):
            markers.add(k)
        elif k == "budget":
            budget_word = True
        elif k == "amenity":
            if tok.value not in amenities:
                amenities.append(str(tok.value))
        elif k not in ("filler", "break"):
            # A section, bedroom or taka word with no number beside it.
            return None
        i += 1

    if property_type is not None and home:
        return None
    search: dict = {}
    if amount is not None:
        if listing_type is None:
            # The extractor reads rent or sale off the amount ("15 হাজার" -> rent).
            return None
        if "min_strict" in markers:
            if markers & {"max", "max_strict"}:
                return None
            search["budget_min"] = amount
            search["budget_min_strict"] = True
        elif "max_strict" in markers:
            search["budget_max"] = amount
            search["budget_max_strict"] = True
        elif "max" in markers:
            search["budget_max"] = amount
        else:
            # "২০ হাজার টাকার ফ্ল্যাট": a ceiling, a floor or a rough figure?
            return None
    elif budget_word or markers - {"max"}:
        return None
    if location is not None:
        search["location"] = location
    if listing_type is not None:
        search["listing_type"] = listing_type
    if property_type is not None:
        search["property_type"] = property_type
    if bedrooms is not None:
        search["bedrooms"] = bedrooms
    if amenities:
        search["amenities"] = amenities
    return search or None


def _section(area: str, n: float) -> str | None:
    if n != int(n) or int(n) not in _SECTIONS.get(area, ()):
        return None
    return f"Uttara Sector {int(n)}" if area == "Uttara" else f"{area} {int(n)}"


_MORE_RE = re.compile(
    _nfc(r"(?:আরো|আরও|অন্য|আরে?া)\s*(?:কিছু|অপশন|গুলো)?\s*(?:দেখান|দেখাও|আছে)?|show\s+more|more\s+options"),
    re.I,
)


def fast_extract(
    utterance: str,
    history: list[Exchange] | None = None,
    last_search: dict | None = None,
    shown_listings: int = 0,
    allow_refine: bool = False,
) -> RouterArgs | None:
    """The search arguments for a plain first request or a follow-up refinement,
    or None to ask the extractor.
    When allow_refine is True and last_search is present, merges newly stated criteria
    into last_search in <1ms without hitting a remote model."""
    if not allow_refine:
        if last_search or shown_listings:
            return None
        if any(e.role == "user" for e in history or ()):
            return None
        search = _criteria(utterance)
        return RouterArgs(search=search) if search else None

    # Multi-turn fast refinement mode (used by prefetcher)
    search = _criteria(utterance)
    if search:
        if last_search:
            # Merge with existing criteria (new values override previous ones)
            merged = {**last_search, **search}
            return RouterArgs(search=merged)
        elif not any(e.role == "user" for e in history or ()):
            return RouterArgs(search=search)
    elif last_search and _MORE_RE.search(utterance):
        return RouterArgs(search={**last_search, "more": True})

    # Plain first turn without prior user turns
    if not last_search and not shown_listings and not any(e.role == "user" for e in history or ()):
        return RouterArgs(search=search) if search else None

    return None


def fast_location(utterance: str) -> str | None:
    """The one area the utterance asks about, read the same strict way, or None."""
    search = _criteria(utterance)
    return search.get("location") if search else None


def build_request(
    model: str,
    history: list[Exchange],
    utterance: str,
    last_search: dict | None,
    shown_listings: int = 0,
    reasoning_effort: str = "none",
) -> dict:
    """reasoning_effort: an extraction needs none, and every reasoning token is
    latency; a model that can't turn reasoning off fails the request (the LLM
    then calls the tools itself)."""
    lines = ["Conversation so far:"]
    lines += [f"{'Customer' if e.role == 'user' else 'Assistant'}: {e.text}" for e in history]
    if not history:
        lines.append("(none yet)")
    if last_search:
        criteria = ", ".join(f"{k}={v}" for k, v in last_search.items())
        lines.append(f"Last search: {criteria}; {shown_listings} listings shown so far.")
    else:
        lines.append("No search has been run yet.")
    lines.append(f"Customer's latest message: {utterance}")
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": "\n".join(lines)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "lookup_arguments", "strict": True, "schema": _SCHEMA},
        },
        # No temperature: OpenAI's reasoning models reject it, and with
        # require_parameters that leaves no endpoint at all.
        "max_tokens": 300,
        "reasoning": {"effort": reasoning_effort},
        # require_parameters: never routed to a provider that would ignore
        # response_format; sort: the fastest one. Customer speech: keep it out of
        # provider training data.
        "provider": {
            "require_parameters": True,
            "sort": "latency",
            "data_collection": "deny",
        },
    }


def parse(content: str) -> RouterArgs | None:
    """The model's JSON, with nulls dropped; None if it isn't the expected shape."""
    try:
        data = json.loads(content)
        # A false flag is the default, left out like a null.
        search = {
            k: v
            for k, v in data["search"].items()
            if v is not False and v not in (None, [], "")
        }
        offers = {k: v for k, v in data["offers"].items() if v not in (None, "")}
        query = data.get("knowledge_query") or None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    if query is not None and not isinstance(query, str):
        return None
    return RouterArgs(search=search, offers=offers, knowledge_query=query)


async def extract(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    payload: dict,
    timeout_s: float,
) -> RouterArgs | None:
    """The lookup arguments for the turn, or None on any error or timeout (the
    LLM then calls the tools itself, as without the router)."""
    started = time.perf_counter()
    try:
        response = await asyncio.wait_for(
            client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {api_key}"},
            ),
            timeout_s,
        )
        response.raise_for_status()
        body = response.json()
        content = body["choices"][0]["message"]["content"]
        usage = body.get("usage") or {}
        cost = usage.get("cost")
        usage_logger.info(
            "Router %s: %s input tokens, %s output, $%s, %dms",
            body.get("model") or payload.get("model"),
            usage.get("prompt_tokens", "?"),
            usage.get("completion_tokens", "?"),
            f"{cost:.6f}" if isinstance(cost, (int, float)) else "?",
            (time.perf_counter() - started) * 1000,
        )
    except (TimeoutError, asyncio.TimeoutError):
        logger.warning("turn router timed out after %.2fs", timeout_s)
        return None
    except Exception as exc:
        logger.warning("turn router failed: %s", exc)
        return None
    args = parse(content) if isinstance(content, str) else None
    if args is None:
        logger.warning("turn router returned unusable arguments: %r", content)
    return args
