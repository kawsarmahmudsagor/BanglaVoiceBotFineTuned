"""Quick replies: a small, fast model makes a gated voice call feel quicker.

Jev already says which lookup each finished turn needs (turn_judge.LOOKUP_KEY).
That one answer picks the path (route):

- "fast": no lookup is needed (a greeting, thanks, a question about what was
  already said), so the small model answers the turn itself. It sees the whole
  conversation and the same instructions, plus FAST_RULES, and has no tools but
  end_call. When the turn needs anything it can't answer from the conversation
  it writes HANDOFF and nothing else, and the main model answers instead
  (stream_fast hands off without a word of it spoken).
- "filler": a search is needed, so the small model writes one short line ("let
  me find those for you") that is spoken until the main model's reply starts
  (compose_filler): while the search runs, and after it in front of the reply
  if the line is ready before the reply's first words, else dropped. The line
  states no facts: safe_filler drops one with numbers, money or contact details
  the customer didn't say.

Anything less sure stays on the main model, as without quick replies.
"""

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import httpx
from livekit.agents import APIConnectOptions, llm
from livekit.agents.voice.generation import INSTRUCTIONS_MESSAGE_ID

from app.agent import speech_numbers, turn_gate, turn_router
from app.agent.audio_cache import AudioCache, extract_entities, get_audio_cache
from app.agent.quick_models import reasoning_for
from app.agent.turn_judge import Exchange, Judgement
from app.agent.userdata import BookingState
from app.config import Settings
from app.services.agent_config_service import ResolvedAgentConfig

logger = logging.getLogger("agent.quick_reply")
usage_logger = logging.getLogger("agent.usage")

Route = Literal["fast", "filler"]

# The small model's way of saying "the main model should answer this".
HANDOFF = "[[MAIN]]"

FILLER_MAX_WORDS = 12
# How many earlier lines the filler is told not to repeat.
_AVOID = 5
# Latin words that make a turn with no Banglish word a full English sentence.
_ENGLISH_SENTENCE_MIN_WORDS = 4

_NUMBER_RE = re.compile(r"\d+")  # Bangla digits too
_MONEY_RE = re.compile(r"৳|\$|\btk\b|taka|টাকা|\blakh|\bcrore|লাখ|লক্ষ|কোটি", re.IGNORECASE)
# A phone number (seven or more digits, spaces and dashes allowed) or an email.
_CONTACT_RE = re.compile(r"\+?\d(?:[\s-]?\d){6,}|\S+@\S+\.\w+")

FAST_RULES = f"""

# Quick answer mode
You are answering this one turn quickly, from the conversation alone, with no tools except end_call.
Reply in the language of the customer's latest message (LANGUAGE above), whatever earlier turns used.
When the customer wraps up or says goodbye (also informally: tata, bye bye, আসি তাহলে, রাখি তাহলে,
ভালো থাকবেন), follow the instructions above for ending the call.
Answer only when everything you need was already said in this conversation or is in the instructions above:
greetings, thanks, small talk, goodbyes, or repeating or explaining something already said.
Reply with exactly {HANDOFF} and nothing else when the customer:
- asks for any listing, price, availability, offer, discount, fee or policy detail not already said;
- wants to search, or gives or changes what they are looking for (area, budget, rent or buy, bedrooms);
- wants to book, change or cancel a viewing, or gives a date, time, name or phone number;
- shows interest in a property, or asks for a follow-up or a call back;
- asks anything you are not sure you can answer from the conversation.
Never guess a fact. When in doubt, reply with exactly {HANDOFF}."""

_FILLER_SYSTEM = """You write the line a real-estate agency's phone assistant says the moment a customer \
finishes speaking, while the full answer is still being looked up by someone else. It is spoken aloud.
Write one short, warm, natural spoken sentence (under 10 words) that fits this request and tells the \
customer you are on it. Vary it: pick a different style each time, whichever suits the request:
- echo what they asked for ("Gulshan, three bedrooms. Okay.", "গুলশানে তিন বেডরুম, ওকে।");
- a short reaction and the next step ("Okay, searching Dhanmondi now.", "ওকে, ধানমন্ডিতে সার্চ করছি।", \
"ঠিক আছে, আমি দেখছি।");
- a plain, warm wait ("Sure, one moment.", "জি, এক মিনিট।", "অবশ্যই, একটু চেক করছি।", \
"জি, একটু ওয়েট করুন।");
- a professional, to-the-point line ("Checking availability for you.", "এভেইলেবিলিটি চেক করছি।", \
"লিস্টিং দেখছি।");
- by request type: a search names the area or type ("গুলশানের ফ্ল্যাট সার্চ করছি।"); a price or offer \
question says so ("দামটা চেক করছি।"); a viewing says so ("ভিজিটের টাইম চেক করছি।"); \
anything vague stays simple ("ঠিক আছে, আমি দেখছি।").
Language: the language of the customer's NEW message alone. Bangla (in Bengali script or written in \
Latin letters) gets a Bangla line in Bengali script, in the respectful আপনি form, in the way people \
actually speak, not a word-for-word translation. Use everyday English words in Bengali script where \
Bangla speakers do (চেক, সার্চ, ওকে, ভিজিট, ওয়েট); say "দাম", not "প্রাইস". Never use literary Bangla \
words such as মিলিয়ে, যাচাই, ঘেঁটে, খুলছি. When you echo an amount or a number the customer said, \
say it in the customer's language: Bangla words for Bangla ("পঞ্চাশ লাখের মধ্যে, ওকে।", never "ফিফটি \
লাখ"), English words for English. English gets an English line.
Never state a price, a number, availability, or a result of your own (only echo what the customer \
said), and never describe how many or how good the \
results are (nothing is found yet; there may be none). Never answer the question; never promise an \
outcome; never say a person is joining. No greeting, no question, no emoji.
Don't repeat any of the lines listed as already said, nor their verb or sentence shape.
Reply with JSON only: {"text": "..."}"""


@dataclass
class QuickReplyRuntime:
    """One session's quick-reply state: the config switches, the OpenRouter
    connection, and the filler lines said so far."""

    config: ResolvedAgentConfig
    settings: Settings
    api_key: str
    client: httpx.AsyncClient
    audio_cache: AudioCache | None = None
    said: list[str] = field(default_factory=list)
    # What the small model is doing, for the run log: "asked", "wrote ...", "timed out".
    on_event: Callable[[str], None] | None = None
    _fast_llm: llm.LLM | None = None

    @property
    def fast_answer(self) -> bool:
        return self.config.quick_reply_enabled and self.config.quick_fast_answer

    @property
    def filler(self) -> bool:
        return self.config.quick_reply_enabled and self.config.quick_filler

    def fast_llm(self) -> llm.LLM:
        """Built on first use, so a call that never takes the fast path never
        opens its connection."""
        if self._fast_llm is None:
            self._fast_llm = build_fast_llm(self.config, self.settings, self.api_key)
        return self._fast_llm

    def avoid(self, utterance: str) -> list[str]:
        """The last lines said in the utterance's script: a line in the other
        language would pull the new one toward it."""
        script = turn_gate.classify_script(utterance)
        return [line for line in self.said if turn_gate.classify_script(line) == script][-_AVOID:]

    async def compose(
        self, utterance: str, lookup: str | None, history: list[Exchange]
    ) -> str | None:
        avoid_list = self.avoid(utterance)
        # 1. Instant predefined query-relevant quick response (<1ms)
        fast_line = fast_filler(utterance, lookup, history, avoid_list, cache=self.audio_cache)
        if fast_line is not None:
            if self.on_event is not None:
                self.on_event(f'filler: picked instant line "{fast_line}"')
            return fast_line

        # 2. Fallback to model if no predefined template matched
        return await compose_filler(
            self.client,
            self.settings.openrouter_base_url,
            self.api_key,
            self.config.quick_reply_model,
            utterance,
            lookup,
            history,
            avoid_list,
            timeout_s=self.settings.filler_timeout_ms / 1000,
            on_event=self.on_event,
        )


# "in <area>" for the Bangla filler lines, by the area turn_router.fast_location names.
_BN_IN_AREA = {
    "Mirpur": "মিরপুরে",
    "Uttara": "উত্তরায়",
    "Gulshan": "গুলশানে",
    "Banani": "বনানীতে",
    "Dhanmondi": "ধানমন্ডিতে",
    "Mohammadpur": "মোহাম্মদপুরে",
    "Lalmatia": "লালমাটিয়ায়",
    "Baridhara": "বারিধারায়",
    "Bashundhara": "বসুন্ধরায়",
    "Mohakhali": "মহাখালীতে",
    "Badda": "বাড্ডায়",
    "Rampura": "রামপুরায়",
    "Khilgaon": "খিলগাঁওয়ে",
    "Farmgate": "ফার্মগেটে",
    "Motijheel": "মতিঝিলে",
    "Purbachal": "পূর্বাচলে",
    "Savar": "সাভারে",
    "Tongi": "টঙ্গীতে",
    "Pallabi": "পল্লবীতে",
    "Shyamoli": "শ্যামলীতে",
    "Kazipara": "কাজীপাড়ায়",
    "Shewrapara": "শেওড়াপাড়ায়",
    "Niketan": "নিকেতনে",
    "Aftabnagar": "আফতাবনগরে",
    "Malibagh": "মালিবাগে",
    "Moghbazar": "মগবাজারে",
    "Mirpur DOHS": "মিরপুর ডিওএইচএসে",
}

_BN_AREA_NAME = {
    "Mirpur DOHS": "মিরপুর ডিওএইচএস",
    "Mirpur": "মিরপুর",
    "Uttara": "উত্তরা",
    "Gulshan": "গুলশান",
    "Banani": "বনানী",
    "Dhanmondi": "ধানমন্ডি",
    "Mohammadpur": "মোহাম্মদপুর",
    "Lalmatia": "লালমাটিয়া",
    "Baridhara": "বারিধারা",
    "Bashundhara": "বসুন্ধরা",
    "Mohakhali": "মহাখালী",
    "Badda": "বাড্ডা",
    "Rampura": "রামপুরা",
    "Khilgaon": "খিলগাঁও",
    "Farmgate": "ফার্মগেট",
    "Motijheel": "মতিঝিল",
    "Purbachal": "পূর্বাচল",
    "Savar": "সাভার",
    "Tongi": "টঙ্গী",
    "Pallabi": "পল্লবী",
    "Shyamoli": "শ্যামলী",
    "Kazipara": "কাজীপাড়া",
    "Shewrapara": "শেওড়াপাড়া",
    "Niketan": "নিকেতন",
    "Aftabnagar": "আফতাবনগর",
    "Malibagh": "মালিবাগ",
    "Moghbazar": "মগবাজার",
}

_EXCLUSION_RE = re.compile(
    r"ছাড়া|বাদে|without|except|other\s+than|দেখবো\s*না|দেখব\s*না|যাব\s*না|যাবো\s*না|থাকব\s*না|থাকবো\s*না|নেব\s*না|নেবো\s*না|চাই\s*না|পছন্দ\s*না|বাদ",
    re.I,
)

_ALL_LOC_MATCHERS: list[tuple[str, re.Pattern]] = [
    ("Mirpur DOHS", re.compile(r"মিরপুর\s*ডিওএইচএস|মিরপুর\s*ডি\s*ও\s*এইচ\s*এস|ডিওএইচএস|mirpur\s*dohs|dohs", re.I)),
    ("Mohammadpur", re.compile(r"মোহাম্মদপুর|মোহাম্মাদপুর|মোহাম্মদ|মোহামদপুর|মোহামদ|mohammadpur|mohammodpur", re.I)),
    ("Mirpur", re.compile(r"মিরপুর|মীরপুর|mirpur", re.I)),
    ("Uttara", re.compile(r"উত্তরা|uttara", re.I)),
    ("Gulshan", re.compile(r"গুলশান|gulshan", re.I)),
    ("Banani", re.compile(r"বনানী|banani", re.I)),
    ("Dhanmondi", re.compile(r"ধানমন্ডি|ধানমণ্ডি|ধানমন্ডী|dhanmondi", re.I)),
    ("Lalmatia", re.compile(r"লালমাটিয়া|লালমাটিয়া|lalmatia", re.I)),
    ("Bashundhara", re.compile(r"বসুন্ধরা|বসুন্দরা|bashundhara", re.I)),
    ("Baridhara", re.compile(r"বারিধারা|baridhara", re.I)),
    ("Mohakhali", re.compile(r"মহাখালী|mohakhali", re.I)),
    ("Badda", re.compile(r"বাড্ডা|badda", re.I)),
    ("Rampura", re.compile(r"রামপুরা|rampura", re.I)),
    ("Khilgaon", re.compile(r"খিলগাঁও|khilgaon", re.I)),
    ("Farmgate", re.compile(r"ফার্মগেট|farmgate", re.I)),
    ("Motijheel", re.compile(r"মতিঝিল|motijheel", re.I)),
    ("Purbachal", re.compile(r"পূর্বাচল|purbachal", re.I)),
    ("Savar", re.compile(r"সাভার|savar", re.I)),
    ("Tongi", re.compile(r"টঙ্গী|tongi", re.I)),
    ("Pallabi", re.compile(r"পল্লবী|pallabi", re.I)),
    ("Shyamoli", re.compile(r"শ্যামলী|shyamoli", re.I)),
    ("Kazipara", re.compile(r"কাজীপাড়া|কাজিপাড়া|kazipara", re.I)),
    ("Shewrapara", re.compile(r"শেওড়াপাড়া|শেওরাপাড়া|shewrapara", re.I)),
    ("Niketan", re.compile(r"নিকেতন|niketan", re.I)),
    ("Aftabnagar", re.compile(r"আফতাবনগর|aftabnagar", re.I)),
    ("Malibagh", re.compile(r"মালিবাগ|malibagh", re.I)),
    ("Moghbazar", re.compile(r"মগবাজার|moghbazar", re.I)),
]

_FALLBACK_LOC_MATCHERS = _ALL_LOC_MATCHERS

_NEGATION_AFTER_RE = re.compile(
    r"^(?:[তেএয়র]|তে|এ|য়|র|ের|য়ের)?\s*(?:দেখবো\s*না|দেখব\s*না|যাব\s*না|যাবো\s*না|থাকব\s*না|থাকবো\s*না|নেব\s*না|নেবো\s*না|চাই\s*না|পছন্দ\s*না|হবে\s*না|না|নয়|বাদে|ছাড়া|বাদ|বাদ\s*দিন|বাদ\s*দিয়ে|without|except|not)",
    re.I,
)

_NEGATION_BEFORE_RE = re.compile(
    r"(?:না|নয়|বাদে|ছাড়া|বাদ|without|except|no|not)\s*(?:আমি|তাহলে|আর|তো|হলে)?\s*$",
    re.I,
)

_AFFIRMATIVE_AFTER_RE = re.compile(
    r"^(?:[তেএয়র]|তে|এ|য়|র|ের|য়ের)?\s*(?:দিকে|চাই|নেব|নেবো|দেখব|দেখবো|খুঁজছি|খুঁজছিলাম|ভালো|হলে\s*ভালো|পছন্দ|হবে|prefer|want|in)",
    re.I,
)


def extract_intended_area(utterance: str) -> str | None:
    """Extracts the intended area, properly handling Bengali negation and location switching.
    e.g. 'উত্তরাতে দেখবো না। ধানমন্ডির দিকে নিতে চাই' -> 'Dhanmondi' (Uttara negated, Dhanmondi affirmed).
    'মিরপুর ছাড়া অন্য কোথাও ফ্ল্যাট আছে?' -> None (Mirpur is excluded)."""
    if not utterance or not utterance.strip():
        return None

    matches: list[tuple[int, int, str]] = []
    for name, pat in _ALL_LOC_MATCHERS:
        for m in pat.finditer(utterance):
            matches.append((m.start(), m.end(), name))

    if not matches:
        return None

    matches.sort(key=lambda x: x[0])

    candidates: list[tuple[str, bool, bool]] = []
    for start, end, name in matches:
        before = utterance[max(0, start - 25):start]
        after = utterance[end:min(len(utterance), end + 35)]

        is_negated = bool(_NEGATION_AFTER_RE.search(after) or _NEGATION_BEFORE_RE.search(before))
        is_affirmative = bool(_AFFIRMATIVE_AFTER_RE.search(after))

        candidates.append((name, is_negated, is_affirmative))

    # 1. Filter out negated locations completely
    non_negated = [(name, aff) for name, neg, aff in candidates if not neg]
    if not non_negated:
        return None

    # 2. If any affirmative location exists, pick the last affirmative one
    affirmatives = [name for name, aff in non_negated if aff]
    if affirmatives:
        return affirmatives[-1]

    # 3. Otherwise, pick the last non-negated area
    return non_negated[-1][0]


_CORRECTION_OR_NEGATION_RE = re.compile(
    r"\b(?:বলি\s*নাই|বলিনি|বলি\s*নেই|বলছি\s*না|বলতেছি\s*না|বললাম\s*না)\b|"
    r"\b(?:চাচ্ছিলাম\s*না|চাচ্ছি\s*না|চাই\s*না|চাইনে|চাইছি\s*না)\b|"
    r"\b(?:করব\s*না|করবো\s*না|করছি\s*না|করতে\s*চাই\s*না)\b|"
    r"\b(?:আসব\s*না|আসবো\s*না|যাব\s*না|যাবো\s*না|আসতে\s*চাই\s*না|আসতে\s*চাচ্ছি(?:লাম)?\s*না|যেতে\s*চাই\s*না)\b|"
    r"\b(?:দেখব\s*না|দেখবো\s*না|দেখতে\s*(?:আসব|যাব)?\s*না|দেখতে\s*চাই\s*না|দেখতে\s*চাচ্ছি(?:লাম)?\s*না)\b|"
    r"\b(?:পারব\s*না|পারবো\s*না|সম্ভব\s*না|হবে\s*না|লাগবে\s*না|দরকার\s*(?:নেই|নাই)|উচিত\s*না)\b|"
    r"\b(?:ভুল\s*(?:বুঝেছেন|বলেছেন|হয়েছে)|ভুল|তা\s*না|এমন\s*না)\b|"
    r"(?:^|[।,?!]|\s)(?<!কি\s)(?<!কি)(?:না|নয়|নাই|নেই)\b|"
    r"\b(?:not|no|don't|dont|didn't|didnt|never|cancel|cancelled|wrong|mistake)\b",
    re.I,
)

_VIEWING_OR_BOOKING_NEGATION_RE = re.compile(
    r"(?:বলি\s*নাই|বলিনি|বলি\s*নেই|চাচ্ছিলাম\s*না|চাচ্ছি\s*না|চাই\s*না|করব\s*না|করবো\s*না|যাব\s*না|যাবো\s*না|আসব\s*না|আসবো\s*না|পারব\s*না|পারবো\s*না|লাগবে\s*না|দরকার\s*(?:নেই|নাই)|হবে\s*না|না\s*না|ভুল|সম্ভব\s*না).*(?:ভিউ|ভিউয়িং|view|viewing|ভিজিট|visit|বুক|বুকিং|booking|শিডিউল|schedule|অ্যাপয়েন্টমেন্ট|appointment|লাইভ|দেখতে|দেখা|আসতে)|"
    r"(?:ভিউ|ভিউয়িং|view|viewing|ভিজিট|visit|বুক|বুকিং|booking|শিডিউল|schedule|অ্যাপয়েন্টমেন্ট|appointment|লাইভ|দেখতে|দেখা|আসতে).*(?:বলি\s*নাই|বলিনি|বলি\s*নেই|চাচ্ছিলাম\s*না|চাচ্ছি\s*না|চাই\s*না|করব\s*না|করবো\s*না|যাব\s*না|যাবো\s*না|আসব\s*না|আসবো\s*না|পারব\s*না|পারবো\s*না|লাগবে\s*না|দরকার\s*(?:নেই|নাই)|হবে\s*না|না|নয়|নাই|নেই|সম্ভব\s*না)|"
    r"^(?:জি\s*)?(?:না|নয়|no)\b|"
    r"\b(?:not|don't|dont|didn't|didnt)\s+(?:want|need|mean|say)\b.*(?:view|viewing|visit|book|booking|schedule|appointment)",
    re.I,
)

_BOOKING_CONFIRM_RE = re.compile(
    r"confirm|কনফার্ম|"
    r"বুক\s*(?:করুন|করেন|করা|দিন|দেন|ফেলুন)|"
    r"বুকিং\s*(?:করুন|করেন|করা|দিন|দেন|কনফার্ম|নিশ্চিত)|"
    r"বুকিংটি\s*(?:করুন|করেন|করা|দিন|দেন|কনফার্ম|নিশ্চিত)|"
    r"বুকিংটা\s*(?:করুন|করেন|করা|দিন|দেন|কনফার্ম|নিশ্চিত)|"
    r"নিশ্চিত\s*(?:করুন|করেন|করা|দিন|দেন|হবে|হোক)|"
    r"(?:জি|হ্যাঁ|হুম)\s*(?:নিশ্চিত|কনফার্ম|করেন|করুন|করে\s*(?:দিন|দেন|ফেলুন)|দিন|দেন|হবে|ঠিক\s*আছে)|"
    r"(?:জি|হ্যাঁ|হুম)?\s*নিশ্চিত|"
    r"final|ফাইনালাইজ",
    re.I,
)
_SIZE_OR_SPEC_QUESTION_RE = re.compile(
    r"(?:কত|কেমন)\s*(?:স্কয়ার|স্কয়ার|বর্গফুট|sqft|square\s*feet|square\s*ft|ফিট|সাইজ|বড়|বড়)|"
    r"(?:সাইজ|স্কয়ার\s*ফিট|স্কয়ার\s*ফিট|বর্গফুট|square\s*feet|sqft)\s*(?:কত|কেমন)|"
    r"(?:কয়|কয়|কত|how\s*many)\s*(?:টা|টি)?\s*(?:বেডরুম|রুম|bedroom|কামরা)|"
    r"(?:বেডরুম|রুম|bedroom)\s*(?:কয়টা|কয়টা|কয়টি|কতটি|কতগুলো)|"
    r"কেমন\s*সাইজ|কতটুকু|কতখানি|"
    r"গ্যাস(?:\s*কানেকশন)?\s*(?:আছে|কিনা|কি\s*না)|"
    r"লিফট\s*(?:আছে|কিনা|কি\s*না)|"
    r"পার্কিং\s*(?:আছে|কিনা|কি\s*না)|"
    r"(?:কোন|কত)\s*তলায়?",
    re.I,
)
_SIZE_QUESTION_RE = _SIZE_OR_SPEC_QUESTION_RE
_DAY_TERMS = r"(?:আজ(?:কে)?|কালকে?|আগামীকাল|পরশু|শনিবার|রবিবার|সোমবার|মঙ্গলবার|বুধবার|বৃহস্পতিবার|শুক্রবার)"
_TIME_TERMS = r"(?:(?:সকাল|সন্ধ্যা|বিকাল|দুপুর|রাত)?\s*(?:[০-৯0-9]{1,2}|এক|দুই|তিন|চার|পাঁচ|ছয়|সাত|আট|নয়|দশ|এগারো|বারো)\s*টায়?)"
_TIME_EXPR_RE = re.compile(
    rf"(?:{_DAY_TERMS}\s+{_TIME_TERMS})|{_TIME_TERMS}|{_DAY_TERMS}",
    re.I,
)
_WHY_OR_DIFF_RE = re.compile(
    r"(?:দামের|ভাড়ার|প্রাইস\s*এর)?\s*(?:পার্থক্য|difference|তুলনা)|"
    r"(?:দাম|ভাড়া|price|rent)\s*(?:কেন|কিভাবে|কীভাবে)?\s*(?:কম|বেশি|পার্থক্য|differ)|"
    r"কেন\s*(?:এত|এতো)?\s*(?:বেশি|কম|দামি|সস্তা)|"
    r"(?:এত|এতো)\s*(?:বেশি|কম)\s*কেন|"
    r"why\s*(?:is\s*it\s*)?(?:so\s*)?(?:expensive|cheap|high|low|different)|"
    r"\bdifference\s*in\s*price\b",
    re.I,
)
_HOW_TO_VISIT_RE = re.compile(
    r"(?:কীভাবে|কিভাবে|how)\s*(?:(?:ফ্ল্যাট|বাসা|apartment|flat|জায়গা|লোকেশন)?\s*)?"
    r"(?:দেখতে\s*(?:আসতে|যেতে|পারি|পারব|যাব|আসব)|দেখা\s*যাবে|ভিজিট\s*করতে|আসতে\s*পারি|যেতে\s*পারি|আসা\s*যাবে|যাওয়া\s*যাবে)|"
    r"(?:কীভাবে|কিভাবে|how)\s*(?:দেখবো|দেখব|ভিজিট\s*করব|ভিজিট\s*করবো)|"
    r"(?:দেখতে|ভিজিট\s*করতে|আসার|যাওয়ার)\s*(?:নিয়ম|উপায়|প্রসেস|পদ্ধতি|কীভাবে|কিভাবে|how)|"
    r"how\s*(?:can|do)\s*i\s*(?:come\s*to\s*)?(?:visit|view|see)\b",
    re.I,
)
_BOOKING_OR_VISIT_RE = re.compile(
    r"(?:(?:লাইভ\s*)?ভিউ(?:য়িং)?|viewing|view\b|ভিজিট|visit|অ্যাপয়েন্টমেন্ট|appointment)\s*(?:করতে|নিতে|চাই|হবে|বুক|শিডিউল|দিন|দেন|করা|করবো|করব|নেব|নেবো)|"
    r"(?:ফ্ল্যাট|বাসা|apartment|flat|property|বাড়ি|option|অপশন)?\s*(?:দেখতে|ভিজিট\s*করতে)\s*(?:চাই|চাচ্ছি|চাচ্ছিলাম|আসব|যাব|পারি|পারব|ইচ্ছুক|যাওয়া\s*যাবে|আসা\s*যাবে)|"
    r"(?:বুকিং|বুক|booking|book)\s*(?:করতে|দিতে|নিতে|হবে|চাই|চাচ্ছি|চাচ্ছিলাম|করবো|করব)|"
    r"(?:want|like|wish|schedule|book)\s*(?:to\s*)?(?:view|visit|see|book)\b",
    re.I,
)
_BUDGET_RE = re.compile(
    r"\b(?:বাজেট|budget)\b|"
    r"(?:বাজেটের|budget\s*এর)\s*(?:মধ্যে|কাছাকাছি)?|"
    r"(?:দাম|price|ভাড়া|rent)\s*(?:কত|কেমন|বেশি|কম)|"
    r"(?:[০-৯0-9]+|দশ|পনেরো|বিশ|পঁচিশ|তিরিশ|চল্লিশ|পঞ্চাশ|\b[a-z]+)\s*(?:হাজার|লাখ|কোটি|lakh|crore|k)\s*(?:টাকার|টাকা)?\s*(?:মধ্যে|বাজেটে|হলে)",
    re.I,
)
_EXTRA_COST_RE = re.compile(
    r"এক্সট্রা|extra\s*cost|অতিরিক্ত\s*(?:খরচ|চার্জ|কস্ট)?|additional\s*cost|হিডেন\s*(?:খরচ|কস্ট|চার্জ)|hidden\s*cost|"
    r"সার্ভিস\s*চার্জ|service\s*charge|ইউটিলিটি|utility|বিল|bills?|"
    r"(?:আর\s*কোনো|অন্য\s*কোনো|কোনো)\s*(?:এক্সট্রা|অতিরিক্ত|হিডেন)?\s*(?:খরচ|কস্ট|চার্জ)|"
    r"(?:খরচ|কস্ট|চার্জ)\s*আছে",
    re.I,
)
_CLARIFY_CHOICE_RE = re.compile(
    r"(?:আমি\s*)?(.+?)\s*(?:-?এর|-?র)?\s*কথা\s*(?:বলছি|বলছিলাম)",
    re.I,
)


def _detect_bedrooms_bn(text: str) -> str | None:
    # Use Bengali words so they contain zero digits and pass safe_filler unconditionally
    if re.search(r"(?:এক|১|1)\s*(?:টি|টা)?\s*(?:রুম|বেডরুম|bed|bedroom|কামরা)", text, re.I):
        return "এক রুমের"
    if re.search(r"(?:দুই|২|2)\s*(?:টি|টা)?\s*(?:রুম|বেডরুম|bed|bedroom|কামরা)", text, re.I):
        return "দুই রুমের"
    if re.search(r"(?:তিন|৩|3)\s*(?:টি|টা)?\s*(?:রুম|বেডরুম|bed|bedroom|কামরা)", text, re.I):
        return "তিন রুমের"
    if re.search(r"(?:চার|৪|4)\s*(?:টি|টা)?\s*(?:রুম|বেডরুম|bed|bedroom|কামরা)", text, re.I):
        return "চার রুমের"
    if re.search(r"(?:পাঁচ|৫|5)\s*(?:টি|টা)?\s*(?:রুম|বেডরুম|bed|bedroom|কামরা)", text, re.I):
        return "পাঁচ রুমের"
    return None


def _detect_size_bn(text: str) -> str | None:
    # Do not mistake money/taka amounts for square footage sizes
    # e.g., "পনেরো হাজার টাকা" is rent/budget, NOT 1000 sqft!
    if re.search(r"(?:বারোশো|বারোশ|১২০০|1200)(?!\s*(?:টাকা|টাকার|taka|bdt|ভাড়া))", text, re.I):
        return "বারোশো স্কয়ার ফিটের"
    if re.search(r"(?:পনেরোশো|পনেরোশ|১৫০০|1500)(?!\s*(?:টাকা|টাকার|taka|bdt|ভাড়া))", text, re.I):
        return "পনেরোশো স্কয়ার ফিটের"
    if re.search(r"(?:তেরোশো|তেরোশ|১৩০০|1300)(?!\s*(?:টাকা|টাকার|taka|bdt|ভাড়া))", text, re.I):
        return "তেরোশো স্কয়ার ফিটের"
    if re.search(r"(?:চৌদ্দশো|চৌদ্দশ|১৪০০|1400)(?!\s*(?:টাকা|টাকার|taka|bdt|ভাড়া))", text, re.I):
        return "চৌদ্দশো স্কয়ার ফিটের"
    if re.search(r"(?:ষোলোশো|ষোলোশ|১৬০০|1600)(?!\s*(?:টাকা|টাকার|taka|bdt|ভাড়া))", text, re.I):
        return "ষোলোশো স্কয়ার ফিটের"
    if re.search(r"(?:এক\s*হাজার|১০০০|1000)\s*(?:স্কয়ার\s*ফিট|স্কয়ার\s*ফিট|বর্গফুট|sqft)", text, re.I):
        return "এক হাজার স্কয়ার ফিটের"
    if re.search(r"\b(?:এক\s*হাজার|১০০০)\b", text, re.I) and not re.search(r"টাকা|টাকার|bdt|taka|ভাড়া", text, re.I):
        return "এক হাজার স্কয়ার ফিটের"
    return None


def _detect_bedrooms_en(text: str) -> str | None:
    if re.search(r"(?:one|1)\s*(?:bed|bedroom|room)", text, re.I):
        return "one-bedroom"
    if re.search(r"(?:two|2)\s*(?:bed|bedroom|room)", text, re.I):
        return "two-bedroom"
    if re.search(r"(?:three|3)\s*(?:bed|bedroom|room)", text, re.I):
        return "three-bedroom"
    if re.search(r"(?:four|4)\s*(?:bed|bedroom|room)", text, re.I):
        return "four-bedroom"
    return None


# ১. চেক করা বা তথ্য যাচাই করার সময়
CATEGORY_1_CHECKING = [
    "একটু সময় দিন, দেখছি।",
    "জি, আমি চেক করছি।",
    "জি, এক্ষুনি দেখছি।",
    "এক মিনিট, চেক করে জানাচ্ছি।",
    "একটু অপেক্ষা করুন, প্লিজ।",
    "জি, বিষয়টা একটু যাচাই করছি।",
    "আমি একটু বিস্তারিত দেখে নিচ্ছি।",
    "একটু সময় দিন, খুঁজে দেখছি।",
    "তথ্যটা বের করছি।",
    "যাচাই করে বলছি।",
    "বিস্তারিত দেখে জানাচ্ছি।",
    "জি, একটু মিলিয়ে নিচ্ছি।",
    "জি, বিষয়টা খতিয়ে দেখছি।",
    "জি, বিষয়টা নিশ্চিত হয়ে নিচ্ছি।",
]

# ২. বুঝতে পারা বা সম্মতি
CATEGORY_2_UNDERSTANDING = [
    "জি, বুঝতে পেরেছি।",
    "আচ্ছা, আমি দেখছি।",
    "জি, ঠিক আছে।",
    "বুঝতে পেরেছি, একটু সময় দিন।",
    "জি, আপনার প্রশ্নটা বুঝতে পেরেছি।",
    "আচ্ছা, বিষয়টা দেখছি।",
    "জি, এটা চেক করছি।",
    "বুঝতে পারছি, যাচাই করে নিচ্ছি।",
    "জি, বিষয়টা বুঝেছি।",
]

# ৩. এখানে [X]-এর জায়গায় কাস্টমারের প্রশ্ন বা বিষয় বসবে (Query Tail Echo)
CATEGORY_3_TEMPLATES = [
    "ঠিক আছে, {x}-এর তথ্য যাচাই করে জানাচ্ছি।",
    "জি, {x}-এর বিস্তারিত দেখছি।",
    "জি, {x}, বিস্তারিত দেখাচ্ছি।",
    "জি, {x}-এর অপশনগুলো দেখছি।",
    "জি, {x} নিয়ে আপনাকে জানাচ্ছি।",
    "আপনি {x}-এর কথা বলছিলেন, দেখছি।",
    "ঠিক আছে, {x}-এর সর্বশেষ আপডেটটা চেক করছি।",
    "জি, {x}-এর তথ্য দেখছি, একটু সময় দিন।",
    "জি, {x}-এর রিকোয়েস্টটা দেখছি।",
]

# ৪. দ্রুত সাধারণ সম্মতি ও প্রতিক্রিয়া
CATEGORY_4_AFFIRMATIONS = [
    "অবশ্যই, দেখছি।",
    "জি, নিশ্চয়ই।",
    "আচ্ছা, এক্ষুনি দেখছি।",
    "জি, আমি সাহায্য করছি।",
    "ঠিক আছে, দেখছি।",
    "জি, আপনাকে জানাচ্ছি।",
    "জি, একটু দেখছি।",
    "আচ্ছা, বিষয়টা দেখছি।",
    "জি, বলছি আপনাকে।",
    "একটু সময় দিন, দেখছি।",
    "আচ্ছা, চেক করে জানাচ্ছি।",
    "একটু অপেক্ষা করুন, প্লিজ।",
    "জি, আমি দেখছি কী করা যায়।",
    "আচ্ছা, আপনাকে জানাচ্ছি।",
    "জি, আপনার বিষয়টা দেখছি।",
    "আচ্ছা, যাচাই করে বলছি।",
]


def extract_bn_tail_x(utterance: str, area_name: str | None = None) -> tuple[str | None, list[str]]:
    """Extracts the [X] slot for the customer's query tail (e.g. 'মিরপুরে ফ্ল্যাট',
    'মিরপুরে তিন রুমের ফ্ল্যাট', 'বারোশো স্কয়ার ফিটের বাসা', 'বাজেট', 'ভিজিটের শিডিউল')."""
    loc_bn = _BN_IN_AREA.get(area_name) if area_name else None
    bed_bn = _detect_bedrooms_bn(utterance)
    size_bn = _detect_size_bn(utterance)
    entities: list[str] = []

    if area_name:
        entities.append(f"loc_{area_name.lower()}")
    if bed_bn:
        entities.append(bed_bn)
    if size_bn:
        entities.append(size_bn)

    # If user specifically said "বাসা খুঁজছিলাম" or "বাসা খুঁজছি"
    if loc_bn and re.search(r"বাসা\s*খুঁজ", utterance, re.I):
        return f"{loc_bn} বাসা খুঁজছিলেন", entities

    # 1. Combined Area + Bedroom + Size
    if loc_bn and bed_bn and size_bn:
        return f"{loc_bn} {bed_bn} {size_bn} ফ্ল্যাট", entities
    # 2. Combined Area + Bedroom
    if loc_bn and bed_bn:
        return f"{loc_bn} {bed_bn} ফ্ল্যাট", entities
    # 3. Combined Area + Size
    if loc_bn and size_bn:
        return f"{loc_bn} {size_bn} ফ্ল্যাট", entities
    # 4. Combined Bedroom + Size
    if bed_bn and size_bn:
        return f"{bed_bn} {size_bn} ফ্ল্যাট", entities
    # 5. Area alone
    if loc_bn:
        return f"{loc_bn} ফ্ল্যাট", entities
    # 6. Bedroom alone
    if bed_bn:
        return f"{bed_bn} ফ্ল্যাট", entities
    # 7. Size alone
    if size_bn:
        return f"{size_bn} ফ্ল্যাট", entities
    # 8. Budget
    if _BUDGET_RE.search(utterance):
        entities.append("budget")
        return "বাজেট", entities
    # 9. How to visit / viewing process
    if not _CORRECTION_OR_NEGATION_RE.search(utterance) and _HOW_TO_VISIT_RE.search(utterance):
        entities.append("visit_process")
        return "ভিউয়িং-এর প্রক্রিয়া", entities
    # 10. Booking / Visit (affirmative only)
    if not _CORRECTION_OR_NEGATION_RE.search(utterance) and _BOOKING_OR_VISIT_RE.search(utterance):
        entities.append("visit")
        return "ভিজিটের সময়", entities
    # 11. Difference / Price reason
    if _WHY_OR_DIFF_RE.search(utterance):
        entities.append("difference")
        return "দামের পার্থক্য", entities

    return None, entities


def _get_opener(line: str) -> str:
    cleaned = line.strip()
    if cleaned.startswith("ঠিক আছে"):
        return "ঠিক আছে"
    parts = cleaned.split(",")
    first = parts[0].strip().split()[0] if parts[0].strip() else ""
    return first


def wants_bangla(utterance: str, history: list[Exchange] | None = None) -> bool:
    """Whether the quick line for `utterance` should be Bangla.

    Bengali script or Banglish words mean Bangla, and a full sentence with
    neither is English. A short Latin reply ("okay", "yes", "booking") says
    nothing either way, so it follows the customer's own recent turns -- never
    the agent's, which open in Bangla even for an English caller."""
    if turn_gate.classify_script(utterance) == "bn":
        return True
    banglish = speech_numbers.banglish_word_count(utterance)
    if banglish >= 2:
        return True
    if banglish == 0 and len(re.findall(r"[A-Za-z]+", utterance)) >= _ENGLISH_SENTENCE_MIN_WORDS:
        return False
    for exchange in reversed(history or []):
        if exchange.role != "user":
            continue
        if turn_gate.classify_script(exchange.text) == "bn" or speech_numbers.banglish_word_count(exchange.text) >= 2:
            return True
        if turn_gate.classify_script(exchange.text) == "en":
            return False
    return banglish > 0


def fast_filler(
    utterance: str,
    lookup: str | None,
    history: list[Exchange] | None = None,
    avoid: list[str] | None = None,
    cache: AudioCache | None = None,
) -> str | None:
    """Selects an instant, natural, query-relevant quick response (0ms).
    Incorporate comprehensive Bangla quick response examples, dynamic [X] query
    tail echoes, non-repetitive phrasing, and audio cache prioritization for
    immediate ~0ms reuse."""
    if not utterance or not utterance.strip():
        return None

    avoid_set = set(avoid or [])
    recent_openers = set()
    for line in (avoid or [])[-3:]:
        op = _get_opener(line)
        if op:
            recent_openers.add(op)

    is_bn = wants_bangla(utterance, history)

    area = extract_intended_area(utterance)

    candidates: list[str] = []
    x_tail: str | None = None
    time_match = _TIME_EXPR_RE.search(utterance)
    is_negated = bool(_CORRECTION_OR_NEGATION_RE.search(utterance))
    is_booking_negation = bool(_VIEWING_OR_BOOKING_NEGATION_RE.search(utterance))

    if is_bn:
        loc_bn = _BN_IN_AREA.get(area) if area else None

        # 0. User is correcting, declining, or negating viewing/booking/visiting
        # (e.g. "জি আমি তো আপনাকে বলি নাই যে আমি live viewing করব", "জি আমি দেখতে আসতে চাচ্ছিলাম না")
        if is_booking_negation or (is_negated and not loc_bn and not _EXTRA_COST_RE.search(utterance)):
            candidates = [
                "জি, বুঝতে পেরেছি, একটু সময় দিন।",
                "ঠিক আছে, আমি দেখছি।",
                "জি, বুঝতে পারছি, এক মিনিট।",
                "আচ্ছা, বিষয়টা বুঝতে পেরেছি, এক মিনিট।",
                "ঠিক আছে, দেখছি, একটু সময় দিন।",
            ]
        # 1. Booking Confirmation intent ("জি, এহ booking টি confirm করুন।")
        elif not is_negated and _BOOKING_CONFIRM_RE.search(utterance):
            candidates = [
                "জি, বুকিংটি নিশ্চিত করছি, একটু সময় দিন।",
                "ঠিক আছে, এখনই বুকিংটা নিশ্চিত করে দিচ্ছি।",
                "জি, আপনার বুকিংটা কনফার্ম করছি, একটু অপেক্ষা করুন।",
                "ঠিক আছে, বুকিংটি প্রসেস করে নিচ্ছি।",
            ]
        # 2. Size or property specification question ("হ্যাঁ, কত স্কয়ার ফিটের বাসা এটা?", "তের হাজার পাঁচশ টাকা যে option সেটা কত square feet এবং কত কয়টা bedroom?")
        elif _SIZE_OR_SPEC_QUESTION_RE.search(utterance):
            candidates = [
                "জি, ফ্ল্যাটটির সাইজ এবং স্কয়ার ফিটের তথ্য দেখছি, একটু সময় দিন।",
                "ফ্ল্যাটটির সাইজ এবং বেডরুমের বিবরণ দেখছি, একটু অপেক্ষা করুন।",
                "জি, এই ফ্ল্যাটটির বিস্তারিত তথ্য চেক করছি, একটু সময় দিন।",
                "একটু সময় দিন, ফ্ল্যাটটির বিস্তারিত দেখে নিচ্ছি।",
                "জি, ফ্ল্যাটটির স্পেসিফিকেশন ও সাইজ চেক করছি।",
            ]
        # 3. Extra cost / charges intent ("এটার সাথে কি কোনো আরও এক্সট্রা কস্ট আছে? চাব্বিশ হাজার টাকার মধ্যে")
        elif _EXTRA_COST_RE.search(utterance):
            candidates = [
                "এক্সট্রা কস্ট আছে কিনা দেখে জানাচ্ছি, একটু সময় দিন।",
                "অতিরিক্ত খরচ বা চার্জের তথ্য দেখছি, একটু সময় দিন।",
                "জি, কোনো এক্সট্রা চার্জ বা খরচ আছে কিনা দেখছি, একটু অপেক্ষা করুন।",
                "ঠিক আছে, অতিরিক্ত কোনো খরচ আছে কিনা চেক করে জানাচ্ছি।",
                "ফ্ল্যাটটির এক্সট্রা কোনো খরচ আছে কিনা তা দেখে নিচ্ছি, একটু সময় দিন।",
            ]
        # 4. Clarifying a specific property / choice ("মিরপুর ডিওএইচএস এর কথা বলছি", "কাজীপাড়ারটার কথা বলছি")
        elif (choice_match := _CLARIFY_CHOICE_RE.search(utterance)):
            choice_raw = choice_match.group(1).strip("।,?! ")
            choice_clean = re.sub(r"^(?:জি|হুম|হ্যাঁ|না|মি\.|আমি)\s*", "", choice_raw).strip()
            if choice_clean:
                candidates = [
                    f"জি, {choice_clean}-এর বিস্তারিত তথ্য দেখছি, একটু সময় দিন।",
                    f"ঠিক আছে, {choice_clean}-এর অপশনগুলো দেখছি, এক মিনিট।",
                    f"জি, {choice_clean}-এর তথ্য চেক করছি, একটু অপেক্ষা করুন।",
                ]
        # 5. Visit time scheduling intent ("সকাল আটটায়", "আগামীকাল", "শনিবার বিকাল ৩টায়")
        elif not is_negated and time_match:
            t_str = time_match.group().strip("।,?! ")
            verb = "দেখতে" if ("দেখতে" in utterance or "দেখা" in utterance) else "আসতে"
            candidates = [
                f"আপনি {t_str} {verb} চাচ্ছিলেন, ঠিক আছে, আপনার রিকোয়েস্টটি প্রসেস করছি।",
                f"আপনি {t_str} {verb} চাচ্ছিলেন, ঠিক আছে, আপনার রিকোয়েস্টটা প্রসেস করছি।",
                f"ঠিক আছে, আপনি {t_str} {verb} চাচ্ছেন, আপনার রিকোয়েস্টটি প্রসেস করে নিচ্ছি।",
                f"জি, আপনি {t_str} {verb} চাচ্ছিলেন, একটু সময় দিন, রিকোয়েস্টটি প্রসেস করছি।",
                f"ঠিক আছে, আপনি {t_str} {verb} চাচ্ছিলেন, সময়টা দেখে নিচ্ছি, একটু অপেক্ষা করুন।",
            ]
        # 6. Property search with specific area (e.g. "ধানমন্ডির দিকে নিতে চাই", "মিরপুরে")
        elif loc_bn:
            area_already_discussed = False
            if area and history:
                for ex in history[-4:]:
                    if area.lower() in ex.text.lower() or (_BN_AREA_NAME.get(area) and _BN_AREA_NAME[area] in ex.text):
                        area_already_discussed = True
                        break

            if _BUDGET_RE.search(utterance):
                candidates = [
                    f"জি, {loc_bn} আপনার বাজেটের মধ্যে অপশনগুলো দেখছি, একটু সময় দিন।",
                    f"{loc_bn} আপনার বাজেটের ফ্ল্যাটগুলো চেক করছি, একটু অপেক্ষা করুন।",
                    f"জি, {loc_bn} এই বাজেটের মধ্যে কী কী আছে দেখছি।",
                    f"ঠিক আছে, {loc_bn} আপনার বাজেটের ফ্ল্যাটগুলো দেখে জানাচ্ছি।",
                ]
            elif area_already_discussed:
                candidates = [
                    f"জি, {loc_bn} এই অপশনগুলোর বিস্তারিত দেখছি, একটু সময় দিন।",
                    f"ঠিক আছে, {loc_bn} ফ্ল্যাটের তথ্য দেখছি, একটু অপেক্ষা করুন।",
                    f"জি, {loc_bn} বিস্তারিত তথ্য দেখছি, এক মিনিট।",
                    "জি, বিস্তারিত দেখে নিচ্ছি, একটু সময় দিন।",
                ]
            else:
                x_tail, entities = extract_bn_tail_x(utterance, area)
                if x_tail:
                    if "খুঁজছিলেন" in x_tail:
                        candidates.append(f"জি, {x_tail}, বিস্তারিত দেখাচ্ছি।")
                    for tmpl in CATEGORY_3_TEMPLATES:
                        candidates.append(tmpl.format(x=x_tail))
                candidates.extend(CATEGORY_1_CHECKING)
                candidates.extend(CATEGORY_4_AFFIRMATIONS)
                candidates.extend(CATEGORY_2_UNDERSTANDING)
        # 6.5. Inquiring how to visit/view ("আমি কীভাবে দেখতে আসতে পারি?", "কিভাবে দেখতে পারি?", "কীভাবে দেখা যাবে?")
        elif not is_negated and _HOW_TO_VISIT_RE.search(utterance):
            candidates = [
                "আমাদের লাইভ ভিউয়িং-এর ব্যবস্থা আছে, আপনি সরাসরি লোকেশনে এসে দেখতে পারবেন, বিস্তারিত বলছি।",
                "আমাদের লাইভ ভিউয়িং-এর ব্যবস্থা আছে, আপনি সরাসরি এসে দেখতে পারবেন, বিস্তারিত জানাচ্ছি।",
                "আমাদের লাইভ ভিউয়িং-এর অপশন আছে, বিস্তারিত জানাচ্ছি।",
                "জি, আপনি সরাসরি লোকেশনে এসে দেখতে পারবেন, বিস্তারিত বলছি।",
                "জি, আপনি সরাসরি এসে দেখতে পারবেন, বিস্তারিত জানিয়ে দিচ্ছি।",
                "জি, ভিউয়িং-এর প্রক্রিয়াটি জানিয়ে দিচ্ছি, একটু সময় দিন।",
                "ঠিক আছে, কীভাবে দেখতে আসতে পারবেন বিস্তারিত জানাচ্ছি, একটু সময় দিন।",
            ]
        # 7. General booking or visit inquiry without area ("ফ্ল্যাটটি view করতে চাই", "দেখতে চাই")
        elif not is_negated and _BOOKING_OR_VISIT_RE.search(utterance):
            candidates = [
                "ঠিক আছে, আপনার ভিউয়িং রিকোয়েস্টটি প্রসেস করছি, একটু সময় দিন।",
                "জি, ফ্ল্যাটটি দেখার রিকোয়েস্ট প্রসেস করছি, একটু অপেক্ষা করুন।",
                "ঠিক আছে, লাইভ ভিউয়িংয়ের ব্যবস্থা করছি, একটু সময় দিন।",
                "জি, ভিউয়িংয়ের রিকোয়েস্টটা দেখে নিচ্ছি, একটু অপেক্ষা করুন।",
                "ঠিক আছে, আপনার রিকোয়েস্টটি প্রসেস করে নিচ্ছি, একটু অপেক্ষা করুন।",
            ]
        # 8. Budget without specific area ("আমার বাজেট দশ হাজারের মধ্যে")
        elif _BUDGET_RE.search(utterance):
            candidates = [
                "আপনার বাজেটের মধ্যে অপশনগুলো দেখছি, একটু সময় দিন।",
                "জি, আপনার বাজেটের ফ্ল্যাটগুলো দেখছি, একটু অপেক্ষা করুন।",
                "ঠিক আছে, আপনার বাজেটের মধ্যে কী কী আছে চেক করে জানাচ্ছি।",
                "জি, এই বাজেটের ফ্ল্যাটগুলো দেখছি, একটু সময় দিন।",
                "আপনার বাজেটের মধ্যে উপযুক্ত ফ্ল্যাটগুলো খুঁজছি, একটু সময় দিন।",
            ]
        # 9. Current offers / discounts
        elif lookup == "offers" or "অফার" in utterance:
            candidates = [
                "জি, বর্তমান অফার এবং ডিসকাউন্টগুলো দেখছি।",
                "অফারগুলো যাচাই করে আপনাকে জানাচ্ছি।",
                "একটু সময় দিন, অফারগুলো দেখছি।",
                "জি, অফারের বিষয়টা চেক করছি।",
            ]
        # 10. Other search criteria (bedrooms, specific size, etc.)
        else:
            x_tail, entities = extract_bn_tail_x(utterance, area)
            if x_tail:
                if "খুঁজছিলেন" in x_tail:
                    candidates.append(f"জি, {x_tail}, বিস্তারিত দেখাচ্ছি।")
                for tmpl in CATEGORY_3_TEMPLATES:
                    candidates.append(tmpl.format(x=x_tail))

            candidates.extend(CATEGORY_1_CHECKING)
            candidates.extend(CATEGORY_4_AFFIRMATIONS)
            candidates.extend(CATEGORY_2_UNDERSTANDING)
    else:
        loc_en = area
        bed_en = _detect_bedrooms_en(utterance)

        if is_booking_negation or (is_negated and not loc_en):
            candidates = [
                "Certainly, understood, one moment please.",
                "Of course, looking into that for you right now.",
                "Sure, I understand, let me check that for you.",
            ]
        elif not is_negated and _BOOKING_CONFIRM_RE.search(utterance):
            candidates = [
                "Certainly, confirming your booking right now.",
                "Of course, processing your booking confirmation right away.",
                "Sure, finalizing your appointment now.",
                "One moment, confirming your viewing schedule.",
            ]
        elif _SIZE_OR_SPEC_QUESTION_RE.search(utterance):
            candidates = [
                "Checking the square footage and size details for you right now.",
                "One moment, looking up the exact size of this apartment.",
                "Certainly, checking the apartment dimensions for you.",
            ]
        elif not is_negated and time_match:
            candidates = [
                "Certainly, checking the viewing schedule for you.",
                "One moment, processing your viewing request.",
                "Sure, noting your preferred time and checking availability.",
            ]
        elif _EXTRA_COST_RE.search(utterance):
            candidates = [
                "Checking if there are any extra costs or charges, one moment.",
                "Looking into additional fees or service charges for you.",
                "Let me check the extra costs and utilities for this property.",
            ]
        elif loc_en:
            if _BUDGET_RE.search(utterance):
                candidates = [
                    f"Certainly! Looking up homes in {loc_en} within your budget.",
                    f"Checking available options in {loc_en} around that price.",
                ]
            elif bed_en:
                candidates = [
                    f"Certainly! Looking up {bed_en} homes in {loc_en} right now.",
                    f"Of course! Finding the best {bed_en} options in {loc_en}.",
                    f"Yes, checking {bed_en} properties in {loc_en} for you.",
                ]
            else:
                candidates = [
                    f"Certainly! Looking up the best homes in {loc_en} right now.",
                    f"Yes, checking the finest properties in {loc_en} for you.",
                    f"Of course! Finding the best options in {loc_en} right away.",
                    f"Sure! Let me show you what we have in {loc_en}.",
                ]
        elif _BUDGET_RE.search(utterance):
            candidates = [
                "Looking up the best options within your budget right now.",
                "Certainly, checking available properties in your price range.",
                "One moment, finding apartments that match your budget.",
            ]
        elif not is_negated and _HOW_TO_VISIT_RE.search(utterance):
            candidates = [
                "We offer live in-person viewings, let me explain how you can visit.",
                "You can visit the property directly, let me share the details.",
                "Let me explain how in-person viewings work, one moment.",
            ]
        elif not is_negated and _BOOKING_OR_VISIT_RE.search(utterance):
            candidates = [
                "Certainly, checking the viewing schedule for you.",
                "One moment, processing your viewing request.",
                "Sure, noting your preferred time and checking availability.",
            ]
        elif bed_en:
            candidates = [
                f"Certainly! Finding the finest {bed_en} homes for you.",
                f"Of course! Pulling up available {bed_en} properties right away.",
                f"Yes, looking up matching {bed_en} apartments right now.",
            ]
        elif lookup == "offers":
            candidates = [
                "Certainly! Checking our current offers and discounts for you.",
                "Let me pull up the best special offers for you right away.",
            ]
        elif lookup == "knowledge_base":
            candidates = [
                "Let me check that information for you right now.",
                "Certainly, verifying those details for you right away.",
            ]
        elif lookup == "listings":
            candidates = [
                "Certainly! Pulling up the finest listings for you right now.",
                "Of course! Finding the best matching properties for you right away.",
                "Yes, checking our available options for you right now.",
                "Sure! Looking up the best homes for you right away.",
            ]
        else:
            candidates = [
                "Certainly! Looking into that for you right now.",
                "Of course! Checking that for you right away.",
                "One moment, processing your request.",
                "Sure! Let me check that for you right now.",
            ]

    # Filter candidates that pass safe_filler and are not in avoid_set
    valid_candidates: list[str] = []
    for cand in candidates:
        if cand not in avoid_set and safe_filler(cand, utterance) is not None:
            valid_candidates.append(cand)

    if not valid_candidates:
        # Fallback: prefer candidates not spoken immediately before
        safe_cands = [c for c in candidates if safe_filler(c, utterance) is not None]
        if not safe_cands:
            return None
        last_said = avoid_list[-1] if avoid_list else None
        different = [c for c in safe_cands if c != last_said]
        return different[0] if different else safe_cands[0]

    tailored_set = set()
    if is_bn:
        if x_tail:
            tailored_set.update(tmpl.format(x=x_tail) for tmpl in CATEGORY_3_TEMPLATES)
        if (
            (not is_negated and _BOOKING_CONFIRM_RE.search(utterance))
            or _SIZE_OR_SPEC_QUESTION_RE.search(utterance)
            or _BUDGET_RE.search(utterance)
            or (not is_negated and time_match)
            or (not is_negated and _BOOKING_OR_VISIT_RE.search(utterance))
            or is_booking_negation
        ):
            tailored_set.update(candidates[:4])
    else:
        tailored_set.update(candidates[:3])

    # Score candidates for selection:
    # 1. Tailored to customer query (+200): prioritizes echoing customer's area, bedroom, size, or topic
    # 2. Fresh opener (+100): avoid repeating "জি,", "আচ্ছা,", "অবশ্যই,", "একটু" consecutively
    # 3. Audio cache hit (+80 to +100): if cached audio is available, prioritize it for instant ~0ms TTFB
    def _score(cand: str) -> float:
        score = 0.0
        if cand in tailored_set:
            score += 200.0

        opener = _get_opener(cand)
        if opener and opener not in recent_openers:
            score += 100.0

        if cache is not None:
            match = cache.find(cand, min_similarity=0.82)
            if match is not None:
                score += 80.0 + (match[1] * 20.0)

        return score

    # Sort candidates by score descending
    valid_candidates.sort(key=_score, reverse=True)
    return valid_candidates[0]


def quick_on(config: ResolvedAgentConfig) -> bool:
    return config.quick_reply_enabled and (config.quick_fast_answer or config.quick_filler)


def booking_in_progress(userdata: object) -> bool:
    pending = getattr(userdata, "pending_booking", None)
    return pending is not None and pending.state != BookingState.booked


_SUBSTANTIVE_QUESTION_RE = re.compile(
    r"কেন|কিভাবে|কীভাবে|কারণ|পার্থক্য|তুলনা|কম|বেশি|দাম|টাকা|প্রাইস|price|fixed|ফিক্সড|নেগোশিয়েবল|negotiable|কমে|বাড়তি|"
    r"কমানো|কমান|কমবে|রাখা\s*যায়|রাখবেন|ছাড়|অফার|ডিসকাউন্ট|offer|discount|ভাড়া|ভাড়াটা|rent|"
    r"ফ্ল্যাট|বাসা|বাড়ি|রুম|বেড|বেডরুম|বাথরুম|স্কয়ার|স্কয়ার|বর্গফুট|sqft|ফ্লোর|floor|লিফট|lift|পার্কিং|parking|গ্যাস|gas|"
    r"মিরপুর|উত্তরা|গুলশান|বনানী|ধানমন্ডি|মোহাম্মদপুর|বারিধারা|বসুন্ধরা|মহাখালী|বাড্ডা|লালমাটিয়া|সেক্টর|সেকশন|sector|section|block|ব্লক|"
    r"আসা|আসতে|দেখব|দেখবো|দেখা|দেখতে|ভিজিট|ভিউয়িং|শিডিউল|শিডিউলিং|বুক|বুকিং|visit|viewing|schedule|appointment|book|booking|"
    r"সময়|কখন|কয়টা|কয়টায়|কাল|আগামীকাল|পরশু|সকাল|সন্ধ্যা|রাত|দুপুর|দিন|তারিখ|টাইম|time|tomorrow|morning|night|available|"
    r"পছন্দ|নেব|নেবো|নিতে\s*চাই|চাই|হবে|হবে\s*কি|হবে\s*না|যায়|যাবে|যাওয়া\s*যায়|সম্ভব|possible|interested|"
    r"বিস্তারিত|জানতে|তথ্য|details|info|information|why|how|differ|cheap|difference",
    re.I,
)


def route(
    judgement: Judgement | None,
    userdata: object,
    config: ResolvedAgentConfig,
    settings: Settings,
    *,
    text: str | None = None,
    closing: bool = False,
) -> Route | None:
    """Which quick path an accepted turn takes; None = the main model, as
    without quick replies. closing: the gate took the turn as a goodbye
    (turn_gate.is_closing) without asking Jev -- it needs no lookup, and ending
    the call is the one tool the small model has."""
    if not config.quick_reply_enabled:
        return None
    if closing:
        if config.quick_fast_answer and not booking_in_progress(userdata):
            return "fast"
        return None
    if judgement is None or judgement.lookup is None:
        return None
    lookup_p = judgement.lookup_p or 0.0
    turn_text = text or getattr(judgement, "text", "") or ""

    # If quick filler is enabled:
    # 1. Any substantive turn (questions, viewing, scheduling, preferences, pricing) gets an instant filler
    if config.quick_filler and turn_text and _SUBSTANTIVE_QUESTION_RE.search(turn_text):
        return "filler"

    # 2. When Jev assigns a lookup (listings, offers, knowledge_base)
    if judgement.lookup in ("listings", "offers", "knowledge_base"):
        if config.quick_filler:
            if turn_text or lookup_p >= settings.router_min_p:
                return "filler"

    if judgement.lookup == "none":
        if (
            config.quick_fast_answer
            and lookup_p >= settings.quick_route_min_p
            and not booking_in_progress(userdata)
        ):
            return "fast"
        return None

    if config.quick_filler and lookup_p >= settings.router_min_p:
        return "filler"
    return None


def build_fast_llm(config: ResolvedAgentConfig, settings: Settings, api_key: str) -> llm.LLM:
    from livekit.plugins import openai

    return openai.LLM(
        model=config.quick_reply_model,
        api_key=api_key,
        base_url=settings.openrouter_base_url,
        temperature=config.temperature,
        max_completion_tokens=config.max_output_tokens,
        extra_body={"reasoning": reasoning_for(config.quick_reply_model)},
    )


def end_call_tools(tools: Sequence[llm.Tool]) -> list[llm.Tool]:
    """A new list with only the end_call tool: the caller's list is synced back
    into the turn's tools by the library, so it must not change."""
    return [tool for tool in tools if isinstance(tool, llm.FunctionTool) and tool.id == "end_call"]


def fast_chat_ctx(chat_ctx: llm.ChatContext) -> llm.ChatContext:
    """The conversation for the small model: the agent's instructions plus
    FAST_RULES, without tool calls (fewer tokens, and no other model's tool
    calls for it to choke on). copy() is shallow, so the instructions message is
    replaced, never changed in place -- that would put FAST_RULES into the main
    model's prompt for the rest of the call."""
    ctx = chat_ctx.copy(exclude_function_call=True)
    idx = ctx.index_by_id(INSTRUCTIONS_MESSAGE_ID)
    if idx is not None and ctx.items[idx].type == "message":
        old = ctx.items[idx]
        ctx.items[idx] = llm.ChatMessage(
            id=INSTRUCTIONS_MESSAGE_ID,
            role="system",
            content=[(old.text_content or "") + FAST_RULES],
            created_at=old.created_at,
        )
    else:
        ctx.items.insert(
            0, llm.ChatMessage(id=INSTRUCTIONS_MESSAGE_ID, role="system", content=[FAST_RULES])
        )
    return ctx


class Handoff(Exception):
    """The small model can't answer this turn: the main model should."""


async def stream_fast(
    fast_llm: llm.LLM,
    chat_ctx: llm.ChatContext,
    tools: Sequence[llm.Tool],
    *,
    buffer_chars: int,
    first_chunk_timeout_s: float,
) -> AsyncIterator[llm.ChatChunk | str]:
    """The small model's answer. Raises Handoff before yielding anything when it
    writes HANDOFF, fails, is too slow to start, or says nothing. The first
    buffer_chars are held back so a HANDOFF is never spoken; once text has gone
    out a later error just ends the answer."""
    held = ""
    yielded = False
    try:
        async with fast_llm.chat(
            chat_ctx=chat_ctx, tools=list(tools), conn_options=APIConnectOptions(max_retry=0)
        ) as stream:
            chunks = stream.__aiter__()
            first = True
            while True:
                try:
                    if first:
                        async with asyncio.timeout(first_chunk_timeout_s):
                            chunk = await chunks.__anext__()
                        first = False
                    else:
                        chunk = await chunks.__anext__()
                except StopAsyncIteration:
                    break
                delta = chunk.delta
                if delta is None:
                    continue
                if delta.tool_calls:
                    if HANDOFF in held:
                        raise Handoff()
                    if held:
                        yield held.replace(HANDOFF, "")
                        held = ""
                    yielded = True
                    yield chunk
                    continue
                text = delta.content or ""
                if not text:
                    continue
                if yielded:
                    out, held = _split_marker_tail((held + text).replace(HANDOFF, ""))
                    if out:
                        yield out
                    continue
                held += text
                if HANDOFF in held:
                    raise Handoff()
                if len(held) >= buffer_chars:
                    # A HANDOFF cut in two stays held until the rest shows it.
                    out, held = _split_marker_tail(held)
                    if out:
                        yielded = True
                        yield out
    except Handoff:
        raise
    except Exception as exc:
        if not yielded:
            raise Handoff() from exc
        logger.warning("fast answer stopped early: %s", exc)
        return
    if not yielded:
        if HANDOFF in held or not held.strip():
            raise Handoff()
    if held:
        yield held


def _split_marker_tail(text: str) -> tuple[str, str]:
    """(text to say, a trailing start of HANDOFF to hold back)."""
    for size in range(min(len(HANDOFF) - 1, len(text)), 0, -1):
        if text.endswith(HANDOFF[:size]):
            return text[:-size], text[-size:]
    return text, ""


def safe_filler(text: str, utterance: str) -> str | None:
    """The line, if it is one: short, and stating no number, price or contact of
    its own (which could only be a guess -- nothing has been looked up yet).
    Numbers the customer said may be echoed."""
    text = " ".join(text.split())
    if not text or len(text.split()) > FILLER_MAX_WORDS:
        return None
    if _CONTACT_RE.search(text):
        return None
    if not set(_NUMBER_RE.findall(text)) <= set(_NUMBER_RE.findall(utterance)):
        return None
    if _MONEY_RE.search(text) and not _MONEY_RE.search(utterance):
        return None
    if text.rstrip().endswith(("?", "？")) and "তাই তো" not in text:
        return None
    return text


def build_filler_request(
    model: str,
    utterance: str,
    lookup: str | None,
    history: list[Exchange],
    avoid: list[str],
) -> dict:
    lines = ["Conversation so far:"]
    lines += [f"{'Customer' if e.role == 'user' else 'Assistant'}: {e.text}" for e in history]
    if not history:
        lines.append("(none yet)")
    if lookup:
        lines.append(f"What is being looked up: {lookup.replace('_', ' ')}.")
    if avoid:
        lines.append("Already said (don't repeat): " + " | ".join(avoid))
    lines.append(f"Customer's new message: {utterance}")
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": _FILLER_SYSTEM},
            {"role": "user", "content": "\n".join(lines)},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0,
        "max_tokens": 120,
        "reasoning": reasoning_for(model),
        # Customer speech: keep it out of provider training data.
        "provider": {"sort": "latency", "data_collection": "deny"},
    }


async def compose_filler(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    utterance: str,
    lookup: str | None,
    history: list[Exchange],
    avoid: list[str],
    *,
    timeout_s: float,
    on_event: Callable[[str], None] | None = None,
) -> str | None:
    """A filler line for the turn, or None on any error, timeout or unsafe line."""
    payload = build_filler_request(model, utterance, lookup, history, avoid)
    started = time.perf_counter()

    def note(text: str) -> None:
        if on_event is not None:
            on_event(f"filler: {text}")

    note(f"asking {model} for a line")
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
            "Filler %s: %s input tokens, %s output, $%s, %dms",
            body.get("model") or model,
            usage.get("prompt_tokens", "?"),
            usage.get("completion_tokens", "?"),
            f"{cost:.6f}" if isinstance(cost, (int, float)) else "?",
            (time.perf_counter() - started) * 1000,
        )
        text = json.loads(content)["text"]
    except (TimeoutError, asyncio.TimeoutError):
        logger.info("filler timed out after %.2fs", timeout_s)
        note(f"{model} timed out after {timeout_s:.2f} s, no line")
        return None
    except Exception as exc:
        logger.warning("filler failed: %s", exc)
        note(f"{model} failed ({exc}), no line")
        return None
    took = time.perf_counter() - started
    line = safe_filler(text, utterance) if isinstance(text, str) else None
    if line is None:
        logger.info("filler dropped: %r", text)
        note(f'{model} wrote "{text}" in {took:.2f} s, dropped (unsafe or too long)')
    else:
        note(f'{model} wrote "{line}" in {took:.2f} s')
    return line
