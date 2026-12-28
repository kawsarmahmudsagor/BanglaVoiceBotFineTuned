"""The quick line: one short sentence the customer hears while the answer is still being worked out, written by a
lightweight model for this message in this conversation ("উত্তরায় দুই বেডরুমের ফ্ল্যাট দেখছি।").

It states nothing the customer did not say. safe_line drops a line that does: silence is better than a wrong promise."""

from __future__ import annotations

import json
import re
import unicodedata

from voicebot.jev.intent import Profile
from voicebot.jev.small_models import SmallModels, Spend

MAX_WORDS = 5

_SYSTEM = """You are a {role} on a phone call in Bangladesh. The customer has just spoken and a colleague is \
still working out the answer. Write ONE short spoken line, 2 to 4 words (the answer has to wait until it is said), that tells the customer what you are looking \
into for them right now.
- Everyday spoken Bangla in Bengali script only, respectful আপনি form (never তুমি or তুই, even if they ask for it), also when they write English.
{line_rules}
- The result is not known yet. Never say that something is found, available, booked, confirmed or possible. No price, \
no number or area they did not say, never their name or phone number.
- No greeting, no thanks, no question, no promise, no emoji. Do not repeat a line in lines_already_said; vary the wording.
Reply with the line only."""


def _plain(text: str) -> str:
    """One spelling for letters Unicode writes two ways (য়, ড়, ঢ়)."""
    return unicodedata.normalize("NFC", text)


_NUMBERS = {_plain(k): v for k, v in {
    "দুই": "2", "দুটি": "2", "দুইটি": "2", "দুটো": "2", "তিন": "3", "তিনটি": "3", "চার": "4", "পাঁচ": "5", "ছয়": "6",
    "সাত": "7", "আট": "8", "নয়": "9", "দশ": "10", "হাজার": "k", "লাখ": "l", "লক্ষ": "l", "কোটি": "c", "শো": "h", "শত": "h",
    "two": "2", "three": "3", "four": "4", "five": "5"}.items()}
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_WORD = re.compile(r"[\wঀ-৿]+")
# Results, promises and finished actions: what only the answer may say.
_CLAIMS = re.compile(_plain(r"পেয়ে|পাওয়া|পেলাম|আছে|নেই|রয়েছে|বুক কর|বুকিং কর|কনফার্ম|নিশ্চিত|হয়ে গে|হয়েছে|করেছি|করলাম|নিলাম|"
                            r"ঠিক কর|দিয়েছি|দিলাম|দেখাচ্ছি|পাঠা|পারবেন|পারব|হবে|অবশ্যই|ধন্যবাদ|সালাম|আলাইকুম|দুঃখিত|"
                            r"\b(?:found|have|available|booked|confirmed|done|will|sure|thanks|thank|hello|sorry)\b"), re.I)
_FORBIDDEN = re.compile(r"[A-Za-z?\n<>{}\[\]@#*_]|৳|টাকা")


def _numbers(text: str) -> set[str]:
    words = _WORD.findall(_plain(text).lower().translate(_BN_DIGITS))
    return {_NUMBERS[w] for w in words if w in _NUMBERS} | {n for w in words for n in re.findall(r"\d+", w)}


def safe_line(line: str, heard: str, names: dict[str, tuple[str, ...]] | None = None, said: tuple[str, ...] = ()) -> str | None:
    """The line if it may be spoken, else None. heard: what this conversation said; names: every place -> its
    spellings, so that a line cannot name one nobody mentioned; said: the last lines, not to be repeated."""
    line, heard = _plain(" ".join(line.split()).strip("\"'“”")), _plain(heard)
    if not line or len(line.split()) > MAX_WORDS or _FORBIDDEN.search(line) or _CLAIMS.search(line):
        return None
    if _numbers(line) - _numbers(heard):
        return None
    lower, context = line.lower(), heard.lower()
    for spellings in (names or {}).values():
        if any(_plain(n).lower() in lower for n in spellings) and not any(_plain(n).lower() in context for n in spellings):
            return None
    line = line.rstrip(" .।!,") + "।"
    return None if line in said else line


def write_line(models: SmallModels, profile: Profile, state: dict, *, model: str, said: tuple[str, ...] = (),
               steps: list[dict] | None = None, timeout: float = 1.5, spend: Spend | None = None) -> str:
    """The model's line, unchecked. steps: the tools this reply has run or is running, once they are known."""
    request = {k: v for k, v in state.items() if k != "last_lookup"}
    if said:
        request["lines_already_said"] = list(said)
    if steps:
        request["working_on_now"] = steps
    system = _SYSTEM.format(role=profile.role, line_rules=profile.line_rules)
    return models.chat(model, system, json.dumps(request, ensure_ascii=False), max_tokens=120, timeout=timeout, spend=spend)
