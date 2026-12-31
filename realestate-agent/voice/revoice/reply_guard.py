"""Stops a reply from saying a viewing is booked when it isn't, or a price nobody gave it, before it is spoken.

The text is checked clause by clause (up to a comma or a sentence end), which the voice waits for anyway, so the first
sound comes no later. From a false clause on the reply is dropped, and a fixed, true line takes its place at the end;
a tool that makes the claim true meanwhile (the booking going through, a new lookup) lets the reply go on.
"""

import json
import logging
import re

from reapp.agent import booking_consent, client_history
from reapp.agent.booking import missing_fields
from reapp.agent.booking_consent import nfc
from reapp.agent.userdata import BookingState, SessionUserdata
from voicebot.bn.speech_text import _NUMBER_FORMS, _RESPELLINGS, _bn_words

log = logging.getLogger(__name__)

_END = r"(?![ঀ-৿])"
_DONE = (r"(?:হয়ে\s*(?:গেছে|গেল|গেলো|গিয়েছে)|হয়েছে|হলো|সম্পন্ন|কমপ্লিট|করা\s*(?:হয়েছে|হলো|হয়ে\s*গেছে)|"
         r"করে\s*(?:দিয়েছি|দিলাম|ফেলেছি|ফেললাম|রেখেছি|রাখলাম)|করেছি|করলাম)")
# "বুক হয়ে গেছে" on its own; "কনফার্ম হয়েছে" and the like only next to a word for the viewing.
_BOOKED = re.compile(nfc(rf"(?:বুক|বুকিং|বুকিংটা|বুকিংটি)\s*{_DONE}{_END}"))
_VIEWING = re.compile(nfc(r"ভিউয়িং|বুকিং|অ্যাপয়েন্টমেন্ট|এপয়েন্টমেন্ট"))
_SETTLED = re.compile(nfc(rf"(?:কনফার্ম|কনফার্মড|নিশ্চিত|শিডিউল|ফাইনাল|ঠিক)\s*{_DONE}{_END}"))

_BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_NUMBER = r"\d[\d,]*(?:\.\d+)?"
_UNITS = {"হাজার": 1e3, "লাখ": 1e5, "লক্ষ": 1e5, "কোটি": 1e7, "thousand": 1e3, "k": 1e3, "lakh": 1e5, "lac": 1e5, "crore": 1e7}
_PART = re.compile(nfc(rf"(সাড়ে\s*)?({_NUMBER})\s*(কোটি|লাখ|লক্ষ|হাজার|crores?|lakhs?|lacs?|thousand|k\b)?"), re.I)
# Not claims about a home's price: what they want to spend, an example, what is said about a range.
_BUDGET = re.compile(nfc(r"বাজেট|মধ্যে|পর্যন্ত|ধরুন|ধরেন|যদি"))
_LESS_OR_MORE = re.compile(nfc(r"কম|বেশি|পার্থক্য|সাশ্রয়|ছাড়|বাঁচ"))
_SEVERAL = re.compile(nfc(r"মোট|মাস|অগ্রিম|অ্যাডভান্স|বছর|জামানত"))
_PER_SQFT = re.compile(nfc(r"বর্গফুট|স্কয়ার"))
_ABOUT = re.compile(nfc(r"প্রায়|মতো|আশপাশ|কাছাকাছি"))

_CLAUSE_END = re.compile(r"[।?!\n]|,(?=\s)")

PRICE_LINE = "দামটা আন্দাজে বলতে চাই না। কোনটার দাম জানতে চাচ্ছেন?"
NOT_BOOKED_GOODBYE = "ভিউয়িংটা এখনো বুক হয়নি, প্রয়োজনে আবার যোগাযোগ করবেন। ধন্যবাদ।"


# Customers say "দশ হাজার", and that is how the transcript has it. Only before a unit, where a word can't mean anything else.
_WORDS = {nfc(_bn_words(n)): str(n) for n in range(1, 100)}
_WORDS |= {nfc(old): _WORDS[nfc(new)] for old, new in _RESPELLINGS.items() if nfc(new) in _WORDS}
_WORDS |= {nfc(old): _WORDS[nfc(new)] for old, new in _NUMBER_FORMS.items() if nfc(new) in _WORDS}
_WORDS |= {nfc("দেড়"): "1.5", nfc("আড়াই"): "2.5", nfc("একুশ"): "21"}
_WORD_AMOUNT = re.compile(rf"(?<![ঀ-৿])({'|'.join(sorted(_WORDS, key=len, reverse=True))})(?=\s*(?:হাজার|লাখ|লক্ষ|কোটি))")


def _amounts(text: str) -> list[tuple[float, bool]]:
    """The amounts of a text, "১ কোটি ৮৩ লাখ" as one, each with whether it was written as money (a unit or টাকা)."""
    text = _WORD_AMOUNT.sub(lambda m: _WORDS[m.group(1)], nfc(text)).translate(_BN)
    out, total, last_end, last_unit = [], 0.0, None, 0.0
    for m in _PART.finditer(text):
        value = float(m.group(2).replace(",", "") or 0) + (0.5 if m.group(1) else 0)
        name = (m.group(3) or "").lower()
        unit = _UNITS.get(name) or _UNITS.get(name.rstrip("s")) or 1.0
        joined = last_end is not None and unit < last_unit and not text[last_end:m.start()].strip()
        if not joined and last_end is not None:
            out.append((total, last_unit > 1))
        total = total + value * unit if joined else value * unit
        last_end, last_unit = m.end(), unit if not joined else last_unit
        if re.match(r"\s*(?:টাকা|taka|bdt|৳)", text[m.end():], re.I):
            out.append((total, True))
            last_end, total = None, 0.0
    if last_end is not None:
        out.append((total, last_unit > 1))
    return out


class Facts:
    """The amounts this call has given the LLM: tool results, the lead's file, and what the customer said."""

    def __init__(self, userdata: SessionUserdata) -> None:
        self._userdata = userdata
        self._known: set[float] = set()
        client = userdata.client
        for value in (getattr(client, "budget_min", None), getattr(client, "budget_max", None)):
            if value:
                self._known.add(float(value))
        try:
            self.add(client_history.render(userdata.history))
        except Exception:
            log.warning("the lead's history could not be read for its prices", exc_info=True)

    def add(self, value) -> None:
        """A tool's result, or anything the customer said."""
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        self._known |= {amount for amount, _ in _amounts(text) if amount >= 100}

    def _all(self) -> tuple[set[float], list[float]]:
        prices, per_sqft = set(self._known), []
        for card in list(self._userdata.shown_listings.values()):
            if price := card.get("price"):
                prices.add(float(price))
                if sqft := card.get("sqft"):
                    per_sqft.append(float(price) / float(sqft))
        return prices, per_sqft

    def supports(self, amount: float, clause: str) -> bool:
        known, per_sqft = self._all()
        slack = 0.1 if _ABOUT.search(clause) else 0.03
        options = list(known)
        if _LESS_OR_MORE.search(clause):
            options += [abs(a - b) for a in known for b in known if a != b]
            options += [a * (100 - p) / 100 for a in known for p in (3, 5, 7, 10, 12, 15, 20)]
            options += [a * p / 100 for a in known for p in (3, 5, 7, 10, 12, 15, 20)]
        if _SEVERAL.search(clause):
            options += [a * n for a in known for n in (2, 3, 4, 5, 6, 12)]
        if _PER_SQFT.search(clause):
            options += per_sqft
        return any(abs(amount - o) <= slack * max(o, 1) for o in options)


class ReplyGuard:
    """One reply's check: feed each chunk, then finish."""

    def __init__(self, userdata: SessionUserdata, tools, facts: Facts) -> None:
        self._userdata, self._tools, self._facts = userdata, tools, facts
        self._held = ""
        self._stopped: str | None = None    # "booking" or "price": the claim the rest of the reply was dropped for
        self._stopped_at = 0                # tool calls made by then

    def feed(self, chunk: str) -> str:
        self._held += chunk
        out = []
        while m := _CLAUSE_END.search(self._held):
            clause, self._held = self._held[:m.end()], self._held[m.end():]
            out.append(self._pass(clause))
        return "".join(out)

    def finish(self, ended: bool = False) -> str:
        """What is left to say; ended: the reply also hangs up."""
        rest, self._held = self._pass(self._held), ""
        if self._stopped is None:
            return rest
        line = self._price() if self._stopped == "price" else NOT_BOOKED_GOODBYE if ended else self._not_booked()
        return rest + " " + line

    def _pass(self, clause: str) -> str:
        if self._stopped is not None:
            if self._still_false():
                return ""
            self._stopped = None
        if not clause.strip() or clause.rstrip().endswith("?"):
            return clause   # a question claims nothing
        wrong = "booking" if self._false_booking(clause) else "price" if self._false_price(clause) else None
        if wrong is None:
            return clause
        log.warning("reply guard: dropped a %s claim that no lookup supports: %s", wrong, clause.strip())
        self._stopped, self._stopped_at = wrong, self._tools.call_count
        return ""

    def _still_false(self) -> bool:
        if self._stopped == "booking":
            return not self._is_booked()
        return self._tools.call_count == self._stopped_at

    def _is_booked(self) -> bool:
        pending = self._userdata.pending_booking
        if pending is not None and pending.state != BookingState.collecting:
            return pending.state in (BookingState.booked, BookingState.booking)
        history = self._userdata.history
        # An earlier viewing, of this call or before it, may be spoken of.
        return bool(self._userdata.booked or self._userdata.upcoming_viewing or (history and history.bookings))

    def _false_booking(self, clause: str) -> bool:
        text = nfc(clause)
        claims = _BOOKED.search(text) or (_VIEWING.search(text) and _SETTLED.search(text))
        return bool(claims) and not self._is_booked()

    def _false_price(self, clause: str) -> bool:
        text = nfc(clause)
        if _BUDGET.search(text):
            return False
        return any(money and amount >= 500 and not self._facts.supports(amount, text) for amount, money in _amounts(text))

    def _price(self) -> str:
        """The true price when only one home was ever shown, so it can only be about that one."""
        cards = list(self._userdata.shown_listings.values())
        if len(cards) != 1 or not cards[0].get("price"):
            return PRICE_LINE
        digits = str(round(cards[0]["price"]))
        head, tail = digits[:-3], digits[-3:]
        groups = [head[max(i - 2, 0):i] for i in range(len(head), 0, -2)][::-1]
        amount = ",".join([*groups, tail]).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))
        return f"{'ভাড়া' if cards[0].get('listing_type') == 'rent' else 'দাম'} {amount} টাকা।"

    def _not_booked(self) -> str:
        pending = self._userdata.pending_booking
        missing = missing_fields(pending) if pending is not None else ["which property", "the date and time"]
        if not missing:
            if booking_consent.was_read_back(self._userdata):
                return "তাহলে ভিউয়িংটা বুক করে দেবো?"
            return "বুক করার আগে একটু নিশ্চিত হয়ে নিই, আপনার নাম, নম্বর আর সময়টা ঠিক আছে তো?"
        if "which property" in missing:
            return "ভিউয়িংটা এখনো বুক হয়নি। কোন ফ্ল্যাটটা দেখতে চান?"
        if "the date and time" in missing:
            return "ভিউয়িংটা এখনো বুক হয়নি। কোন দিন, কয়টার দিকে আসতে চান?"
        ask = {("their name",): "আপনার নামটা", ("their mobile number",): "আপনার মোবাইল নম্বরটা"}
        return f"ভিউয়িংটা বুক করতে {ask.get(tuple(missing), 'আপনার নাম আর মোবাইল নম্বরটা')} বলবেন?"
