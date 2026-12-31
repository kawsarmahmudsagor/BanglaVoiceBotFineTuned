"""Whether the customer heard the booking form read back and then said yes: what the agent's own book_appointment needs.

The prompt asks for both, but an LLM can fill the form and book it in one reply. The call reports each reply as it was
heard (note_reply) and each thing the customer says (note_customer); voice_refusal then says why a spoken booking may
not be made yet. The browser's Confirm button doesn't come through here: pressing it is the yes.

Reading a yes is deliberately strict: an unclear answer costs one more short question, a wrong yes a viewing nobody
asked for.
"""

import re
import unicodedata
from datetime import datetime, timedelta

from reapp.agent.tools._datetime import agency_tz
from reapp.agent.userdata import BookingState, PendingBooking, SessionUserdata
from reapp.services.phone_numbers import bd_mobile_local


def nfc(text: str) -> str:
    """One spelling for letters like য়, which Unicode writes as one character or two."""
    return unicodedata.normalize("NFC", text)


_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_HOURS = {nfc(word): hour for word, hour in {
    "একটা": 1, "দেড়টা": 1, "দুইটা": 2, "দুটা": 2, "আড়াইটা": 2, "তিনটা": 3, "চারটা": 4, "পাঁচটা": 5, "ছয়টা": 6, "সাতটা": 7,
    "আটটা": 8, "নয়টা": 9, "দশটা": 10, "এগারোটা": 11, "এগারটা": 11, "বারোটা": 12, "বারটা": 12,
}.items()}  # fmt: skip
_CLOCK = re.compile(rf"(?<!\d)(\d{{1,2}})(?::\d\d|\s*টা)|(?<![ঀ-৿])({'|'.join(_HOURS)})")

def _names(words: str) -> re.Pattern:
    return re.compile(rf"(?<![ঀ-৿])({'|'.join(nfc(w) for w in words.split())})")


_RELATIVE = re.compile(nfc(r"(?<![ঀ-৿])(?:(আজ)|(আগামী\s?কাল|কাল)|(পরশু))(?:কে|কের|ের|র)?(?![ঀ-৿])"))
_WEEKDAYS = "সোমবার মঙ্গলবার বুধবার বৃহস্পতিবার শুক্রবার শনিবার রবিবার রোববার"
_WEEKDAY = _names(_WEEKDAYS)
_MONTHS = "জানুয়ারি ফেব্রুয়ারি মার্চ এপ্রিল মে জুন জুলাই আগস্ট সেপ্টেম্বর অক্টোবর নভেম্বর ডিসেম্বর"
_MONTH = re.compile(rf"\d\s*(?:লা|রা|ঠা|ই|শে|তারিখ)?\s+({'|'.join(nfc(_MONTHS).split())})(?![ঀ-৿])")

_STRONG = {nfc(w) for w in (
    "হ্যাঁ হ্যা হাঁ হা হ্যাঁা ঠিক ঠিকই ঠিকাছে ওকে সঠিক কনফার্ম কনফর্ম নিশ্চিত বুক অবশ্যই একদম রাইট পারফেক্ট ইয়েস ডান "
    "yes yeah yep ok okay correct right confirm confirmed sure book hae haa ha han thik").split()}
_WEAK = {nfc(w) for w in "জি জ্বি জ্বী জী যি হুম হুঁ হু হ আচ্ছা হবে চলবে ji jee jii hum hmm accha".split()}
_NO = {nfc(w) for w in "না নাহ নো নয় নেই নাই ভুল থাক বাতিল পরে তবে no not nope wrong cancel change na nah vul".split()}
_NO_STARTS = tuple(nfc(w) for w in ("বদল", "পাল্ট", "কিন্ত", "অন্য", "চেঞ্জ", "পরিবর্তন", "ক্যানসেল", "ক্যান্সেল", "দাঁড়ান"))
_ASKING = {nfc(w) for w in "কত কতো কোথায় কেন কিভাবে কীভাবে কখন কবে কোন কোনটা কে কী কি কয়টা".split()}
# "No" words that agree: "no problem", "nothing wrong", "nothing else".
_FINE = re.compile(nfc(r"(?:কোনো?\s*)?(?:সমস্যা|অসুবিধা|ভুল|চেঞ্জ|পরিবর্তন)\s*(?:নেই|নাই|না)|আর\s*কিছু\s*(?:লাগবে\s*)?না"))
_DO_IT = re.compile(nfc(r"^\s*(?:(?:বুক\s*)?করে\s*(?:দিন|দেন|দ্যান|ফেলুন|ফেলেন)|করেন|করুন|দিন|দেন)\s*[।.!]?\s*$"))


def _plain(text: str) -> str:
    return nfc(text).translate(_DIGITS).lower()


def _hours(text: str) -> set[int]:
    return {int(m.group(1)) if m.group(1) else _HOURS[m.group(2)] for m in _CLOCK.finditer(_plain(text))}


def _form_hours(pending: PendingBooking) -> set[int]:
    when = datetime.fromisoformat(pending.proposed_datetime)
    hours = {when.hour, when.hour % 12 or 12}
    if when.minute >= 40:   # "পৌনে বারোটা" is 11:45
        hours.add((when.hour + 1) % 12 or 12)
    return hours


def _names_another_day(pending: PendingBooking, text: str) -> bool:
    """Whether text gives a day that isn't the form's: "পরশু মঙ্গলবার" for a form that holds a Tuesday next month."""
    text, day = _plain(text), datetime.fromisoformat(pending.proposed_datetime).astimezone(agency_tz()).date()
    today = datetime.now(agency_tz()).date()
    relative = {today + timedelta(days=m.lastindex - 1) for m in _RELATIVE.finditer(text)}
    weekdays = {min(nfc(_WEEKDAYS).split().index(m.group(1)), 6) for m in _WEEKDAY.finditer(text)}
    months = {nfc(_MONTHS).split().index(m.group(1)) + 1 for m in _MONTH.finditer(text)}
    return any(said and right not in said for said, right in (
        (relative, day), (weekdays, day.weekday()), (months, day.month)))


def _phone_runs(text: str) -> list[str]:
    return re.findall(r"\d{6,}", re.sub(r"(?<=\d)[\s-]+(?=\d)", "", _plain(text)))


def snapshot(pending: PendingBooking) -> tuple:
    """What a read-back covers. A changed detail needs a new one; saving the same details again doesn't."""
    return (pending.form_id, str(pending.property_id or pending.property_title), pending.proposed_datetime,
            pending.full_name, pending.phone)


def reads_back(pending: PendingBooking, heard: str) -> bool:
    """Whether heard names the form's phone number and the hour of the viewing, and no other day than the form's."""
    if _names_another_day(pending, heard):
        return False
    phone = bd_mobile_local(pending.phone)
    return any(phone in run for run in _phone_runs(heard)) and bool(_hours(heard) & _form_hours(pending))


def is_yes(pending: PendingBooking, said: str) -> bool:
    """Whether the customer clearly agreed to the form as it stands."""
    text = _FINE.sub(" ঠিক ", _plain(said))
    if _hours(text) - _form_hours(pending):
        return False   # another time
    if any(run not in bd_mobile_local(pending.phone) for run in _phone_runs(text)):
        return False   # another number
    words = re.findall(r"[ঀ-৿a-z]+", text)
    if any(w in _NO or w.startswith(_NO_STARTS) for w in words):
        return False
    if _DO_IT.match(text):
        return True
    asks = "?" in text or any(w in _ASKING for w in words)
    # A question's own words ("ঠিক কত টাকা?") are no yes; one said before it ("হ্যাঁ, পার্কিং আছে?") is.
    for part in re.findall(r"[^।?!,.\n]+[।?!,.\n]?", text):
        said_words = set(re.findall(r"[ঀ-৿a-z]+", part))
        if part.endswith("?") or said_words & _ASKING:
            continue
        if said_words & _STRONG or (not asks and said_words & _WEAK):
            return True
    return False


def note_reply(userdata: SessionUserdata, heard: str | None) -> None:
    """The agent finished a reply; heard is the part the customer heard (all of it, unless they interrupted)."""
    pending = userdata.pending_booking
    if pending is None or pending.state != BookingState.review or not heard:
        return
    if reads_back(pending, heard):
        userdata.read_back = snapshot(pending)
        userdata.last_said = None   # a yes must come after it


def note_customer(userdata: SessionUserdata, said: str) -> None:
    """The customer said or typed something, before the agent answers it."""
    userdata.last_said = said


def was_read_back(userdata: SessionUserdata) -> bool:
    pending = userdata.pending_booking
    return pending is not None and userdata.read_back == snapshot(pending)


def agreed(userdata: SessionUserdata) -> bool:
    """The form was read back, and the last thing the customer said since is a yes."""
    return was_read_back(userdata) and bool(userdata.last_said) and is_yes(userdata.pending_booking, userdata.last_said)
