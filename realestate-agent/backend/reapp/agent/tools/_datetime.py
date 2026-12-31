from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from num2words import num2words

from reapp.agent.tools.errors import ToolFailure
from reapp.config import get_settings


def agency_tz() -> ZoneInfo:
    return ZoneInfo(get_settings().agency_timezone)


def _hour_label(hour: int) -> str:
    """8 -> "8 AM", 18 -> "6 PM", 12 -> "12 PM", 0 and 24 -> "12 AM"."""
    suffix = "AM" if hour % 24 < 12 else "PM"
    return f"{hour % 12 or 12} {suffix}"


def viewing_hours_text(joiner: str = "to") -> str:
    """"8 AM to 6 PM" (or "8 AM and 6 PM" after "between"), from the settings."""
    settings = get_settings()
    start, end = _hour_label(settings.viewing_start_hour), _hour_label(settings.viewing_end_hour)
    return f"{start} {joiner} {end}"


def within_viewing_hours(when: datetime) -> bool:
    """Whether `when` (read in agency local time) is inside live viewing hours.
    Any day of the week is fine."""
    settings = get_settings()
    local = when.astimezone(agency_tz())
    minutes = local.hour * 60 + local.minute
    return settings.viewing_start_hour * 60 <= minutes <= settings.viewing_end_hour * 60


def check_viewing_hours(when: datetime, field: str) -> None:
    """Raises ToolFailure, telling the LLM what to say, when `when` (agency local
    time) is outside live viewing hours. Any day of the week is fine."""
    if within_viewing_hours(when):
        return
    local = when.astimezone(agency_tz())
    hours, between = viewing_hours_text(), viewing_hours_text("and")
    day = local.strftime("%A %d %B")
    raise ToolFailure(
        f"{field} {local.strftime('%H:%M')} সরাসরি ভিউয়িংয়ের সময়ের বাইরে ({hours}, সপ্তাহের যেকোনো দিন); "
        f"সময়টি সংরক্ষণ করা হয়নি। গ্রাহককে বিনীতভাবে জানান যে সরাসরি ভিউয়িং হয় {hours}, "
        f"তারপর জিজ্ঞেস করুন {day} তারিখে {between} এর মধ্যে কোনো সময় তাঁর সুবিধা হবে কি না, "
        f"অথবা {between} এর মধ্যে অন্য কোনো দিন বেছে নিতে চান কি না। তিনি যদি আগেই বলে থাকেন যে "
        f"{day} তারিখে {between} এর মধ্যে ফাঁকা নন, তাহলে {day} নিয়ে আর জিজ্ঞেস করবেন না: "
        "সেটা মেনে নিয়ে শুধু অন্য দিনের কথা জিজ্ঞেস করুন। ওই সময়ের বাইরের কোনো সময় প্রস্তাব করবেন না। "
        "গ্রাহকের ভাষায় (বাংলায়) উত্তর দিন।"
    )


def spoken_local(when: datetime) -> str:
    """A stored time as the agency reads it: "Wednesday 14 October 2026, 10:00"."""
    return when.astimezone(agency_tz()).strftime("%A %d %B %Y, %H:%M")


_BN_WEEKDAYS = ("সোমবার", "মঙ্গলবার", "বুধবার", "বৃহস্পতিবার", "শুক্রবার", "শনিবার", "রবিবার")
_BN_MONTHS = (
    "জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন",
    "জুলাই", "আগস্ট", "সেপ্টেম্বর", "অক্টোবর", "নভেম্বর", "ডিসেম্বর",
)  # fmt: skip
# The 1st to 4th of a month are said with their own words, not "এক অক্টোবর".
_BN_DAY_WORDS = {1: "পহেলা", 2: "দোসরা", 3: "তেসরা", 4: "চৌঠা"}
# 1:30 and 2:30 have their own words; any other half hour is "সাড়ে".
_BN_HALF_PAST = {1: "দেড়টায়", 2: "আড়াইটায়"}


def _bn_part_of_day(hour: int) -> str:
    if 4 <= hour < 6:
        return "ভোর"
    if 6 <= hour < 12:
        return "সকাল"
    if 12 <= hour < 15:
        return "দুপুর"
    if 15 <= hour < 18:
        return "বিকাল"
    if 18 <= hour < 20:
        return "সন্ধ্যা"
    return "রাত"


def spoken_local_bn(when: datetime) -> str:
    """A stored time as said aloud in Bangla, in the locative ("on/at"), for a
    line the TTS speaks word for word: "বুধবার, চৌদ্দ অক্টোবর, সকাল দশটায়". No
    year. Numbers are already words, so the TTS number transform leaves them be."""
    local = when.astimezone(agency_tz())
    day = _BN_DAY_WORDS.get(local.day) or num2words(local.day, lang="bn")
    date = f"{_BN_WEEKDAYS[local.weekday()]}, {day} {_BN_MONTHS[local.month - 1]}"
    hour12 = local.hour % 12 or 12
    hour = num2words(hour12, lang="bn")
    if local.minute == 0:
        clock = f"{hour}টায়"
    elif local.minute == 30:
        clock = _BN_HALF_PAST.get(hour12) or f"সাড়ে {hour}টায়"
    else:
        clock = f"{hour}টা {num2words(local.minute, lang='bn')} মিনিটে"
    return f"{date}, {_bn_part_of_day(local.hour)} {clock}"


# Around New Year an LLM often writes "2 January" with the year that is ending.
_NEW_YEAR_DAYS = 60


def _next_year(when: datetime, now: datetime) -> datetime | None:
    """The same day a year later, if that is soon; None if not (a time that is simply past stays past)."""
    try:
        later = when.replace(year=when.year + 1)
    except ValueError:  # 29 February
        return None
    return later if now <= later <= now + timedelta(days=_NEW_YEAR_DAYS) else None


def parse_future_local(value: str, field: str) -> datetime:
    """Parses an ISO 8601 date/time from the LLM into an aware datetime.

    The LLM is told times are local to the agency (persona.py), so a naive value
    gets the agency timezone attached -- storing it naive would leave Postgres to
    read it in whatever its session timezone happens to be. Rejects past times."""
    try:
        when = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ToolFailure(f"{field} বোঝা যায়নি ({exc}); তারিখ ও সময় ISO 8601 ফরম্যাটে দিন।") from exc
    if when.tzinfo is None:
        when = when.replace(tzinfo=agency_tz())
    now = datetime.now(timezone.utc)
    if when < now:
        when = _next_year(when, now) or when
    if when < now:
        raise ToolFailure("এই তারিখ ও সময় অতীতের। গ্রাহকের কাছে ভবিষ্যতের একটি তারিখ ও সময় জেনে নিন।")
    return when
