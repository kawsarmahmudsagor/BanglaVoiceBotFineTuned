"""What the services write under logs/ shares these: phone numbers and emails are masked, and each service's console
output is kept in logs/services/<service>.log (the last 5 files of 10 MB)."""

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_MAX_BYTES, _KEPT = 10_000_000, 4
_FILTERED = ("uvicorn.access", "uvicorn.error")

_D = "[0-9০-৯]"
# A phone number: it starts with + or 0 (so a price, a listing id or a date is left alone), or is a bare 01XXXXXXXXX
# without its zero. Spaces and dashes may split it.
_PHONE_RE = re.compile(
    rf"(?<![A-Za-z.])(?<!{_D})(?:\+{_D}(?:[\s-]?{_D}){{6,}}|(?:[8৮]{{2}}[\s-]?)?[0০](?:[\s-]?{_D}){{6,}}|[1১][3-9৩-৯]{_D}{{8}}(?!{_D}))"
)
_EMAIL_RE = re.compile(r"\S+@\S+\.\w+")
# The same number as it is spoken, by the caller (Bangla or English digits) or the voice (with doubles and triples).
_DIGIT_WORDS = (
    "শূন্য শুন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় জিরো ওয়ান টু থ্রি ফোর ফাইভ সিক্স সেভেন এইট নাইন ডাবল ডবল ট্রিপল "
    "zero one two three four five six seven eight nine double triple"
).split()
_YA, _NUKTA_YA = "\N{BENGALI LETTER YYA}", "\N{BENGALI LETTER YA}\N{BENGALI SIGN NUKTA}"   # one letter, two spellings
_WORDS = "|".join(re.escape(w).replace(_NUKTA_YA, _YA).replace(_YA, f"(?:{_YA}|{_NUKTA_YA})") for w in _DIGIT_WORDS)
_SPOKEN_RE = re.compile(rf"(?<!\w)(?:{_WORDS})(?:[\s,।-]+(?:{_WORDS})){{5,}}(?!\w)", re.IGNORECASE)
_TICKET_RE = re.compile(r"([?&]ticket=)[^&\s\"']*")


def mask(text: str) -> str:
    """text with phone numbers (written in Latin or Bangla digits, or spoken) and emails hidden."""
    text = _EMAIL_RE.sub("[email]", text)
    text = _PHONE_RE.sub(lambda m: m.group()[:3] + "*" * (len(m.group()) - 5) + m.group()[-2:], text)
    return _SPOKEN_RE.sub("[phone number]", text)


class RedactTicket(logging.Filter):
    """Hides a call's ticket (/ws?ticket=...) in uvicorn's request lines."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "ticket=" in message:
            record.msg, record.args = _TICKET_RE.sub(r"\g<1>[redacted]", message), ()
        return True


class _MaskingFormatter(logging.Formatter):
    def formatMessage(self, record: logging.LogRecord) -> str:
        record.message = mask(record.message)
        return super().formatMessage(record)


def save_service_log(service: str, logs_dir: Path) -> None:
    """Keeps what this process logs in <logs_dir>/services/<service>.log as well. Call it once uvicorn has set up its
    own loggers (in the app's lifespan). Safe to call twice; a folder that can't be written only logs a warning."""
    for name in _FILTERED:
        target = logging.getLogger(name)
        if not any(isinstance(f, RedactTicket) for f in target.filters):
            target.addFilter(RedactTicket())
    # One line per request or per 5-second job would crowd out the rest.
    for name in ("httpx", "httpx2", "apscheduler"):
        logging.getLogger(name).setLevel(logging.WARNING)
    root = logging.getLogger()
    if any(isinstance(h.formatter, _MaskingFormatter) for h in root.handlers):
        return
    try:
        folder = Path(logs_dir) / "services"
        folder.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(folder / f"{service}.log", maxBytes=_MAX_BYTES, backupCount=_KEPT, encoding="utf-8")
    except OSError as exc:
        logging.getLogger(__name__).warning("the %s log can't be saved: %s", service, exc)
        return
    handler.setFormatter(_MaskingFormatter(_FORMAT))
    if root.level > logging.INFO:
        root.setLevel(logging.INFO)
    root.addHandler(handler)
    for name in ("uvicorn", "uvicorn.access"):   # these don't pass their lines on to the root logger
        target = logging.getLogger(name)
        if not target.propagate:
            target.addHandler(handler)
