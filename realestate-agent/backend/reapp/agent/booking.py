"""Booking a viewing: one form, filled by voice or typed, read back, confirmed.

`userdata.pending_booking` is the form. The LLM fills it with
update_booking_form (tools/booking_form.py); in the browser the customer can
also type their name and phone into the form card, which reaches the agent
through `submit_form`. Once the form is complete it moves to `review`: the
agent reads it back, and the booking is made only on a yes -- the customer's
Confirm click or the LLM's no-argument book_appointment, which is refused until
the customer has heard the read-back and agreed (booking_consent). Both end in
`confirm_booking`, which books from the stored values, so the LLM never
re-types a phone number.

States: collecting -> review -> booking -> booked.

The browser gets the form's state as a `booking_form` UI event
(`userdata.emit`) after every change.
"""

import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from reapp.agent import booking_consent, client_history
from reapp.agent.tools._datetime import check_viewing_hours, parse_future_local
from reapp.agent.tools.errors import ToolFailure
from reapp.agent.userdata import BookingState, PendingBooking, SessionUserdata
from reapp.config import get_settings
from reapp.db.session import SessionLocal
from reapp.models.booking import BookingChannel
from reapp.repositories import booking_repo, client_repo, conversation_repo, property_repo
from reapp.services import mock_email_service
from reapp.services.phone_numbers import bd_mobile_local, normalize_bd_mobile

logger = logging.getLogger("agent.booking")

# Shown to the customer under the form's fields.
NAME_ERROR = "অনুগ্রহ করে আপনার নাম লিখুন।"
PHONE_ERROR = "অনুগ্রহ করে আপনার ১১ ডিজিটের মোবাইল নম্বর লিখুন, যেমন ০১৭১১২৩৪৫৬৭৮।"
FORM_OUT_OF_DATE = "এই ফর্মটি পুরনো হয়ে গেছে। নতুন ফর্মটি ব্যবহার করুন।"
ALREADY_BOOKED = "এই ভিউয়িং ইতিমধ্যে বুক করা হয়েছে।"
SUBMIT_FIRST = "অনুগ্রহ করে আগে আপনার তথ্য জমা দিন।"
BOOKING_FAILED = "বুকিং করা যায়নি। অনুগ্রহ করে আবার চেষ্টা করুন।"


_NAME_RE = re.compile(
    r"(?:আমার\s*নাম|^নাম\b|\bনাম\b|my\s*name\s*is|this\s*is)\s*[:ঃ]?\s*([A-Za-z\u0980-\u09FF\.\s]+?)(?:\s*(?:বলছি|।|,|\bএবং\b|\bফোন\b|\bমোবাইল\b|\bনম্বর\b|\bনাম্বার\b|\bnumber\b|\bphone\b|$))|"
    r"(?:আমি|I\s*am|I\'m)\s+([A-Za-z\u0980-\u09FF\.\s]+?)\s+বলছি",
    re.I,
)

_NAME_EXCLUDE_WORDS = {
    "ফ্ল্যাট", "বাসা", "উত্তরা", "মিরপুর", "গুলশান", "বনানী", "ধানমন্ডি", "মোহাম্মদপুর", "বসুন্ধরা",
    "বাজেট", "ভাড়া", "টাকা", "থেকে", "ফ্ল্যাটের", "বাসার", "খুঁজছি", "খুঁজছিলাম",
    "flat", "apartment", "house", "rent", "budget", "from",
}


def extract_customer_name(text: str) -> str | None:
    if not text:
        return None
    match = _NAME_RE.search(text)
    if not match:
        return None
    candidate = (match.group(1) or match.group(2) or "").strip()
    words = candidate.split()
    if not (1 <= len(words) <= 5):
        return None
    if any(w.lower() in _NAME_EXCLUDE_WORDS for w in words):
        return None
    cleaned = " ".join(words)
    if len(cleaned) < 2 or len(cleaned) > 50:
        return None
    return cleaned


class BookingNotReady(ToolFailure):
    """confirm_booking was called when the form isn't awaiting a yes."""


class ListingGone(ToolFailure):
    """The listing on the form was taken off the market since it was shown."""


def _new_form(userdata: SessionUserdata) -> PendingBooking:
    pending = PendingBooking(form_id=uuid.uuid4().hex)
    client = userdata.client
    if client is not None:
        # A cold call: the lead's name and number are on file already.
        pending.full_name = (getattr(client, "full_name", None) or "").strip() or None
        if phone := getattr(client, "phone", None):
            try:
                pending.phone = normalize_bd_mobile(phone)
            except ValueError:
                pass
    if not pending.full_name and getattr(userdata, "customer_name", None):
        pending.full_name = userdata.customer_name
    return pending


def open_form(userdata: SessionUserdata) -> PendingBooking:
    """The form to fill: the open one, or a fresh one (keeping the name and
    phone) once the last one was booked."""
    pending = userdata.pending_booking
    if pending is not None and pending.state == BookingState.booking:
        raise ToolFailure(
            "বুকিংটি এখনই নিশ্চিত করা হচ্ছে (গ্রাহক Confirm চেপেছেন)। এটি বদলাবেন না; "
            "গ্রাহককে জানান যে বুক করা হচ্ছে।"
        )
    if pending is None or pending.state == BookingState.booked:
        fresh = _new_form(userdata)
        if pending is not None:
            fresh.full_name = pending.full_name or getattr(userdata, "customer_name", None)
            fresh.phone = pending.phone
        elif getattr(userdata, "customer_name", None):
            fresh.full_name = userdata.customer_name
        pending = userdata.pending_booking = fresh
    elif not pending.full_name and getattr(userdata, "customer_name", None):
        pending.full_name = userdata.customer_name
    return pending


def missing_fields(pending: PendingBooking) -> list[str]:
    missing = []
    if pending.property_id is None and not pending.property_title:
        missing.append("which property")
    if not pending.proposed_datetime:
        missing.append("the date and time")
    if not pending.full_name:
        missing.append("their name")
    if not pending.phone:
        missing.append("their mobile number")
    return missing


def _settle_state(pending: PendingBooking) -> None:
    if pending.state in (BookingState.collecting, BookingState.review):
        complete = not missing_fields(pending)
        pending.state = BookingState.review if complete else BookingState.collecting


def _viewed_listing(userdata: SessionUserdata) -> dict | None:
    """The card of the listing the customer has open on the website, if any."""
    if userdata.viewing_property_id is None:
        return None
    wanted = str(userdata.viewing_property_id)
    for card in userdata.shown_listings.values():
        if card["id"] == wanted:
            return card
    return None


def merge(
    userdata: SessionUserdata,
    pending: PendingBooking,
    *,
    listing_number: int | None = None,
    proposed_datetime: str | None = None,
    full_name: str | None = None,
    phone: str | None = None,
) -> dict[str, str]:
    """Validates and stores each given field; returns {field: error} for the
    ones it rejected (the valid ones are kept). Never raises for bad input."""
    errors: dict[str, str] = {}
    if listing_number is not None:
        card = userdata.shown_listings.get(listing_number)
        if card is None:
            errors["listing_number"] = (
                f"এই কথোপকথনে #{listing_number} নম্বরের কোনো লিস্টিং দেখানো হয়নি। "
                "search_apartments-এর ফলাফল থেকে একটি #নম্বর দিন, অথবা আবার সার্চ করুন।"
            )
        else:
            pending.property_id = uuid.UUID(card["id"])
            pending.property_title = card["title"]
    if proposed_datetime is not None and proposed_datetime.strip():
        try:
            when = parse_future_local(proposed_datetime.strip(), "proposed_datetime")
            check_viewing_hours(when, "proposed_datetime")
        except ToolFailure as exc:
            errors["proposed_datetime"] = exc.message
        else:
            pending.proposed_datetime = when.isoformat()
    if full_name is not None:
        name = " ".join(full_name.split())
        if name:
            pending.full_name = name[:255]
            userdata.customer_name = pending.full_name
        else:
            errors["full_name"] = NAME_ERROR
    elif getattr(userdata, "customer_name", None) and not pending.full_name:
        pending.full_name = userdata.customer_name
    if phone is not None:
        try:
            pending.phone = normalize_bd_mobile(phone)
        except ValueError:
            errors["phone"] = PHONE_ERROR
    if pending.property_id is None and not pending.property_title:
        # "Book this one" on a property page.
        if (card := _viewed_listing(userdata)) is not None:
            pending.property_id = uuid.UUID(card["id"])
            pending.property_title = card["title"]
    _settle_state(pending)
    pending.revision += 1
    return errors


def form_payload(pending: PendingBooking, errors: dict[str, str] | None = None) -> dict:
    return {
        "form_id": pending.form_id,
        "state": pending.state.value,
        "revision": pending.revision,
        "full_name": pending.full_name,
        "phone": bd_mobile_local(pending.phone) if pending.phone else None,
        "property_title": pending.property_title,
        "proposed_datetime": pending.proposed_datetime,
        "errors": errors or {},
    }


def push_state(
    userdata: SessionUserdata,
    pending: PendingBooking,
    errors: dict[str, str] | None = None,
) -> None:
    """Shows the form's current state in the browser, but not before the
    customer has chosen a day and time: the form is for their name and number,
    and appears once the viewing time is settled."""
    if not pending.proposed_datetime:
        return
    try:
        userdata.emit({"type": "booking_form", "form": form_payload(pending, errors)})
    except Exception:
        logger.exception("could not send booking form %s", pending.form_id)


def _spoken_time(iso: str) -> str:
    when = datetime.fromisoformat(iso)
    return when.strftime("%A %d %B %Y, %H:%M")


def read_back_instruction(pending: PendingBooking) -> str:
    confirm = (
        "They can say yes or press Confirm on the form; only after a spoken yes, call "
        "book_appointment."
    )
    return (
        f"The booking form is complete: name {pending.full_name}, phone "
        f"{bd_mobile_local(pending.phone)}, property {pending.property_title or 'not named'}, "
        f"time {_spoken_time(pending.proposed_datetime)}. Read back the name, the phone number "
        "(one unbroken run of English digits), the property (area and bedrooms, not its title) and the day "
        "and time in one or two short sentences, and ask if it's all right, such as \"রহিম, শুক্রবার সকাল ১১টায় "
        "বসিলার ২ বেডরুমের ফ্ল্যাটটা দেখতে আসছেন। আপনার নম্বর 01712345678, সব ঠিক আছে তো?\" "
        f"{confirm} If they change anything, update the form with update_booking_form."
    )


def next_step(pending: PendingBooking) -> str:
    """update_booking_form's output: what the LLM should do now."""
    if pending.state == BookingState.review:
        return read_back_instruction(pending)
    if not pending.proposed_datetime:
        which = "" if pending.property_title else " and which property"
        shown = " The booking form appears on screen once they have."
        return (
            f'Saved. Ask which day and time suit them{which}, in one short question: "ঠিক আছে। সকাল ৮টা থেকে সন্ধ্যা '
            '৬টার মধ্যে কোন দিন, কয়টার দিকে আসতে চান?" If they have heard the hours already, leave them out: "কোন দিন, '
            'কয়টার দিকে আসতে চান?" If they asked something else in the same breath, answer that and leave this '
            'question for later. Don\'t ask for their name or number yet, and don\'t mention a form. When they say, call '
            f'update_booking_form with proposed_datetime.{shown}'
        )
    missing = ", ".join(missing_fields(pending))
    where = (
        " (the booking form is now on screen: they can also type their name and number "
        'into it; say so once, "চাইলে স্ক্রিনের ফর্মেও লিখে দিতে পারেন।")'
    )
    if not pending.full_name and not pending.phone:
        ask_instruction = (
            'Ask for both in ONE short question: "আপনার নাম আর মোবাইল নম্বরটা বলবেন?" '
            'Never as two questions back to back.'
        )
    elif not pending.full_name:
        ask_instruction = 'Ask only for their name: "আপনার নামটা বলবেন?"'
    else:
        ask_instruction = (
            f'The customer\'s name is ALREADY collected and saved as "{pending.full_name}". '
            'DO NOT ask for their name again under any circumstances! '
            'Ask ONLY for their mobile number: "আপনার মোবাইল নম্বরটা বলবেন?"'
        )

    return (
        f"Saved on the booking form. Still missing: {missing}. Ask the customer for it{where}, "
        "then call update_booking_form again. Don't repeat or approve what they just gave you "
        f'(no "11am tomorrow is fine"): just ask. {ask_instruction} Never ask for an email address. '
        'Never mention "Bangladeshi" or any country name when asking for a phone number.'
    )


def _not_ready(pending: PendingBooking | None) -> BookingNotReady:
    if pending is None:
        return BookingNotReady(
            "এখনো কোনো বুকিং ফর্ম নেই। update_booking_form দিয়ে ফর্ম পূরণ করুন, গ্রাহককে পড়ে "
            "শোনান এবং তাঁর হ্যাঁ-র জন্য অপেক্ষা করুন।"
        )
    if pending.state == BookingState.booking:
        return BookingNotReady(
            "এই বুকিং ইতিমধ্যে নিশ্চিত করা হচ্ছে (গ্রাহক Confirm চেপেছেন)। book_appointment আবার "
            "কল করবেন না; গ্রাহককে জানান যে বুক করা হচ্ছে।"
        )
    if pending.state == BookingState.booked:
        return BookingNotReady(f"ইতিমধ্যে বুক করা হয়েছে: {pending.summary} আবার বুক করবেন না।")
    if missing := missing_fields(pending):
        return BookingNotReady(
            f"বুকিং ফর্ম এখনো সম্পূর্ণ নয়; বাকি আছে: {', '.join(missing)}। এটি জেনে নিন, "
            "update_booking_form দিয়ে ফর্মে বসান, পড়ে শোনান এবং গ্রাহকের হ্যাঁ-র জন্য অপেক্ষা করুন।"
        )
    return BookingNotReady(
        "গ্রাহক স্ক্রিনের ফর্মে তথ্য বদলাচ্ছেন। তিনি জমা দেওয়া পর্যন্ত অপেক্ষা করুন, "
        "তারপর পড়ে শোনান এবং নিশ্চিত করতে বলুন।"
    )


def _book(userdata: SessionUserdata, pending: PendingBooking, when: datetime) -> uuid.UUID:
    """The database part of confirm_booking."""
    settings = get_settings()
    db = SessionLocal()
    try:
        if pending.property_id is not None and property_repo.get_active(db, pending.property_id) is None:
            raise ListingGone(
                "এই ফ্ল্যাটটি আর পাওয়া যাচ্ছে না, তাই বুক করা হয়নি। গ্রাহককে এক বাক্যে জানান, দুঃখ প্রকাশ করুন এবং "
                "একই রকম অন্য ফ্ল্যাট খুঁজে দেওয়ার প্রস্তাব দিন।"
            )
        client = None
        if userdata.client is not None:
            # A cold call: the booking belongs to the lead being called.
            client = client_repo.get(db, userdata.client.id)
            if client is not None and not client.phone:
                client_repo.update(db, client, {"phone": pending.phone})
        if client is None:
            client = client_repo.get_or_create_by_phone(
                db, full_name=pending.full_name, phone=pending.phone
            )
        if userdata.conversation_id is not None:
            # Linked now rather than when the session closes, so a call to this
            # client that starts while this chat is still open already sees it.
            conversation_repo.link_client(db, userdata.conversation_id, client.id)

        booking, created = booking_repo.create_once(
            db,
            client_id=client.id,
            property_id=pending.property_id,
            channel=(
                BookingChannel.outbound_coldcall
                if userdata.channel.is_outbound
                else BookingChannel.inbound_chat
            ),
            proposed_datetime=when,
            call_schedule_id=userdata.call_schedule_id,
        )
        if not created:
            logger.info("the viewing was booked already: booking %s", booking.id)
            return client.id
        try:
            mock_email_service.send_invite(
                db,
                booking_id=booking.id,
                client_name=pending.full_name,
                client_email=client.email,
                client_phone=pending.phone,
                ceo_email=settings.ceo_email,
                property_title=pending.property_title,
                when=when,
            )
        except Exception:
            logger.exception("could not send/log booking invite for booking %s", booking.id)
        return client.id
    finally:
        db.close()


def confirm_booking(userdata: SessionUserdata) -> str:
    """Books the viewing on the form. Raises BookingNotReady unless the form is
    in review; ToolFailure if it can no longer be booked (a time now past)."""
    pending = userdata.pending_booking
    if pending is None or pending.state != BookingState.review:
        raise _not_ready(pending)
    pending.state = BookingState.booking

    try:
        try:
            when = parse_future_local(pending.proposed_datetime, "proposed_datetime")
        except ToolFailure:
            # The time passed while the form waited: ask for a new one.
            pending.proposed_datetime = None
            pending.state = BookingState.collecting
            raise
        try:
            client_id = _book(userdata, pending, when)
        except ListingGone:
            pending.property_id = pending.property_title = None
            pending.state = BookingState.collecting
            raise
    except BaseException as exc:
        if pending.state == BookingState.booking:
            pending.state = BookingState.review
        pending.revision += 1
        if isinstance(exc, Exception):
            if not isinstance(exc, ToolFailure):
                logger.exception("confirm_booking failed unexpectedly")
            error = exc.message if isinstance(exc, ToolFailure) else BOOKING_FAILED
            push_state(userdata, pending, {"form": error})
        raise

    userdata.client_id = client_id
    if userdata.client is not None and not userdata.client.phone:
        userdata.client.phone = pending.phone
    of_property = f" of {pending.property_title}" if pending.property_title else ""
    summary = (
        f"Booked a viewing{of_property} for {pending.full_name} at {when.isoformat()}. "
        "The agency has it and will contact the customer on the number they gave. "
        "You are talking to that customer: say \"you\" (\"we'll contact you on this "
        "number\"), never their name in the third person. Don't repeat the phone number: "
        "they've just confirmed it."
    )
    pending.state = BookingState.booked
    userdata.booked = True
    pending.summary = summary
    pending.revision += 1

    if userdata.last_search:
        try:
            client_history.save_last_search(client_id, userdata.last_search)
        except Exception:
            logger.exception("could not save the last search of client %s", client_id)
    push_state(userdata, pending)
    return summary


def book_by_voice(userdata: SessionUserdata) -> str:
    """The LLM's book_appointment: confirm_booking, but only after the customer heard the form's details and said yes."""
    pending = userdata.pending_booking
    if pending is not None and pending.state == BookingState.review:
        if not booking_consent.was_read_back(userdata):
            raise BookingNotReady(
                "এখনো বুক করা হয়নি: ফর্মের তথ্যগুলো গ্রাহককে ঠিকঠাক পড়ে শোনানো হয়নি, তাই তিনি রাজি হননি। বুক হয়েছে বলবেন না। "
                "ফর্মের দিনটা গ্রাহকের বলা দিনের সঙ্গে না মিললে আগে update_booking_form দিয়ে ঠিক করুন। তারপর এখনই পড়ে শোনান "
                "আর তাঁর উত্তরের জন্য অপেক্ষা করুন। " + read_back_instruction(pending)
            )
        if not booking_consent.agreed(userdata):
            raise BookingNotReady(
                "এখনো বুক করা হয়নি: গ্রাহক স্পষ্টভাবে হ্যাঁ বলেননি। বুক হয়েছে বলবেন না। তিনি কিছু জানতে চাইলে বা বদলাতে "
                "চাইলে আগে সেটা করুন, তারপর ছোট করে জিজ্ঞেস করুন: \"তাহলে ভিউয়িংটা বুক করে দেবো?\""
            )
    return confirm_booking(userdata)


def submit_form(userdata: SessionUserdata, values: dict) -> tuple[bool, dict[str, str]]:
    """The customer typed their name and phone into the form on screen. Returns
    (ok, errors): errors map a field to what to show next to it. values carries
    the form_id the browser is looking at; a stale one is refused. Never raises
    for bad input; the form is re-sent to the browser either way."""
    pending = userdata.pending_booking
    if pending is None or values.get("form_id") != pending.form_id:
        return False, {"form": FORM_OUT_OF_DATE}
    if pending.state in (BookingState.booking, BookingState.booked):
        return False, {"form": ALREADY_BOOKED}
    errors = merge(
        userdata,
        pending,
        full_name=str(values.get("full_name") or ""),
        phone=str(values.get("phone") or ""),
    )
    push_state(userdata, pending, errors)
    return (not errors), errors


# The agent's spoken follow-ups to the form's actions (VoiceSession.inject_instruction); the reply is Bangla.
_IN_BANGLA = " Say it in Bangla."


@dataclass
class FormOutcome:
    """A booking form command's answer to the browser (ok, errors), and what the agent should say about it."""

    ok: bool
    errors: dict[str, str] = field(default_factory=dict)
    # confirm_booking's output, once booked.
    summary: str | None = None
    # An instruction for the agent's spoken follow-up; None: nothing to say.
    say: str | None = None


def _form_refusal(pending: PendingBooking | None, values: dict) -> dict[str, str] | None:
    """Why a form command can't act on the form the browser shows (stale or already booked), or None."""
    if pending is None or values.get("form_id") != pending.form_id:
        return {"form": FORM_OUT_OF_DATE}
    if pending.state in (BookingState.booking, BookingState.booked):
        return {"form": ALREADY_BOOKED}
    return None


def submitted_instruction(pending: PendingBooking) -> str:
    """What the agent says after the customer submitted their name and number on the form."""
    if pending.state == BookingState.review:
        what = read_back_instruction(pending)
    else:
        what = (
            f"Still missing: {', '.join(missing_fields(pending))}. Ask them for it, then call "
            "update_booking_form."
        )
    return "The customer filled in their name and phone number on the booking form. " + what + _IN_BANGLA


def confirm_form(userdata: SessionUserdata, values: dict) -> FormOutcome:
    """The customer pressed Confirm on the form under review: books it. Never raises."""
    pending = userdata.pending_booking
    if (refusal := _form_refusal(pending, values)) is not None:
        return FormOutcome(False, refusal)
    if pending.state != BookingState.review:
        return FormOutcome(False, {"form": SUBMIT_FIRST})
    try:
        summary = confirm_booking(userdata)
    except BookingNotReady as exc:
        # A spoken yes got there first.
        logger.info("Confirm click not booked: %s", exc.message)
        return FormOutcome(False, {"form": exc.message})
    except ToolFailure as exc:
        return FormOutcome(False, {"form": exc.message}, say=(
            "The customer pressed Confirm on the booking form, but it couldn't be booked: "
            f"{exc.message} Tell them briefly and help them fix it." + _IN_BANGLA
        ))
    except Exception:
        logger.exception("booking from the Confirm click failed")
        return FormOutcome(False, {"form": BOOKING_FAILED}, say=(
            "The customer pressed Confirm on the booking form, but booking failed because of a system "
            "problem. Apologise briefly and ask them to press Confirm again." + _IN_BANGLA
        ))
    return FormOutcome(True, summary=summary, say=(
        f"The customer pressed Confirm on the booking form. {summary} Tell them their viewing is booked "
        "(property, day and time) and that the team will contact them on the number they gave (without "
        'repeating it), speaking to them as "you". Don\'t call book_appointment.' + _IN_BANGLA
    ))


def edit_form(userdata: SessionUserdata, values: dict) -> FormOutcome:
    """The customer started changing a form under review: it goes back to collecting until they submit it again, so
    a spoken yes can't book the old values. Nothing to say (as before). Never raises."""
    pending = userdata.pending_booking
    if (refusal := _form_refusal(pending, values)) is not None:
        return FormOutcome(False, refusal)
    if pending.state == BookingState.review:
        pending.state = BookingState.collecting
        pending.revision += 1
        push_state(userdata, pending)
    return FormOutcome(True)
