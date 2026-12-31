"""The agent's tools as plain data: an OpenAI function schema plus a sync function.

The voice service gives the LLM `schemas` of `tools_for(channel, config)` and
runs each call it asks for through `run_tool`, which turns every failure into
a Bangla {"error": ...} result the LLM can act on instead of raising. Events the
tools emit (shortlist, listing_focus, booking_form, end_call) go out through
`userdata.emit`.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from reapp.agent.tools.book_appointment import book_appointment
from reapp.agent.tools.booking_form import update_booking_form
from reapp.agent.tools.confirm_interest import confirm_interest
from reapp.agent.tools.end_call import end_call
from reapp.agent.tools.errors import ToolFailure
from reapp.agent.tools.reschedule_viewing import reschedule_viewing
from reapp.agent.tools.schedule_followup import schedule_followup
from reapp.agent.tools.search_apartments import search_apartments
from reapp.agent.tools.search_knowledge_base import search_knowledge_base
from reapp.agent.tools.search_offers import search_offers
from reapp.agent.userdata import Channel, SessionUserdata
from reapp.services.agent_config_service import ResolvedAgentConfig

logger = logging.getLogger("agent.tools")

__all__ = ["ToolFailure", "ToolSpec", "run_tool", "tools_for"]

UNAVAILABLE_ERROR = "এই মুহূর্তে তথ্যটা পাওয়া যাচ্ছে না।"
BAD_ARGUMENTS_ERROR = "টুলের আর্গুমেন্ট ঠিক নেই; নাম ও ধরন মিলিয়ে আবার কল করুন।"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    schema: dict  # {"type": "function", "function": {name, description, parameters}}
    fn: Callable[[SessionUserdata, dict], str | dict]
    channels: frozenset[Channel]


def _schema(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": " ".join(description.split()),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
            },
        },
    }


_STR = {"type": "string"}
_ALL = frozenset(Channel)
_OUTBOUND = frozenset({Channel.outbound_coldcall, Channel.outbound_followup})
# Lead tools act on the called client / their booked viewing; offering them without
# one only invites failed calls.
_NEEDS_CLIENT = {"confirm_interest", "schedule_followup", "reschedule_viewing"}
_NEEDS_VIEWING = {"reschedule_viewing"}

_SEARCH_APARTMENTS = _schema(
    "search_apartments",
    """Search property listings using only the criteria the customer has stated
    or confirmed *in this conversation* (asking for "the same as last time" confirms
    the previous conversation's search).

    Leave every other argument out, including numbers or types from on-file
    notes or earlier conversations they haven't confirmed in this one. Never hold a
    search back for missing fields, except that rent or buy is asked first when nothing
    they said settles it: a location alone searches that whole area at any
    price, a budget alone searches every location, a property type alone searches
    that type everywhere. Ask a clarifying question first only if they've given
    nothing to search on. When they change one thing (another area, a new budget), keep the
    others they gave, but never carry a budget between buying and renting. Rent and sale budgets differ in scale (thousands vs.
    lakhs/crores): reset budget_min and budget_max as soon as the customer
    switches between renting and buying.""",
    {
        "budget_min": {
            "type": "number",
            "description": "Minimum price/rent the customer will consider, if stated.",
        },
        "budget_max": {
            "type": "number",
            "description": 'Maximum price/rent the customer will consider, if stated. A budget means "about this much": the search also includes homes slightly past it.',
        },
        "budget_min_strict": {
            "type": "boolean",
            "description": 'True only if they made budget_min a hard floor ("minimum", "at least", "কমপক্ষে", "er kom na").',
        },
        "budget_max_strict": {
            "type": "boolean",
            "description": 'True only if they made budget_max a hard ceiling ("maximum", "at most", "সর্বোচ্চ", "er beshi na"). "15000 er moddhe" alone is not strict.',
        },
        "location": {
            "type": "string",
            "description": 'One city or neighborhood the customer wants, if stated, always in English spelling (e.g. "Mohammadpur" for মোহাম্মদপুর) whatever language the customer used. Keep a sector or section number they give ("Mirpur 12", "Uttara Sector 7", "Gulshan 2"; "মিরপুর ১২" -> "Mirpur 12") and drop words like "near" or "area": results start in that sector, then add the ones next to it.',
        },
        "locations": {
            "type": "array",
            "items": _STR,
            "description": 'Two or more separate areas, each spelled as for location, instead of location ("Dhanmondi ba Mirpur" -> ["Dhanmondi", "Mirpur"]).',
        },
        "location_mode": {
            "type": "string",
            "enum": ["all", "any"],
            "description": 'With locations: "all" when they want to see each area ("A ebong B", "A and B", "A o B"); "any" when either will do ("A ba B", "A or B", "ei duitar moddhe", "je kono ekta").',
        },
        "property_type": {
            "type": "string",
            "description": "One of apartment (a flat), studio, duplex, commercial (shop/office space) or plot (land), if stated. বাসা, বাড়ি, বাড়ি ভাড়া, ঘর, basa, bari, basha, \"house\" or \"a home\" all mean a flat: leave it out. We have no separate houses: if they insist on a whole one (পুরো বাড়ি, আলাদা বাড়ি), say so in a few words and offer flats. villa means duplex. Studios, duplexes, commercial space and plots are only returned when asked for.",
        },
        "listing_type": {
            "type": "string",
            "enum": ["rent", "sale", "either"],
            "description": '"rent" or "sale" (sale covers buying), if stated. "either" only if they said both are fine.',
        },
        "bedrooms": {"type": "integer", "description": "Number of bedrooms wanted, if stated."},
        "bedrooms_or_more": {
            "type": "boolean",
            "description": 'True only if more bedrooms are fine too ("at least 2", "কমপক্ষে ২ বেড", "২ বা ৩ বেড").',
        },
        "bathrooms": {"type": "number", "description": "Minimum number of bathrooms wanted, if stated."},
        "sqft": {
            "type": "number",
            "description": 'Size wanted in square feet, if stated ("বারোশো স্কয়ার ফিট" -> 1200).',
        },
        "sqft_mode": {
            "type": "string",
            "enum": ["about", "at_least", "at_most"],
            "description": 'With sqft: "at_least" for "কমপক্ষে"/"অন্তত"/"minimum", "at_most" for "সর্বোচ্চ"/"এর বেশি না", else "about".',
        },
        "amenities": {
            "type": "array",
            "items": _STR,
            "description": 'Amenities the customer cares about, e.g. ["parking", "lift"]. Listings record: lift, generator_backup, parking, gas_line, gym, security_guard, rooftop_access, furnished.',
        },
        "more": {
            "type": "boolean",
            "description": 'True when they ask for more or other options with the same criteria ("aro dekhao", "show me more"): returns homes not shown yet.',
        },
    },
)

_SEARCH_OFFERS = _schema(
    "search_offers",
    """Find the current offers on sale listings: price discounts and payment or fee perks
    (installment plans, reduced booking money, fee waivers, free parking). Call it when the
    customer asks about offers, discounts or deals on homes for sale. Rentals never have
    any: asked about those, don't call it, say so.""",
    {
        "listing_number": {
            "type": "integer",
            "description": "A listing's #number from search_apartments (or the one being viewed), to get only the offers on that listing.",
        },
        "location": {
            "type": "string",
            "description": "City or area, in English spelling, to get offers on listings there.",
        },
        "offer_type": {
            "type": "string",
            "description": "Only this kind: percent_discount, flat_discount, single_payment_discount, installment_plan, reduced_booking_money, fee_waiver or free_parking.",
        },
    },
)

_UPDATE_BOOKING_FORM = _schema(
    "update_booking_form",
    """Fill in the viewing booking form. Call it ONLY once the customer confirms
    they want to book a viewing (do not call it when they are only inquiring about
    how viewings work or how to visit); and again whenever they give or change a detail;
    pass only what they said in this conversation and leave the rest out. It tells
    you what's still missing, and when the form is complete, to read it back and ask
    them to confirm. Never ask for an email address.""",
    {
        "listing_number": {
            "type": "integer",
            "description": "The #number search_apartments gave the listing to view.",
        },
        "proposed_datetime": {
            "type": "string",
            "description": 'Local ISO 8601 date/time for the viewing, e.g. "2026-08-25T15:00:00".',
        },
        "full_name": {"type": "string", "description": "The customer's name, as they gave it."},
        "phone": {
            "type": "string",
            "description": "The customer's mobile number, exactly as they said or typed it.",
        },
    },
)

_BOOK_APPOINTMENT = _schema(
    "book_appointment",
    """Book the viewing on the booking form, as it was last read back to the
    customer. Call it only after update_booking_form said the form is complete,
    you read the name, phone number, property and time back to the customer, and
    they clearly said yes to it in a later message: it is refused in the reply that reads
    them back. It takes no arguments: to change a detail, call
    update_booking_form instead.""",
    {},
)

_END_CALL = _schema(
    "end_call",
    """Ends the call. Say your goodbye first, then call this in the same reply: the call ends once
    the goodbye has played. Nothing more can be said after it.""",
    {"reason": {"type": "string", "description": "Brief reason the call is ending, if any."}},
)

_SEARCH_KNOWLEDGE_BASE = _schema(
    "search_knowledge_base",
    """Look up facts about the agency in its knowledge base: policies, fees,
    processes, documents, FAQs and areas covered. Use it before answering any
    question about the agency itself, not for details of a property. Only the
    facts it returns may be stated; if it finds nothing, don't say you lack
    it: point the customer to the team's phone and head office.""",
    {
        "query": {
            "type": "string",
            "description": 'The customer\'s question, rephrased as a short standalone search query (e.g. "service charge for rentals").',
        }
    },
    ["query"],
)

_CONFIRM_INTEREST = _schema(
    "confirm_interest",
    """(Outbound cold-call only) Record whether the client is still interested
    in hearing about listings after being contacted proactively. Call this as
    soon as you know the answer, early in the call.""",
    {
        "still_interested": {
            "type": "boolean",
            "description": "True if the client wants to keep talking about listings.",
        },
        "reason_if_not": {"type": "string", "description": "Brief reason given, if they're not interested."},
    },
    ["still_interested"],
)

_SCHEDULE_FOLLOWUP = _schema(
    "schedule_followup",
    """(Outbound calls only) If the client would rather be contacted again
    later instead of right now, schedule a new call and end the
    current call politely. Only with a day and time the client said: if they gave
    none, ask when suits them instead of calling this, and don't say goodbye yet.""",
    {
        "follow_up_date": {
            "type": "string",
            "description": 'Local ISO 8601 date/time to call back, e.g. "2026-09-01T10:00:00".',
        },
        "note": {"type": "string", "description": "Brief note on why/what to follow up about."},
    },
    ["follow_up_date", "note"],
)

_RESCHEDULE_VIEWING = _schema(
    "reschedule_viewing",
    """(Viewing follow-up calls only) Move the customer's booked viewing to a new
    day and time they asked for. Their name and number are already on file.""",
    {
        "new_datetime": {
            "type": "string",
            "description": 'Local ISO 8601 date/time of the viewing, e.g. "2026-09-01T10:00:00".',
        }
    },
    ["new_datetime"],
)


def _spec(schema: dict, fn: Callable[[SessionUserdata, dict], str | dict], channels: frozenset[Channel]) -> ToolSpec:
    return ToolSpec(schema["function"]["name"], schema, fn, channels)


# The model's arguments are passed straight through as keyword arguments, so a
# wrong or missing one is a TypeError that run_tool reports back.
_SPECS = [
    _spec(_SEARCH_APARTMENTS, lambda ud, a: search_apartments(ud, **a), _ALL),
    _spec(_SEARCH_OFFERS, lambda ud, a: search_offers(ud, **a), _ALL),
    _spec(_UPDATE_BOOKING_FORM, lambda ud, a: update_booking_form(ud, **a), _ALL),
    _spec(_BOOK_APPOINTMENT, lambda ud, a: book_appointment(ud, **a), _ALL),
    _spec(_END_CALL, lambda ud, a: end_call(ud, **a), _ALL),
    # confirm_interest / schedule_followup only work against a cold call's lead and
    # call_schedule row -- offering them on inbound just invites failed calls.
    _spec(_CONFIRM_INTEREST, lambda ud, a: confirm_interest(ud, **a), _OUTBOUND),
    _spec(_SCHEDULE_FOLLOWUP, lambda ud, a: schedule_followup(ud, **a), _OUTBOUND),
    # Needs the lead's booked viewing (see tools_for).
    _spec(_RESCHEDULE_VIEWING, lambda ud, a: reschedule_viewing(ud, **a), _OUTBOUND),
]


def tools_for(
    channel: Channel,
    config: ResolvedAgentConfig,
    *,
    has_client: bool = True,
    has_viewing: bool = False,
) -> list[ToolSpec]:
    """The tools a call on this channel offers the LLM. The lead tools need a
    resolved client (has_client) and reschedule_viewing a booked viewing
    (has_viewing: userdata.upcoming_viewing is not None); the knowledge-base
    lookup only when the config turns it on."""
    specs = [
        spec
        for spec in _SPECS
        if channel in spec.channels
        and (has_client or spec.name not in _NEEDS_CLIENT)
        and (has_viewing or spec.name not in _NEEDS_VIEWING)
    ]
    if config.rag_enabled:
        specs.append(
            _spec(
                _SEARCH_KNOWLEDGE_BASE,
                lambda ud, a: search_knowledge_base(ud, a["query"], config=config),
                _ALL,
            )
        )
    return specs


def run_tool(spec: ToolSpec, userdata: SessionUserdata, args: dict) -> dict:
    """Runs a tool call: {"result": ...}, or {"error": <Bangla message>} when the
    tool refused (ToolFailure), the arguments were bad (ValueError, TypeError), or
    anything else went wrong. Never raises."""
    try:
        return {"result": spec.fn(userdata, args or {})}
    except ToolFailure as exc:
        return {"error": exc.message}
    except ValueError as exc:
        return {"error": f"{BAD_ARGUMENTS_ERROR} ({exc})"}
    except (TypeError, KeyError) as exc:
        logger.warning("bad arguments for %s: %r", spec.name, exc)
        return {"error": BAD_ARGUMENTS_ERROR}
    except Exception:
        logger.exception("tool %s failed", spec.name)
        return {"error": UNAVAILABLE_ERROR}
