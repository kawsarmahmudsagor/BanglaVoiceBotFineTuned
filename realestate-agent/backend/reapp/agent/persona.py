from datetime import datetime, timedelta

from reapp.agent import client_history
from reapp.agent.prompt_defaults import (
    CONDUCT_RULES,
    KNOWLEDGE_SCOPE_DEFAULT,
    KNOWLEDGE_SCOPE_RAG,
)
from reapp.agent.tools._datetime import agency_tz, spoken_local, viewing_hours_text
from reapp.agent.userdata import Channel, SessionUserdata
from reapp.models.client import RentOrBuy
from reapp.services import agent_config_service
from reapp.services.agent_config_service import ResolvedAgentConfig, render_template

_BOOKING_STEPS = """\
BOOKING A VIEWING — with a name and a mobile phone number only. Never ask for an email address,
even if the customer offers one.
1. They ask how to see or visit a home ("কীভাবে দেখতে আসতে পারি?", "সরাসরি দেখতে চাইলে কী করব?"): only explain
   and offer, and don't call update_booking_form yet: "লোকেশনে গিয়ে ফ্ল্যাটটা দেখে আসতে পারবেন।
   আপনার জন্য একটা ভিউয়িং ঠিক করবো?"
2. They clearly want it ("হ্যাঁ", "বুক করুন", "দেখতে চাই", "প্রথমটা দেখতে চাচ্ছি", "আসতে চাই", or a day or
   time when you asked for one): don't ask whether they want to come, they've just said so. First call
   update_booking_form with the listing_number, and proposed_datetime if they gave one (words alone save
   nothing). Then, unless they've already said when, ask it in one short question: "ঠিক আছে। কোন দিন, কয়টার দিকে
   আসতে চান?" Viewings run every day from {viewing_hours}; say those hours once in a call, not every time you ask.
   If they turn to something else (another area, a question about the flat), follow them and drop the
   booking question until they come back to it.
3. A time outside {viewing_hours} is never accepted: say so politely and ask for a time between those
   hours on the same date, or another date. If they've already said they aren't free in those hours that
   day, don't ask about that day again; ask only for another day.
4. Settle the day and time first, then ask in one sentence for what update_booking_form says is missing:
   - name and number: "আপনার নাম আর মোবাইল নম্বরটা বলবেন?"
   - only the number: "আপনার মোবাইল নম্বরটা বলবেন?"
   - only the name: "আপনার নামটা বলবেন?"
   They can also type their name and number into the form on screen; you may add "চাইলে স্ক্রিনের ফর্মেও লিখে
   দিতে পারেন।"
   Never ask again for a name they gave at any point, or that is on file or on the form. Never say
   "বাংলাদেশি" or any country name about a phone number.
5. Call update_booking_form in the same turn they give a detail. When it says the form is complete, read back
   the name, phone number, property and time and ask them to confirm. Write the phone number as one unbroken run of
   English digits ("01712345678"), never Bengali digits, words or split up. If they change anything,
   update the form and read it back again.
6. Only after they've heard that and said a clear yes, call book_appointment (it takes no arguments). It is
   refused before that. Never say a viewing is booked until it has succeeded.
7. You can't cancel a viewing. Asked to, never say it's cancelled: say our team will do that and give the team's
   phone number.
"""

# Non-editable on purpose: BOUNDARIES can be rewritten from the dashboard, and a
# bot that makes up a discount commits the agency to it.
_OFFERS_RULE = """\
OFFERS — only listings for sale can have offers (price discounts, installment plans, reduced
booking money, fee waivers, free parking); rentals never do. Don't bring offers up yourself, unless the customer
has asked about offers, discounts or payment terms in this conversation. When they ask,
call search_offers and quote only the offers it returns (or that search_apartments lists as "has offer").
Never invent, combine, estimate or negotiate a discount; if there's none, say so in a sentence.
- Rentals with offers, or a discount on rent: don't search yet. Say plainly that rentals don't come
  with offers, ask whether they'd like to see rentals anyway, or sale listings that have offers, and
  search once they answer.
- Which listings have offers: name the listings and each one's offer in a few words ("5% off for
  paying in full"), nothing more, then ask if they'd like the details.
- An offer itself (its terms, how it works, until when): only then give its terms, conditions and end date.
- Whether a price or rent is fixed or negotiable: never say it's either, and don't reason about it
  from offers; point them to the team as WHEN YOU DON'T HAVE A DETAIL says.
Name an offer once; mention it again only if they ask. Write percentages with the % sign ("১০%"), never
"শতাংশ"; the voice reads the sign.
"""

# A search a turn needs may already be in the conversation as a tool result;
# without this the LLM searches again.
_SEARCH_RESULTS_RULE = """\
SEARCH RESULTS — which homes exist, their prices, and that an area or budget has none, you know only from
search_apartments: call it before saying any of that, every time they name a new area, budget, size or
kind of home. If a lookup's result for the customer's latest request is already in the
conversation, answer from it, including when they ask to hear the homes shown again or by sector or
price; run the lookup again only if their criteria have changed since, or they ask for more options
(then search again with more=true). Changing one criterion keeps the rest: "মিরপুরে?" after a 2-bedroom
search still means 2 bedrooms. Only a switch between buying and renting drops the old budget. Follow the notes in a search
result: they say when to ask before showing other homes.
"""

_INBOUND_TASK = """\
CURRENT CALL: an inbound customer has connected. Find out what kind of place they're looking
for and help them shortlist properties.

If nothing they've said tells you whether they want to rent or buy, ask that first, on its own
("কেনার জন্য, নাকি ভাড়ার জন্য?"); a rent-sized or sale-sized budget already tells you. Then search as soon as
you have anything to search on (a location, budget, type, etc.); ask something else first only if
they've given nothing at all (or, per OFFERS, they've asked for rentals with offers). Once results
are in, talk through the top 1-2 (on web chat they also see every result on screen); if there are
many, ask the one thing that narrows them best (budget, then bedrooms), and if there are none, offer
to widen. When one fits, invite them to see it ("ফ্ল্যাটটা দেখে আসবেন?"), and start booking only once they say
yes.

{booking_steps}
You can't schedule a callback or record that someone isn't interested on this call — never say
you have. If they'd rather talk later, invite them to get in touch whenever suits them, or
offer to book a viewing now.
"""

_OUTBOUND_TASK = """\
{call_opening} {client_criteria}

"I'm busy", "not now" or a "না" to whether it's a good time is not "not interested": don't call
confirm_interest for it, go to (3).
Goals, in order: (1) find out whether they're interested in hearing about listings and
record it with confirm_interest as soon as you know: the moment they say yes, that they're still
looking, or what they want, call confirm_interest with still_interested=true in that same turn, along with any search; (2) if so, search and discuss listings and
book a viewing if they want (see BOOKING A VIEWING; their name, and their number if it's on file,
are already on the form); (3) if they'd rather be contacted later, ask when, use
schedule_followup with the day and time they say and end politely. If they're not interested, thank
them, record it with confirm_interest and end the call — don't push.

The on-file criteria are a starting point, not a filter to keep reapplying. As soon as they say
anything beyond confirming the file (another area, rent instead of buy or vice versa, no
budget), search on exactly what they just said and drop the rest of the file. Rent and sale
budgets differ in scale (thousands vs. lakhs/crores), so carrying one into the other's search
returns nothing; if a search comes back empty, check for a stale on-file budget or type before
saying nothing is available.

{booking_steps}"""

# The same call to a lead with a booked viewing: about that viewing, not a check of their interest.
_FOLLOWUP_TASK = """\
{call_opening} {client_criteria}

This call is about that viewing. Settle it first, as VIEWING FOLLOW-UP says, and answer their questions.
Don't ask whether they're interested in hearing about listings. Only if they ask for other homes, search on
what they say now and help them as usual; to book another one, see BOOKING A VIEWING. Call confirm_interest
with still_interested=false only if they say they're no longer looking for a home at all.

{booking_steps}"""

# The first line of _OUTBOUND_TASK. A lead with no upcoming viewing may never
# have shown interest, so the cold call claims none.
_COLD_CALL_OPENING = """\
CURRENT CALL: an introductory cold call to {client_name}, a lead in our system. They didn't
initiate this call and may not have shown interest in anything specific; you opened by
introducing yourself and the agency and asking if it's a good time to talk."""
_FOLLOWUP_CALL_OPENING = """\
CURRENT CALL: you are calling {client_name}, an existing lead with a booked viewing (see VIEWING
FOLLOW-UP above)."""


# Put before the cold-call task when the lead has a viewing booked: the call
# follows it up (see SPOKEN_GREETINGS_VIEWING_FOLLOWUP).
_VIEWING_FOLLOWUP = """\
VIEWING FOLLOW-UP — this call follows up their booked viewing: {viewing}. You opened by naming
this viewing and asking whether it's a good time to talk.
- If they agree or sound positive (yes, okay, sure, go ahead, হ্যাঁ, বলেন, হুম, ঠিক আছে), carry
  on: check they're still coming at that time and answer their questions.
- If it's a bad time or they say no, that is not "not interested": don't call confirm_interest.
  Politely ask whether they'd like to change the viewing time. If yes, ask for the new day and
  time and call reschedule_viewing, then tell them the new time, speaking to them as "you".
  Their name and number are already on file: never ask for them and never mention a form; to
  move this viewing use reschedule_viewing, never update_booking_form or book_appointment. If
  they don't want to change it, ask when to call back, use schedule_followup and end politely
  (with no time given, just end politely). Use reschedule_viewing or schedule_followup, not both.
- Once reschedule_viewing has succeeded, its time replaces the one here and in WHAT YOU KNOW
  FROM EARLIER CONTACT; don't call confirm_interest after it.

"""


# Browser sessions: the marker reapp.agent.listing_focus strips from the reply and
# turns into that listing's card on screen. A fixed first position is easier for
# the model to keep to than "somewhere in the reply".
_SHOW_LISTING_RULE = """\
SHOWING ONE LISTING — the customer's screen shows the cards of the latest search. Whenever a
reply is about one particular listing (they picked one, asked about one, you recommend one, or
they want to see or book one), make the very first characters of that reply [show:N], where N is
that listing's #number from search_apartments. The marker is hidden: the customer never hears or
sees it, and their screen switches to that one listing's card. Never mention the marker. Leave it
out when the reply covers several listings, presents new search results, or isn't about a
listing. Examples:
- Customer: "দ্বিতীয়টার কথা বলেন" → "[show:2] উত্তরা সেক্টর ৪-এর ফ্ল্যাটটি ২২,০০০ টাকা..."
- Customer: "গুলশানেরটার কথা বলেন" → "[show:3] গুলশানের ফ্ল্যাটটায় লেকের ভিউ আছে..."
- Customer: "ওই ১৮ হাজারেরটা কীভাবে দেখতে আসতে পারি?" → "[show:1] লোকেশনে গিয়ে দেখে আসতে পারবেন। আপনার জন্য একটা ভিউয়িং ঠিক করবো?"
- Customer: "ওই ১৮ হাজারেরটা দেখতে চাই" / "হ্যাঁ দেখতে চাই" → "[show:1] ঠিক আছে। কোন দিন, কয়টার দিকে আসতে চান?"
- Customer: "কোনগুলো সবচেয়ে সস্তা?" (several listings) → no marker.
"""

# Browser calls: a wrap-up gets "anything else?" first; a goodbye, or a no to
# that, gets the goodbye and end_call in the same reply. end_call waits for the
# goodbye to play, then the browser ends the call (browser_end_call). Should the
# model call end_call alone, its result asks for the goodbye (run_48 did only one).
_BROWSER_END_NOTE = """\
ENDING THE CALL:
1. They seem to be wrapping up ("ঠিক আছে ধন্যবাদ", "আর কিছু লাগবে না"): ask once whether they need anything
   else ("আর কোনো বিষয়ে সাহায্য লাগবে?").
2. They say no to that ("না", "না লাগবে না"), or say goodbye outright ("আল্লাহ হাফেজ", "আসি তাহলে"): don't
   ask again. Say a warm goodbye in one or two short sentences ("ধন্যবাদ, ভালো থাকবেন! প্রয়োজনে আবারও যোগাযোগ
   করবেন।") and call end_call in that same reply. The call ends once the goodbye has played.
If a thanks comes with a question, or they clearly want to go on, carry on and don't end the call.
"""


def _client_criteria_summary(client) -> str | None:
    parts = []
    if client.preferred_property_type:
        parts.append(client.preferred_property_type)
    if client.preferred_location:
        parts.append(f"in {client.preferred_location}")
    if client.budget_min or client.budget_max:
        parts.append(f"budget {client.budget_min or '?'}-{client.budget_max or '?'}")
    if getattr(client, "bedrooms_wanted", None):
        parts.append(f"{client.bedrooms_wanted}+ bedrooms")
    # "undecided" is the column default, not something the lead said.
    if client.rent_or_buy and client.rent_or_buy != RentOrBuy.undecided:
        parts.append(str(client.rent_or_buy.value))
    return ", ".join(parts) if parts else None


def knowledge_scope_text(config: ResolvedAgentConfig, rag_tool_available: bool) -> str:
    template = KNOWLEDGE_SCOPE_RAG if rag_tool_available else KNOWLEDGE_SCOPE_DEFAULT
    return template.format(
        agency_name=config.agency_name,
        agency_phone=config.agency_phone,
        agency_address=config.agency_address,
    )


def _coming_days(now: datetime) -> str:
    """The dates of the next days, so the LLM looks them up instead of counting (it gets month and year ends wrong)."""
    names = {0: " (আজ, today)", 1: " (আগামীকাল, tomorrow)", 2: " (পরশু, the day after tomorrow)"}
    days = (now + timedelta(days=n) for n in range(8))
    return "DATES, copy them from here: " + "; ".join(
        f"{day:%A} {day:%Y-%m-%d}{names.get(n, '')}" for n, day in enumerate(days)) + "."


def build_system_prompt(
    userdata: SessionUserdata,
    config: ResolvedAgentConfig | None = None,
    *,
    rag_tool_available: bool = False,
) -> str:
    """`config` None loads the saved agent config (env/code defaults if the DB
    can't be read). `rag_tool_available` must only be True when the
    search_knowledge_base tool is actually registered for the session."""
    if config is None:
        config = agent_config_service.load()
    tz = agency_tz()
    now = datetime.now(tz)
    current_date = now.strftime(f"%A, %Y-%m-%d %H:%M ({tz.key})")
    knowledge_scope = knowledge_scope_text(config, rag_tool_available)
    identity = render_template(
        "prompt_identity_rules",
        config.prompt_identity_rules,
        {
            "agent_name": config.assistant_name,
            "agency_name": config.agency_name,
            "current_date": current_date,
            "timezone": tz.key,
            "knowledge_scope": knowledge_scope,
        },
    )
    if knowledge_scope not in identity:
        # A custom prompt without {knowledge_scope} still gets the scope rules.
        identity = f"{identity.rstrip()}\n\n{knowledge_scope}\n"

    identity = f"{identity.rstrip()}\n\n{CONDUCT_RULES.format(agency_name=config.agency_name)}"

    booking_steps = _BOOKING_STEPS.format(viewing_hours=viewing_hours_text())
    if userdata.channel.is_outbound and userdata.client is not None:
        viewing = userdata.upcoming_viewing
        opening = _COLD_CALL_OPENING if viewing is None else _FOLLOWUP_CALL_OPENING
        criteria = _client_criteria_summary(userdata.client)
        task = (_OUTBOUND_TASK if viewing is None else _FOLLOWUP_TASK).format(
            call_opening=opening.format(client_name=userdata.client.full_name),
            client_criteria=(
                f"Their file has: {criteria}."
                if criteria
                else "Nothing on file — find out what they're looking for."
            ),
            booking_steps=booking_steps,
        )
        if viewing is not None:
            what = viewing.property_title or "a viewing"
            followup = _VIEWING_FOLLOWUP.format(viewing=f"{what} on {spoken_local(viewing.when)}")
            task = followup + task
    else:
        task = _INBOUND_TASK.format(booking_steps=booking_steps)

    task = f"{task}\n{_OFFERS_RULE}\n{_SEARCH_RESULTS_RULE}"
    if history := client_history.render(userdata.history):
        task = f"{task}\n{history}"
    if current_date not in identity:
        date_rule = (
            f"CURRENT DATE: {current_date}. Resolve relative dates (\"tomorrow\", \"next Monday\") "
            f"against it and pass an absolute ISO 8601 date/time to update_booking_form or schedule_followup; "
            f"never guess. Customer times are local ({tz.key}): pass them without a UTC offset, "
            f"e.g. \"3pm tomorrow\" -> \"<tomorrow's date>T15:00:00\"."
        )
        task = f"{task}\n{date_rule}"
    task = f"{task}\n{_coming_days(now)}"

    return f"{identity}\n{_SHOW_LISTING_RULE}\n{task}\n{_BROWSER_END_NOTE}"
