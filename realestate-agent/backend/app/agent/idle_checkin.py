"""Asks a quiet customer whether they need anything else, and ends the call if
they don't.

Quiet means no turn reached the conversation. The turn gate drops background
speech and noise without adding it to the chat, so only the customer's own
questions, spoken or typed, restart the clock. The clock runs only while the
agent is listening: a long answer doesn't use it up.

After `idle_s` of that, the agent asks a conversation-aware check-in question
(composed by a light LLM, or falling back to context-aware templates).
A customer who answers restarts the clock. With no turn at all within `grace_s`,
the agent says goodbye (IDLE_GOODBYE_LINES) and the call ends.
"""

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from livekit.agents import AgentSession

from app.agent.prompt_defaults import IDLE_CHECKIN_LINES, IDLE_GOODBYE_LINES
from app.agent.quick_models import reasoning_for

logger = logging.getLogger("agent.idle_checkin")

_BENGALI_RE = re.compile("[ঀ-৲৴-৿]")
_CONTACT_RE = re.compile(r"\+?\d(?:[\s-]?\d){6,}|\S+@\S+\.\w+")

_CHECK_IN_SYSTEM = """You write the short line a real-estate agency's phone assistant says aloud when the customer \
has gone quiet for 20 seconds.
Goal: In 1 short, polite, natural spoken question (under 12 words), check in with the customer based on the \
RECENT conversation to help move things forward.
Rules:
- If the assistant just asked a question or asked the user to choose (e.g. asking which flat, size, or area they prefer): directly follow up on that question or choice (e.g. "শুনতে পাচ্ছেন কি? কোন ফ্ল্যাটটি দেখতে চান, একটু জানাবেন?").
- If an appointment or flat viewing was just booked: ask if they have questions about this property or if they need anything else (e.g. "বুকিং তো সম্পন্ন হলো, এই ফ্ল্যাট নিয়ে আপনার কি আর কিছু জানার আছে?").
- If properties were just shown or discussed: ask if they liked those options or want to check another area or budget.
- If they asked a question and got an answer: ask if they need clarification or have any other questions.
- If the call just started or little was said: ask how you can help or what kind of flat they are looking for.
- Language: match the language used by the customer and assistant:
  - Bangla: write in Bengali script, respectful আপনি form, everyday conversational spoken Bangla. If asking whether the caller is still there, write "আপনি কি, লাইনে আছেন?" with a comma pause so it sounds like a genuine, natural question.
  - English: everyday spoken English.
- Do NOT repeat the assistant's previous message.
- Do NOT invent prices, fake numbers, or non-existent listings.
- Keep it warm, polite, and under 12 words.
Reply with JSON only: {"text": "..."}"""

PROACTIVE_TRAIL_WITH_LISTINGS_BN: tuple[str, ...] = (
    "আপনি কি স্ক্রিনে দেখানো ফ্ল্যাটগুলোর কোনোটির বিস্তারিত দেখতে বা সরাসরি ভিজিট করতে চান?",
    "এই ফ্ল্যাটগুলোর বাজেট বা লোকেশন কি আপনার পছন্দের সাথে মিলেছে, নাকি অন্য কোনো এলাকা দেখতে চান?",
    "কোনো নির্দিষ্ট ফ্ল্যাট সম্পর্কে আপনার কোনো প্রশ্ন থাকলে আমাকে নিঃসংকোচে বলতে পারেন।",
)

PROACTIVE_TRAIL_NO_LISTINGS_BN: tuple[str, ...] = (
    "আপনি ঢাকায় কোন এলাকায় এবং কেমন বাজেটে ফ্ল্যাট খুঁজছেন? আমাকে একটু জানালে আমি খুঁজে দিতে পারি।",
    "আমি কি আপনাকে সঠিক ফ্ল্যাট খুঁজে পেতে সাহায্য করতে পারি? আপনার কেমন ফ্ল্যাট পছন্দ বলুন।",
    "প্রপার্টি বা ফ্ল্যাট সম্পর্কিত কোনো প্রশ্ন থাকলে আমাকে নির্দ্বিধায় বলতে পারেন।",
)

PROACTIVE_TRAIL_WITH_LISTINGS_EN: tuple[str, ...] = (
    "Would you like more details on any of these apartments or schedule an in-person viewing?",
    "Does the budget and location match what you're looking for, or would you like to explore other areas?",
    "Feel free to ask if you have any questions about these properties.",
)

PROACTIVE_TRAIL_NO_LISTINGS_EN: tuple[str, ...] = (
    "Which area in Dhaka and what budget are you looking for an apartment in? I can find options for you.",
    "Can I help you find a specific apartment or location? Feel free to let me know.",
    "Please let me know if you have any questions about properties in Dhaka.",
)


def _reply_language(session: AgentSession) -> str:
    """The language of the agent's last reply; Bangla, the default, when none."""
    for item in reversed(session.history.items):
        if getattr(item, "role", None) == "assistant" and (text := item.text_content):
            return "bn" if _BENGALI_RE.search(text) else "en"
    return "bn"


def _recent_exchanges(session: AgentSession, limit: int = 6) -> list[tuple[str, str]]:
    """Returns recent (role, text) exchanges from session history."""
    out: list[tuple[str, str]] = []
    history = getattr(session, "history", None)
    items = getattr(history, "items", None) or []
    for item in items:
        if getattr(item, "type", None) != "message" or getattr(item, "role", None) not in (
            "user",
            "assistant",
        ):
            continue
        if text := getattr(item, "text_content", None):
            out.append((item.role, text))
    return out[-limit:]


async def compose_check_in(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    history: list[tuple[str, str]],
    *,
    userdata: Any = None,
    lang: str = "bn",
    timeout_s: float = 2.5,
) -> str | None:
    """Calls the light LLM to compose a conversation-aware check-in question."""
    lines = ["Recent conversation:"]
    for role, text in history:
        lines.append(f"{'Customer' if role == 'user' else 'Assistant'}: {text}")
    if not history:
        lines.append("(call just started, customer is quiet)")

    pending = getattr(userdata, "pending_booking", None)
    if pending is not None:
        state = getattr(pending, "state", None)
        lines.append(f"[Context: Booking state is {state}]")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _CHECK_IN_SYSTEM},
            {"role": "user", "content": "\n".join(lines)},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
        "max_tokens": 80,
        "reasoning": reasoning_for(model),
        "provider": {"sort": "latency", "data_collection": "deny"},
    }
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
        data = json.loads(content)
        text = (data.get("text") or "").strip()
        if text and len(text.split()) <= 16 and not _CONTACT_RE.search(text):
            logger.info(
                "idle check-in generated by %s in %.2fs: %r",
                model,
                time.perf_counter() - started,
                text,
            )
            return text
    except (TimeoutError, asyncio.TimeoutError):
        logger.info("idle check-in LLM timed out after %.2fs", timeout_s)
    except Exception as exc:
        logger.warning("idle check-in LLM failed: %s", exc)
    return None


class IdleCheckIn:
    """Attach, then call start() once the greeting has played out."""

    def __init__(
        self,
        *,
        session: AgentSession,
        on_end: Callable[[], Awaitable[None]],
        idle_s: float = 20.0,
        grace_s: float = 10.0,
        client: httpx.AsyncClient | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.session = session
        self._on_end = on_end
        self.idle_s = idle_s
        self.grace_s = grace_s
        self.client = client
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self._started = False
        self._asked = False
        self._prompt_index = 0
        self._timer: asyncio.TimerHandle | None = None
        self._tasks: set[asyncio.Task] = set()

    def attach(self) -> None:
        self.session.on("conversation_item_added", self._on_item)
        self.session.on("agent_state_changed", self._on_agent_state)
        self.session.on("close", lambda _ev: self._cancel())

    def start(self) -> None:
        self._started = True
        self._arm(self.idle_s)

    def _on_item(self, ev) -> None:
        if not self._started or getattr(ev.item, "role", None) != "user":
            return
        # The customer answered: the LLM handles it, and the clock restarts in
        # case no reply follows.
        self._asked = False
        self._arm(self.idle_s)

    def _on_agent_state(self, ev) -> None:
        if not self._started:
            return
        if ev.new_state in ("thinking", "speaking"):
            self._cancel()
        elif ev.new_state == "listening":
            self._arm(self.grace_s if self._asked else self.idle_s)

    def _arm(self, delay: float) -> None:
        self._cancel()
        self._timer = asyncio.get_running_loop().call_later(delay, self._fire)

    def _cancel(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _fire(self) -> None:
        self._timer = None
        # Don't interrupt if caller is currently speaking
        if getattr(self.session, "user_state", None) == "speaking":
            self._arm(2.0)
            return
        self._spawn(self._end() if self._asked else self._check_in())

    def _pick_check_in_line(self) -> str:
        lang = _reply_language(self.session)
        userdata = getattr(self.session, "userdata", None)
        if userdata is None:
            return IDLE_CHECKIN_LINES[lang]

        history = _recent_exchanges(self.session)
        last_caller = next((t for r, t in reversed(history) if r == "user"), None)
        last_bot = next((t for r, t in reversed(history) if r == "assistant"), None)

        from app.agent.quick_reply import _VIEWING_OR_BOOKING_NEGATION_RE

        caller_declined_viewing = False
        if last_caller:
            caller_declined_viewing = bool(_VIEWING_OR_BOOKING_NEGATION_RE.search(last_caller))

        pending = getattr(userdata, "pending_booking", None)
        if pending is not None and caller_declined_viewing:
            userdata.pending_booking = None
            pending = None

        if pending is not None:
            from app.agent.userdata import BookingState

            state = getattr(pending, "state", None)
            if state != BookingState.booked:
                bot_asked_non_booking = False
                if last_bot and last_bot.rstrip().endswith(("?", "？")):
                    if not any(k in last_bot.lower() for k in ["দিন", "সময়", "নাম", "নম্বর", "কনফার্ম", "date", "time", "name", "phone", "confirm"]):
                        bot_asked_non_booking = True

                if not bot_asked_non_booking:
                    has_name = bool(getattr(pending, "full_name", None) or getattr(userdata, "customer_name", None))
                    if getattr(userdata, "customer_name", None) and not getattr(pending, "full_name", None):
                        pending.full_name = userdata.customer_name

                    if lang == "bn":
                        if not getattr(pending, "proposed_datetime", None):
                            return "আপনি কি, শুনতে পাচ্ছেন? ফ্ল্যাটটি দেখার সুবিধাজনক দিন বা সময়টা জানাবেন কি?"
                        if not has_name:
                            return "শুনতে পাচ্ছেন কি? বুকিংয়ের জন্য আপনার পুরো নামটি একটু বলবেন?"
                        if not getattr(pending, "phone", None):
                            return "শুনতে পাচ্ছেন কি? বুকিংয়ের জন্য আপনার মোবাইল নম্বরটি বলবেন কি?"
                        if state == BookingState.review:
                            return "আপনি কি, লাইনে আছেন? বুকিংটি কি নিশ্চিত করবেন?"
                        return "শুনতে পাচ্ছেন কি? আমি আপনার বুকিং প্রসেস করতে লাইনেই আছি।"
                    else:
                        if not getattr(pending, "proposed_datetime", None):
                            return "Can you hear me? Could you let me know your preferred day or time to view the flat?"
                        if not has_name:
                            return "Can you hear me? Could you please share your full name for the booking?"
                        if not getattr(pending, "phone", None):
                            return "Can you hear me? Could you please share your mobile number for the booking?"
                        if state == BookingState.review:
                            return "Are you still with me? Would you like to confirm the booking?"
                        return "Can you hear me? I am here to help process your booking."
            else:
                return (
                    "বুকিং সম্পর্কিত বা অন্য কোনো বিষয়ে আপনার কি আর কিছু জানার আছে?"
                    if lang == "bn"
                    else "Do you have any questions regarding your booking or anything else?"
                )

        # If the assistant recently asked a question or asked the user to choose
        if last_bot and last_bot.rstrip().endswith(("?", "？")):
            if lang == "bn":
                return "আপনি কি, শুনতে পাচ্ছেন? আগের প্রশ্নটির ব্যাপারে আপনার মতামত জানালে সুবিধা হতো।"
            else:
                return "Can you hear me? Feel free to let me know your thoughts on that."

        shown = getattr(userdata, "shown_listings", None) or {}
        if lang == "bn":
            lines = PROACTIVE_TRAIL_WITH_LISTINGS_BN if shown else PROACTIVE_TRAIL_NO_LISTINGS_BN
        else:
            lines = PROACTIVE_TRAIL_WITH_LISTINGS_EN if shown else PROACTIVE_TRAIL_NO_LISTINGS_EN

        line = lines[self._prompt_index % len(lines)]
        self._prompt_index += 1
        return line

    async def _check_in(self) -> None:
        logger.info("customer idle for %.0fs, generating check-in line", self.idle_s)
        self._asked = True
        line: str | None = None
        if self.client and self.api_key and self.model:
            history = _recent_exchanges(self.session)
            line = await compose_check_in(
                client=self.client,
                base_url=self.base_url or "https://openrouter.ai/api/v1",
                api_key=self.api_key,
                model=self.model,
                history=history,
                userdata=getattr(self.session, "userdata", None),
                lang=_reply_language(self.session),
            )
        if not line:
            line = self._pick_check_in_line()

        # Check if customer started speaking or session closed while LLM was thinking
        if not self._started or not self._asked:
            return
        if getattr(self.session, "user_state", None) == "speaking":
            self._arm(2.0)
            return

        self.session.say(line)

    async def _end(self) -> None:
        logger.info("no answer to the check-in in %.0fs, ending the call", self.grace_s)
        self._started = False
        try:
            handle = self.session.say(
                IDLE_GOODBYE_LINES[_reply_language(self.session)], allow_interruptions=False
            )
            await handle.wait_for_playout()
        finally:
            await self._on_end()

    def _spawn(self, coro: Awaitable[None]) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            logger.error("idle check-in failed", exc_info=exc)
