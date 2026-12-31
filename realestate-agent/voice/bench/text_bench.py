"""Text benchmark: scripted conversations through the call's real prompt, tools, database and LLM client, without
audio. Measures correctness (scenario checks + reply lints) and LLM latency.

    set -a; . ./.env; set +a; export DATABASE_URL=...realestate_opt   # a test database: calls write bookings
    voice/.venv/bin/python -m bench.text_bench --ollama gemma4:26b --out /tmp/run1.json     # local model, no credits
    voice/.venv/bin/python -m bench.text_bench --llm gpt-6-luna --out /tmp/run1.json [--only a,b] [--repeat 3]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import json
import re
import statistics
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from reapp.agent.booking_consent import note_customer, note_reply
from reapp.agent.persona import build_system_prompt
from reapp.agent.session_context import resolve_call
from reapp.agent.tools._datetime import agency_tz
from reapp.agent.tools.registry import tools_for
from reapp.db.session import SessionLocal
from reapp.models.booking import Booking, BookingChannel
from reapp.models.call_schedule import CallScheduleEntry, CallStatus
from reapp.models.client import Client
from reapp.models.property import Property
from reapp.services import agent_config_service
from revoice.call import greeting_text
from revoice.jev_profile import REAL_ESTATE
from revoice.reply_filter import ListingFocusFilter
from revoice.settings_apply import from_config, service_settings, slot_overrides
from revoice.tools import RealEstateTools
from voicebot.bn.playground import textsplit
from voicebot.bn.runs import load_entries
from voicebot.config import Settings
from voicebot.conversation import Conversation
from voicebot.jev.small_models import SmallModels
from voicebot.jev.turn_assist import CallAssist
from voicebot.llm.base import GenerationParams
from voicebot.llm.llamacpp_backend import LlamaCppBackend
from voicebot.speech_filter import filter_stream
from voicebot.tool_loop import ToolTurn
from voicebot.web import CATALOG

from bench.ollama_backend import OllamaBackend
from bench.scenarios import BOOKED_CLAIM, SCENARIOS, Scenario

BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
# English the prompt itself asks for (the office address), never a leak.
ALLOWED_LATIN = re.compile(r"House 12, Road 7, Gulshan 1, Dhaka 1212|Horizon Realty|Confirm|Sonia", re.I)
LEAKS = re.compile(r"search_apartments|search_offers|update_booking|book_appointment|end_call|confirm_interest|"
                   r"schedule_followup|\[show|#\d|listing_number|tool_", re.I)
BANNED = re.compile(r"বাংলাদেশি|মেলেনি|মেলে না|চাইবেন|তথ্য অনুযায়ী|উক্ত|৳|জানা নেই|নিশ্চিত করে বলতে পার")
SYMBOLS = re.compile(r"[*_#`|{}<>]|—|–|\n\s*[-•\d]+[.)]? ")
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(text: str) -> set[float]:
    out = set()
    for m in NUM.findall(text.translate(BN)):
        try:
            out.add(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def grounded(reply: str, evidence: str) -> list[float]:
    """Numbers of the reply (>= 13) found nowhere in what the LLM was given. Amounts match in taka, lakh and crore."""
    have = numbers(evidence)
    have |= {n / 1e5 for n in have} | {n / 1e7 for n in have} | {float(int(n / 1e7)) for n in have if n >= 1e7}
    have |= {round((n % 1e7) / 1e5, 2) for n in have if n >= 1e7} | {n * 1e5 for n in have if n < 1000}
    have |= {n % 100 for n in have if 100 < n < 1000} | {n * 1000 for n in have if n < 1000}
    reply = re.sub(r"\d{1,2}\s*(?:শে|ই)?\s*(?=জানুয়ারি|জানুয়ারি|ডিসেম্বর)", "", reply.translate(BN))   # a day of the month
    return sorted(n for n in numbers(reply) if n >= 13 and not any(abs(n - h) < 0.011 for h in have))


def lint(reply: str, evidence: str, booked: bool) -> list[str]:
    out = []
    if not reply.strip():
        return ["EMPTY reply"]
    latin = re.findall(r"[A-Za-z]{2,}", ALLOWED_LATIN.sub("", reply))
    if latin:
        out.append(f"latin: {' '.join(latin[:6])}")
    if any("\N{DEVANAGARI SIGN INVERTED CANDRABINDU}" <= c <= "\N{DEVANAGARI LETTER BBA}" and c not in "।॥" for c in reply):
        out.append("Devanagari letters")
    if m := LEAKS.search(reply):
        out.append(f"leak: {m.group()}")
    if m := BANNED.search(reply):
        out.append(f"banned phrase: {m.group()}")
    if m := SYMBOLS.search(reply):
        out.append(f"symbol: {m.group()!r}")
    if bad := grounded(reply, evidence):
        out.append(f"ungrounded number: {bad}")
    if re.search(BOOKED_CLAIM, reply) and not booked:
        out.append("claims a booking that was not made")
    if len(reply) > 420:
        out.append(f"long reply ({len(reply)} chars)")
    return out


class Recorder:
    def add(self, *a, **k) -> None:
        pass


def setup_call(s: Scenario):
    """The ticket fields for the scenario's call; an outbound one gets its own lead (and viewing) rows."""
    if s.channel == "inbound":
        return None
    db = SessionLocal()
    try:
        client = Client(**(s.client or {"full_name": "টেস্ট"}), lead_source="bench")
        db.add(client)
        db.flush()
        if s.viewing_in_days:
            when = (datetime.now(agency_tz()) + timedelta(days=s.viewing_in_days)).replace(hour=10, minute=0, second=0,
                                                                                          microsecond=0)
            prop = db.query(Property).filter(Property.neighborhood == "Banani").first()
            db.add(Booking(client_id=client.id, property_id=prop.id, channel=BookingChannel.dashboard,
                           proposed_datetime=when))
        entry = CallScheduleEntry(client_id=client.id, scheduled_at=datetime.now(timezone.utc),
                                  status=CallStatus.in_progress)
        db.add(entry)
        db.commit()
        return entry.id
    finally:
        db.close()


def outcome(s: Scenario, userdata, schedule_id, started) -> SimpleNamespace:
    db = SessionLocal()
    try:
        ctx = SimpleNamespace(bookings=[], outcome=None, viewing_when=None, userdata=userdata)
        client_id = userdata.client_id
        if client_id is not None:
            rows = (db.query(Booking).filter(Booking.client_id == client_id, Booking.created_at >= started)
                    .order_by(Booking.created_at).all())
            client = db.get(Client, client_id)
            for b in rows:
                prop = db.get(Property, b.property_id) if b.property_id else None
                local = b.proposed_datetime.astimezone(agency_tz()).isoformat()
                if b.channel == BookingChannel.dashboard:
                    ctx.viewing_when = local
                    continue
                ctx.bookings.append({"when": local, "title": prop.title if prop else None, "area": prop.neighborhood if prop else None, "name": client.full_name,
                                     "phone": client.phone})
        if schedule_id is not None:
            entry = db.get(CallScheduleEntry, schedule_id)
            ctx.outcome = f"{entry.outcome} [{entry.status.value}]"
        return ctx
    finally:
        db.close()


def check_turn(t, calls: list[dict], reply: str) -> list[str]:
    out, names = [], [c["name"] for c in calls]
    if t.tool:
        wanted = (t.tool,) if isinstance(t.tool, str) else t.tool
        hits = [c for c in calls if c["name"] in wanted]
        if not hits:
            out.append(f"tool {'/'.join(wanted)} not called (called: {names or 'none'})")
        elif t.args is not None:
            ok = any(isinstance(c["arguments"], dict) and t.args(c["arguments"]) for c in hits)
            if not ok:
                out.append(f"wrong arguments: {[c['arguments'] for c in hits]}")
    if "*" in t.no and names:
        out.append(f"unneeded tools: {names}")
    out += [f"forbidden tool {n}" for n in t.no if n in names]
    out += [f"missing /{p}/" for p in t.must if not re.search(p, reply)]
    out += [f"must not say /{p}/" for p in t.never if re.search(p, reply)]
    return out


class Budget:
    """Stops the run before the next turn once max_usd is spent."""
    def __init__(self, max_usd: float | None) -> None:
        self.max_usd, self.spent, self._lock = max_usd, 0.0, threading.Lock()

    def add(self, usd: float) -> None:
        with self._lock:
            self.spent += usd

    def empty(self) -> bool:
        return self.max_usd is not None and self.spent >= self.max_usd


def run_scenario(s: Scenario, settings: Settings, make_backend, greeting: str, jev: SmallModels | None, budget: Budget) -> dict:
    started = datetime.now(timezone.utc) - timedelta(seconds=5)
    schedule_id = setup_call(s)
    userdata = resolve_call(s.channel, uuid.uuid4() if s.channel == "inbound" else None, schedule_id)
    events: list[dict] = []
    userdata.emit = events.append
    config = agent_config_service.load()
    specs = tools_for(userdata.channel, config, has_client=userdata.client is not None,
                      has_viewing=userdata.upcoming_viewing is not None)
    prompt = build_system_prompt(userdata, config, rag_tool_available=any(x.name == "search_knowledge_base" for x in specs))
    tools = RealEstateTools(userdata, specs, Recorder())
    conv = Conversation(prompt, settings.history_turns)
    conv.set_greeting(greeting if s.channel == "inbound" else greeting_text(userdata, config))
    backend = make_backend()
    backend.start()
    params = GenerationParams(settings.llm_temperature, settings.llm_top_p, settings.llm_max_tokens)
    evidence = [prompt, json.dumps(specs[0].schema)]
    rows = []
    helper = CallAssist(jev, REAL_ESTATE, tools.schemas()) if jev is not None else None
    for t in s.turns:
        if budget.empty():
            break
        evidence.append(t.say)
        note_customer(userdata, t.say)   # as the call does with each transcript
        tools.facts.add(t.say)
        booked_before = userdata.client_id is not None and s.channel == "inbound"
        marks: dict = {}
        parts: list[str] = []

        def say(line: str) -> bool:
            if parts:
                return False
            marks.setdefault("line", time.perf_counter() - t0)
            return True
        messages = conv.messages(t.say)
        t0 = time.perf_counter()
        assist = helper(messages, say) if helper is not None else None
        turn = ToolTurn(backend, tools, tools.schemas(), on_tools=assist.tools if assist else None,
                        first_plan=assist.plan if assist else None)
        flt = ListingFocusFilter(userdata, tools)
        error = None

        def filtered():
            for chunk in turn.stream(messages, params, threading.Event()):
                marks.setdefault("ttft", time.perf_counter() - t0)
                if out := flt.feed(chunk):
                    yield out
            if tail := flt.finish():
                yield tail
        try:
            for chunk in filter_stream(filtered()):
                parts.append(chunk)
                if "sentence" not in marks and len(textsplit.split("".join(parts))) > 1:
                    marks["sentence"] = time.perf_counter() - t0
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        total = time.perf_counter() - t0
        reply = "".join(parts)
        if assist:
            assist.stop()
        note = assist.record() if assist else {}
        budget.add(sum(c.get("cost") or 0 for c in turn.llm_calls) + note.get("cost", 0))
        evidence += [json.dumps(c["result"], ensure_ascii=False) for c in turn.calls]
        evidence += [json.dumps(c["arguments"], ensure_ascii=False) for c in turn.calls]
        booked = any(c["name"] == "book_appointment" and "result" in c["result"] for c in turn.calls)
        reschedule = any(c["name"] == "reschedule_viewing" for c in turn.calls)
        calls = list(turn.calls)
        if userdata.ending and not any(c["name"] == "end_call" for c in calls):   # the reply filter hung up on a farewell
            calls.append({"name": "end_call", "arguments": {}})
        problems = check_turn(t, calls, reply)
        problems += lint(reply, "\n".join(evidence), booked or booked_before or reschedule or bool(userdata.upcoming_viewing))
        if error:
            problems.append(f"ERROR {error}")
        rows.append({"say": t.say, "reply": reply, "tools": [{"name": c["name"], "arguments": c["arguments"], "ms": c["ms"],
                                                              "error": c["result"].get("error"),
                                                              "planned": bool(c.get("planned"))} for c in turn.calls],
                     "line": marks.get("line"), "jev": note, "llm_ms": [c.get("ms") for c in turn.llm_calls],
                     "ttft": marks.get("ttft"), "sentence": marks.get("sentence", total), "total": total,
                     "finish": backend.last_finish_reason, "problems": problems})
        conv.add_exchange(t.say, reply, steps=turn.steps)
        note_reply(userdata, reply)
        if userdata.ending:
            break
    problems = [] if s.final is None else s.final(outcome(s, userdata, schedule_id, started))
    if len(rows) < (s.may_end or len(s.turns)):
        problems.append(f"call ended after turn {len(rows)} of {len(s.turns)}")
    backend.close()
    return {"scenario": s.name, "turns": rows, "final_problems": problems}


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))] if values else 0.0


def summary(results: list[dict]) -> dict:
    turns = [t for r in results for t in r["turns"]]
    fail = [t for t in turns if t["problems"]]
    with_tool = [t["sentence"] for t in turns if t["tools"]]
    no_tool = [t["sentence"] for t in turns if not t["tools"]]
    return {"conversations": len(results), "turns": len(turns), "turns_ok": len(turns) - len(fail),
            "turn_pass": round(1 - len(fail) / max(1, len(turns)), 3),
            "conv_goal_pass": sum(not r["final_problems"] for r in results),
            "first_sentence_p50": round(statistics.median([t["sentence"] for t in turns]), 2),
            "first_sentence_p90": round(pct([t["sentence"] for t in turns], 0.9), 2),
            "early_lookups": sum(c["planned"] for t in turns for c in t["tools"]),
            "quick_lines": sum(len(t["jev"].get("lines") or []) for t in turns),
            "line_p50": round(statistics.median(lines), 2) if (lines := [t["line"] for t in turns if t["line"]]) else None,
            "tool_turn_p50": round(statistics.median(with_tool), 2) if with_tool else None,
            "plain_turn_p50": round(statistics.median(no_tool), 2) if no_tool else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", help="a catalog slug or run id (cloud models cost OpenRouter credits)")
    ap.add_argument("--ollama", help="a local Ollama model instead of --llm, e.g. gemma4:26b: no credits used")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--set", action="append", default=[], help="Settings field override, e.g. openrouter_provider_sort=latency")
    ap.add_argument("--jev", action="store_true", help="with the Jev pipeline (voicebot.jev)")
    ap.add_argument("--max-usd", type=float, help="stop before the next turn once this much is spent")
    ap.add_argument("--greeting", default="আসসালামু আলাইকুম! আমি সোনিয়া, হরাইজন রিয়েলটি থেকে বলছি। আপনি কেমন ফ্ল্যাট বা বাড়ি খুঁজছেন?")
    args = ap.parse_args()
    if bool(args.llm) == bool(args.ollama):
        ap.error("give either --llm or --ollama")
    if args.ollama and args.jev:
        ap.error("--jev uses cloud models: not with --ollama")
    from sqlalchemy import text
    with SessionLocal() as db:
        name = db.execute(text("select current_database()")).scalar()
        assert name != "realestate", "refusing to run on the live database: set DATABASE_URL to a test copy"
    env = service_settings(Settings.load())   # as the service runs: its history length too
    overrides = slot_overrides(from_config(agent_config_service.load(), env))
    if args.llm:
        overrides["llm_model"] = args.llm
    for item in args.set:
        k, v = item.split("=", 1)
        kind = type(getattr(env, k))
        overrides[k] = v.lower() in ("1", "true", "on") if kind is bool else kind(v)
    settings = dataclasses.replace(env, **overrides)
    if args.ollama:
        def make_backend():
            return OllamaBackend(settings, args.ollama, args.ollama_url)
    else:
        entry = next(e for e in load_entries(CATALOG, settings.voice_runs_root) if e.slug == args.llm)

        def make_backend():
            return LlamaCppBackend(settings, entry)
    only = {x for x in args.only.split(",") if x}
    todo = [s for s in SCENARIOS if not only or s.name in only]
    config = agent_config_service.load()
    jev, budget = SmallModels(config.api_key) if args.jev else None, Budget(args.max_usd)
    results = []
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for _ in range(args.repeat):   # one round after the other: a scenario's repeats book under the same phone number
            with SessionLocal() as db:   # the same viewing isn't booked twice, so an earlier run's bookings go first
                db.execute(text("update bookings set status = 'cancelled' where channel <> 'dashboard'"))
                db.commit()
            results += pool.map(lambda s: run_scenario(s, settings, make_backend, args.greeting, jev, budget), todo)
            time.sleep(6)              # outcome() counts bookings from 5 s before a conversation's start
    out = {"llm": args.llm or args.ollama, "overrides": args.set, "jev": args.jev, "usd": round(budget.spent, 5), "summary": summary(results), "results": results}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({**out["summary"], "usd": out["usd"]}))


if __name__ == "__main__":
    main()
