"""The small models' part in one reply (VoiceSession.turn_assist): Jev, the lookup's arguments and the quick line start
together with the main LLM, and whatever is ready and sure first is used.

- A lookup Jev is sure of, with valid arguments, runs before the main LLM has asked for it (plan).
- The quick line is spoken when Jev expects a step that takes time, or when the main LLM runs one (tools), unless the
  answer has begun.
- say None (the quick replies are switched off): only the lookup; no line is written.
Every failure leaves the reply as it would be without this module."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from typing import Callable

from voicebot.jev import intent, quick_line
from voicebot.jev.intent import Profile
from voicebot.jev.small_models import DEFAULT_QUICK_MODEL, SmallModels, Spend

log = logging.getLogger(__name__)

MAX_LINES = 2       # a reply that needs another round of tools may say one more,
SECOND_LINE_AFTER_S = 3.0   # once the first is over and the line has gone quiet
REMEMBERED = 3      # lines the next one must not repeat


class TurnAssist:
    def __init__(self, call: "CallAssist", messages: list[dict], say: Callable[[str], bool] | None) -> None:
        self._call, self._say = call, say
        self._state = intent.turn_state(messages, call.profile.mask)
        self._began = time.monotonic()
        self._lock = threading.Lock()
        self._stopped = False
        self._spend = Spend()
        self._decision: intent.Decision | None = None
        self._decided = False
        self._args: dict | None = None
        self._args_done = False
        self._on_plan: list[Callable[[dict | None], None]] = []
        self._line: str | None = None      # written and safe, not said yet
        self._wanted = False               # a step with a line is coming, or has come
        self._lines = 0                    # said or being said
        self._line_at = 0.0                # when the last one started
        self._version = 0                  # a rewrite makes the line still being written worthless
        self._note: dict = {}
        self._run(self._decide)
        if call.lookups:
            self._run(self._write_arguments)
        else:
            self._args_done = True
        if say is not None:
            self._run(self._write_line, 0, None)

    # ---------- what the session asks ----------

    def plan(self, done: Callable[[dict | None], None]) -> None:
        """done(tool call) once a lookup is sure, or done(None) once it is known that none is."""
        with self._lock:
            self._on_plan.append(done)
        self._settle()

    def tools(self, calls: list[dict]) -> None:
        """The reply is about to run these tools ({"name", "arguments"})."""
        if self._say is None:
            return
        kinds = [k for k in (self._call.profile.step(c["name"]) for c in calls) if k]
        with self._lock:
            if not kinds:
                self._wanted, self._line = False, None
                self._version += 1
                return
            decided = self._decision
            expected = decided is None or decided.next in kinds   # else the line may be about something else
            rewrite = self._lines < MAX_LINES and (
                time.monotonic() - self._line_at > SECOND_LINE_AFTER_S if self._lines else not expected)
            self._wanted = True
            if rewrite:
                self._line = None
                self._version += 1
                version = self._version
        if rewrite:
            steps = [{c["name"]: self._call.profile.mask(str(c["arguments"]))} for c in calls]
            self._run(self._write_line, version, steps)
        else:
            self._speak()

    def stop(self) -> None:
        with self._lock:
            self._stopped, self._line = True, None

    def record(self) -> dict:
        """For the turn's log."""
        with self._lock:
            note, decision = dict(self._note), self._decision
        if decision is not None:
            note.update(next=decision.next, p=round(decision.p, 2), several=round(decision.several, 2))
        return {**note, "cost": round(self._spend.cost, 6)}

    # ---------- the small models ----------

    def _run(self, job: Callable, *args) -> None:
        def run() -> None:
            try:
                job(*args)
            except Exception as exc:   # late, refused, malformed: the main LLM answers without it
                log.info("%s: %s", job.__name__.strip("_"), exc or type(exc).__name__)
                with self._lock:
                    self._note.setdefault("failed", []).append(job.__name__.strip("_"))
            finally:
                if job == self._decide:
                    self._decided = True
                elif job == self._write_arguments:
                    self._args_done = True
                self._settle()
        threading.Thread(target=run, name="turn-assist", daemon=True).start()

    def _ms(self) -> int:
        return round((time.monotonic() - self._began) * 1000)

    def _decide(self) -> None:
        decision = intent.decide(self._call.models, self._call.profile, self._state, self._call.tools,
                                 spend=self._spend)
        with self._lock:
            self._decision, self._note["decide_ms"] = decision, self._ms()
            self._wanted = self._wanted or self._call.profile.wants_line(decision)
        self._speak()

    def _write_arguments(self) -> None:
        args = intent.write_arguments(self._call.models, self._call.profile, self._state, self._call.lookups,
                                      model=self._call.model, spend=self._spend)
        self._args, self._note["args_ms"] = args, self._ms()

    def _settle(self) -> None:
        """Answers plan() as soon as the answer is known: at once when Jev says no lookup."""
        with self._lock:
            lookup = self._call.profile.sure_lookup(self._decision) if self._decision is not None else None
            if not self._on_plan or not self._decided or (lookup and not self._args_done):
                return
            waiting, self._on_plan = self._on_plan, []
            call = None
            if lookup and self._args and not self._stopped:
                schema = next(s for s in self._call.lookups if s["function"]["name"] == lookup)
                args = intent.valid_arguments(self._args.get(lookup), schema)
                if args is not None:
                    call = {"id": None, "name": lookup, "arguments": json.dumps(args, ensure_ascii=False)}
        for done in waiting:
            done(call)

    # ---------- the quick line ----------

    def _write_line(self, version: int, steps: list[dict] | None) -> None:
        said = tuple(self._call.said)
        raw = quick_line.write_line(self._call.models, self._call.profile, self._state, model=self._call.model, said=said,
                                    steps=steps, spend=self._spend)
        heard = json.dumps({k: v for k, v in self._state.items() if k != "last_lookup"}, ensure_ascii=False)
        line = quick_line.safe_line(raw, heard, self._call.profile.names, said)
        with self._lock:
            self._note["line_ms"] = self._ms()
            if line is None:
                self._note["line_dropped"] = raw.strip()[:200]
            if version != self._version:
                return
            self._line = line
        self._speak()

    def _speak(self) -> None:
        """Says the line once it is both written and wanted."""
        with self._lock:
            if self._stopped or not self._wanted or self._line is None or self._lines >= MAX_LINES:
                return
            line, self._line = self._line, None
            self._lines += 1
            self._line_at = time.monotonic()
        if self._say(line):
            self._call.said.append(line)
            with self._lock:
                self._note.setdefault("lines", []).append(line)


class CallAssist:
    """session.turn_assist for one call. schemas: the tools the main LLM has."""

    def __init__(self, models: SmallModels, profile: Profile, schemas: list[dict], *,
                 model: str = DEFAULT_QUICK_MODEL) -> None:
        self.models, self.profile, self.model = models, profile, model
        self.tools = [s["function"]["name"] for s in schemas]
        self.lookups = [s for s in schemas if s["function"]["name"] in profile.lookups]
        self.said: deque[str] = deque(maxlen=REMEMBERED)
        threading.Thread(target=models.warm, name="turn-assist-warm", daemon=True).start()

    def __call__(self, messages: list[dict], say: Callable[[str], bool] | None) -> TurnAssist:
        return TurnAssist(self, messages, say)
