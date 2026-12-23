"""What the customer's message needs next, read by Jev, and the arguments of a lookup it may start with. What there is to
choose from is the agent's Profile.

A wrong or missing decision may cost time, never the answer: the main LLM works on the same turn from the same moment and
keeps every tool. Only lookups are ever started from here; what changes something is the main LLM's alone."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from voicebot.jev.small_models import Answer, SmallModels, Spend, json_object

JEV_MODEL = "typesafe/jev-1.16"
SMALL_TALK, OTHER = "small_talk", "other"
LOOKUP_MIN_P = 0.7    # a lookup is started before the main LLM asked for it
SEVERAL_MAX_P = 0.5   # above: more than one request, the main LLM plans
LINE_MIN_P = 0.7      # a line is said before the main LLM has picked a tool; without a tool it would only delay the answer
STEP_LINE_MIN_P = 0.95   # the same before a step that is not a lookup: a question about booking needs no tool

_HISTORY = 6
_LAST_RESULT_CHARS = 1500
_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": list}
_PHONE = re.compile(r"\+?[0-9০-৯](?:[ -]?[0-9০-৯]){9,}")


def hide_phones(text: str) -> str:
    return _PHONE.sub("<phone number>", text)


@dataclass(frozen=True)
class Profile:
    """One agent's part of the small models' prompts."""
    role: str                                     # "real-estate agent"
    lookups: dict[str, str]                       # tool -> when it is needed; read-only, may be started early
    steps: dict[str, tuple[tuple[str, ...], str]]   # other step -> (its tools, when): a line is said, nothing is started
    small_talk: str                               # when nothing has to be looked up
    several: str                                  # what counts as two requests
    argument_rules: str                           # how a lookup's arguments are written
    line_rules: str                               # what a quick line sounds like
    names: dict[str, tuple[str, ...]] = field(default_factory=dict)   # places -> spellings; a line names only said ones
    mask: Callable[[str], str] = hide_phones      # hides personal data from the small models

    def step(self, tool: str) -> str | None:
        """The tool in Jev's words; None for one that needs no line (ending the call)."""
        return tool if tool in self.lookups else next((s for s, (tools, _) in self.steps.items() if tool in tools), None)

    def sure_lookup(self, d: "Decision") -> str | None:
        return d.next if d.next in self.lookups and d.p >= LOOKUP_MIN_P and d.several < SEVERAL_MAX_P else None

    def wants_line(self, d: "Decision") -> bool:
        """Whether a line may be said before the main LLM has picked a tool; once it has, one may be said anyway."""
        return d.next in self.lookups and d.p >= LINE_MIN_P or d.next in self.steps and d.p >= STEP_LINE_MIN_P


@dataclass(frozen=True)
class Decision:
    next: str
    p: float
    several: float


def turn_state(messages: list[dict], mask: Callable[[str], str] = hide_phones) -> dict:
    """What the small models read, from the messages the main LLM gets (the last one is the customer's)."""
    said = [m for m in messages if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()]
    text = [mask(m["content"]) for m in said]
    who = ["customer" if m["role"] == "user" else "agent" for m in said]
    state = {"latest_message": text[-1] if said else "",
             "conversation": [{w: t} for w, t in zip(who, text)][:-1][-_HISTORY:]}
    for m in reversed(messages):
        if m.get("role") == "tool" and "last_lookup" not in state:
            state["last_lookup"] = mask((m.get("content") or "")[:_LAST_RESULT_CHARS])
        if m.get("tool_calls"):
            state["last_tools"] = [{c["function"]["name"]: mask(c["function"]["arguments"])} for c in m["tool_calls"]]
            break
    return state


def questions(profile: Profile, tools: list[str]) -> dict[str, dict]:
    criteria = {name: when for name, when in profile.lookups.items() if name in tools}
    criteria |= {step: when for step, (names, when) in profile.steps.items() if set(names) & set(tools)}
    return {
        "next": {"type": "choice",
                 "instructions": f"What does the {profile.role} have to do next to answer latest_message, read with the "
                                 "conversation? Messages are Bangla, Bangla in Latin letters, or English, from speech "
                                 "recognition with mistakes.",
                 "criteria": {**criteria, SMALL_TALK: profile.small_talk, OTHER: "Anything else, or unclear."}},
        "several": {"type": "noul", "instructions": "Does latest_message ask for more than one separate thing?",
                    "criteria": {"true": profile.several, "false": "One request, however many details it has."}},
    }


def decide(models: SmallModels, profile: Profile, state: dict, tools: list[str], *, model: str = JEV_MODEL,
           timeout: float = 1.5, spend: Spend | None = None) -> Decision:
    answers: dict[str, Answer] = models.decide(model, state, questions(profile, tools), timeout, spend)
    return Decision(answers["next"].choice or OTHER, answers["next"].p, answers["several"].p)


def write_arguments(models: SmallModels, profile: Profile, state: dict, schemas: list[dict], *, model: str,
                    timeout: float = 1.5, spend: Spend | None = None) -> dict:
    """{tool: arguments} for the lookups among schemas, unchecked (valid_arguments)."""
    tools = [s["function"] for s in schemas if s["function"]["name"] in profile.lookups]
    system = profile.argument_rules + json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
    return json_object(models.chat(model, system, json.dumps(state, ensure_ascii=False), max_tokens=200, timeout=timeout,
                                   as_json=True, spend=spend))


def valid_arguments(args, schema: dict) -> dict | None:
    """args without its empty values when they fit the tool's schema, else None. A search with no arguments is None too:
    the main LLM decides whether to ask first."""
    if not isinstance(args, dict):
        return None
    parameters = schema["function"]["parameters"]
    args = {k: v for k, v in args.items() if v not in (None, "", [])}
    if not args or set(parameters.get("required") or []) - set(args):
        return None
    for name, value in args.items():
        spec = parameters["properties"].get(name)
        if spec is None or not isinstance(value, _TYPES[spec["type"]]):
            return None
        if isinstance(value, bool) and spec["type"] != "boolean":
            return None
        if spec.get("enum") and value not in spec["enum"]:
            return None
        if spec["type"] == "array" and not all(isinstance(v, str) for v in value):
            return None
    return args
