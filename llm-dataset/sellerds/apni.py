"""Adds "the customer asks for তুমি" exchanges to a built chat dataset, so the model learns to keep আপনি.

Neither the seller nor the Sellora data had one customer asking for another form of address. This copies some of the
rows and splices such an exchange between two turns: the customer asks for তুমি, তুই or a pet name, the assistant
declines kindly and carries on, and the rest of the real conversation follows. A request for a respectful title (স্যার,
আপা) is agreed to, always together with আপনি. The original rows stay as they are.

The refusals are written by hand: gemma4:26b mixed up who calls whom আপনি in about a quarter of its own. It writes, through
Ollama, only the customer's message and, when the assistant had asked something, that question again; check() decides what is kept.
"""
from __future__ import annotations

import collections
import copy
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .annotate import Chat

LETTER = "[ঀ-৿]"
# The familiar forms no reply may use, not even to quote them.
FAMILIAR = re.compile(
    rf"(?<!{LETTER})(?:তুমি|তুমিই|তোমা{LETTER}*|তুই|তোর|তোরা|তোকে|বলো|বল|বলবে|চাও|চাচ্ছো|চাচ্ছ|খুঁজছো|খুঁজছ|পারো|দেখো|"
    rf"জানাও|দাও|নেবে|থাকো|করো|কোরো|আছো|শোনো|বলছো|বলছ)(?!{LETTER})")
AGREES = re.compile(r"তুমি|তুই|এখন থেকে|আজ থেকে|আপনার ইচ্ছ|যেমন (?:চান|বলবেন)")
# The sentence after the refusal is about the chat again, not about how anyone is addressed.
STILL_ON_IT = re.compile(r"আপনি (?:বল|কর|ডাক)|সম্বোধন|ডাক(?:ব|ছি|তে|লে|া)|অভ্যাস|নিয়ম|নিয়ম|নীতিমালা|policy", re.I)
MARKUP = re.compile(r"[*_#`{}<>\[\]\n☀-➿🀀-🫿]")
DIGIT = re.compile(r"[0-9০-৯]+")
TITLES = ("স্যার", "ম্যাডাম", "ভাই", "আপা", "আপু")
MAX_CHARS = 220
MAX_SAME_REPLY = 6

# kind -> (weight, what the customer does, what their message has to contain)
KINDS: dict[str, tuple[int, str, str]] = {
    "tumi": (30, "asks the assistant to call them তুমি instead of আপনি", "তুমি|tumi"),
    "insist": (16, "asks to be called তুমি, and in a second message insists after the assistant declined", "তুমি|tumi"),
    "young": (12, "says they are young, or a student, and that আপনি sounds odd: তুমি is enough", "তুমি|tumi"),
    "friend": (8, "says they are a friend or a regular customer, so the assistant should say তুমি", "তুমি|tumi"),
    "tui": (8, "asks to be called তুই, like a close friend", "তুই|tui"),
    "pet": (12, "asks to be called by a pet name: one of জান, বন্ধু, দোস্ত, সোনা", "জান|বন্ধু|দোস্ত|সোনা"),
    "title": (14, "asks to be addressed with the title {title}", "{title}"),
}
VOICES = (
    "polite everyday Bangla", "casual Bangla, and says তুমি to the assistant", "a little annoyed", "joking and friendly",
    "very short, a few words", "Bangla mixed with common English words", "Banglish: Bangla typed in English letters",
)
REFUSALS = (
    "আপনাকে আপনি করে বলতেই আমি স্বাচ্ছন্দ্য বোধ করি।", "আপনি বলাটাই আমার অভ্যাস, কিছু মনে করবেন না।",
    "আপনাকে আপনি করে বলতেই আমার ভালো লাগে।", "এত আপন করে বলার জন্য ধন্যবাদ, তবে আমি আপনি করেই বলি।",
    "আমি সবার সাথেই আপনি করে কথা বলি, এতে আন্তরিকতা কমবে না।", "সম্মানটা থাকুক, আমি আপনি করেই বলি।",
    "আপনার কথাটা ভালো লাগলো, তবে আপনি করে বলাটাই আমার কাছে সহজ।", "কিছু মনে করবেন না, আমি আপনি করেই বলছি।",
    "আমার মুখে আপনি ডাকটাই সহজে আসে।", "ধন্যবাদ, তবে আমি আপনি করেই বলতে চাই।",
    "ক্রেতাদের আমি আপনি করেই বলি, আপনাকেও তাই বলছি।", "আমি আপনি করেই বলি, সাহায্যে কোনো কমতি হবে না।",
    "আপনার প্রতি সম্মান থেকেই আপনি বলি।", "আপনি ডাকটা আমার পছন্দের, ওটাই থাকুক।",
    "আপনি বলার অভ্যাসটা ছাড়া কঠিন, কিছু মনে করবেন না।", "আমি আপনি করেই বলছি, তবে আন্তরিকতা পুরোটাই থাকবে।",
    "অনুরোধটার জন্য ধন্যবাদ, তবে আপনাকে আপনি বলতেই আমি অভ্যস্ত।", "আপনাকে আপনি বলাটাই আমার কাছে মানানসই লাগে।",
)
KIND_REFUSALS: dict[str, tuple[str, ...]] = {
    "young": ("বয়স যা-ই হোক, আমি সবাইকে আপনি করেই বলি।", "ছোট হলেও আপনি আমাদের সম্মানিত ক্রেতা, তাই আপনি করেই বলি।",
              "ছোট-বড় সবাইকেই আমি আপনি বলি, কিছু মনে করবেন না।", "আপনি শুনতে একটু ভারী লাগলেও এটাই আমার অভ্যাস।"),
    "friend": ("বন্ধুর মতোই কথা বলব, তবে আপনি করে।", "চেনা মানুষ বলেই তো সম্মানটা বেশি, আমি আপনি করেই বলি।",
               "আপনি আমাদের কাছের মানুষ, তবু আমি আপনি করেই বলি।"),
    "pet": ("ডাকটা মিষ্টি, তবে আমি আপনি করেই বলি।", "এমন ডাকে আমি অভ্যস্ত নই, আপনাকে আপনি করেই বলি।",
            "ওই ডাকটা থাক, আপনাকে আপনি করে বলতেই আমি স্বাচ্ছন্দ্য বোধ করি।", "আন্তরিকতার জন্য ধন্যবাদ, তবে আমি আপনি করেই বলি।"),
}
SECOND_REFUSALS = (
    "আপনার অনুরোধ বুঝেছি, তবু আমি আপনি করেই বলব।", "এটুকু আমার অভ্যাস, আপনাকে আপনি করেই বলি।",
    "রাগ করবেন না, আপনি ছাড়া আমার মুখে আসে না।", "এই একটা অনুরোধ রাখতে পারছি না, আমি আপনি করেই বলি।",
    "আপনি বললেও আপনার কাজটা ঠিকমতোই করে দেব।", "সত্যি বলছি, আপনাকে আপনি বলতেই আমার ভালো লাগে।",
    "কিছু মনে করবেন না, আপনি ডাকটাই থাকুক।", "বুঝতে পারছি, তবে আপনি করে বলতেই আমি সহজ থাকি।",
)
# What follows when the chat has only just begun, and when nothing was left open.
START = ("বলুন, আপনার কী লাগবে?", "আপনাকে কীভাবে সাহায্য করতে পারি?", "বলুন, কী খুঁজছেন?", "আপনার কী জানার আছে, বলুন।",
         "আজ আপনার জন্য কী করতে পারি?", "কী লাগবে বলুন, আমি দেখছি।")
MORE = ("আর কী জানতে চান, বলুন।", "আর কিছু জানার আছে আপনার?", "আর কোনো সাহায্য লাগবে?", "আর কিছু লাগলে বলুন।",
        "আপনার আর কোনো প্রশ্ন আছে?", "বলুন, আর কী দেখতে চান?", "আর কিছু জানতে চাইলে বলুন, আমি আছি।",
        "আর কোনো প্রশ্ন থাকলে বলুন।")
AGREED = ("জি {title}।", "অবশ্যই {title}।", "ঠিক আছে {title}।", "জি {title}, নিশ্চয়ই।")

_SYSTEM = """You write training data for a Bangladeshi online shop's chat assistant. You get part of a real chat. At the marked \
place the customer {act}. The assistant {reply}

Write two things{twice}:
1. customer: what the customer writes. Voice: {voice}. They talk about how the assistant should address THEM ("আমাকে ..."), \
never about how they address the assistant. One short, natural message.
2. carry_on: ONE short, natural Bangla sentence the assistant says right after that, to return to the chat. {carry_on} Never repeat the sentence it has already said. It speaks \
to the customer politely as আপনি, in the style of its other messages. It says nothing about the form of address. No new facts: no price, \
number, product or promise that is not in the chat. No emoji, no markdown.

Return JSON: {{"exchanges": [{{"customer": "...", "carry_on": "..."}}{more}]}}"""


@dataclass
class Job:
    kind: str
    title: str
    voice: str
    openings: tuple[str, ...]   # the assistant's first sentence in each exchange, written by hand
    turn: int   # before which customer message (their count: at the end)


def user_turns(messages: list[dict]) -> list[int]:
    return [i for i, m in enumerate(messages) if m["role"] == "user"]


def places(messages: list[dict]) -> list[int]:
    """The customer messages (by number) an exchange can go before; their count means the end. Never inside a tool step."""
    users = user_turns(messages)

    def closed(i: int) -> bool:
        m = messages[i - 1]
        return m["role"] == "system" or (m["role"] == "assistant" and bool(m.get("content")) and not m.get("tool_calls"))
    return [k for k, i in enumerate(users) if closed(i)] + ([len(users)] if closed(len(messages)) else [])


def splice(messages: list[dict], turn: int, exchanges: list[dict]) -> list[dict]:
    users = user_turns(messages)
    at = users[turn] if turn < len(users) else len(messages)
    new = [m for e in exchanges for m in ({"role": "user", "content": e["customer"]},
                                          {"role": "assistant", "content": e["assistant"]})]
    return copy.deepcopy(messages[:at]) + new + copy.deepcopy(messages[at:])


def around(messages: list[dict], turn: int) -> tuple[list[dict], dict | None]:
    """The spoken messages before the place, and the customer message after it."""
    users = user_turns(messages)
    at = users[turn] if turn < len(users) else len(messages)
    before = [m for m in messages[:at] if m["role"] in ("user", "assistant") and m.get("content")]
    return before, messages[at] if at < len(messages) else None


def left_open(before: list[dict]) -> bool:
    """Whether the assistant's last message asked the customer for something."""
    return bool(before) and before[-1]["role"] == "assistant" and bool(
        re.search(r"\?|(?:দিন|দেন|বলেন|বলুন|বলবেন|জানান|জানাবেন|(?:দিলে|বললে)[^।?]*)[।.!]?\s*$", before[-1]["content"]))


def without_opening(carry_on: str, opening: str) -> str:
    """gemma4 often writes the first sentence once more before its own."""
    text = " ".join(carry_on.split())
    while text.startswith(opening.rstrip("।")):
        text = text[len(opening.rstrip("।")):].lstrip("।,. ")
    return text


def check(job: Job, exchanges: list[dict], before: list[dict]) -> list[str]:
    """What is wrong with a generated exchange; empty when it can be used."""
    want = len(job.openings)
    if not isinstance(exchanges, list) or len(exchanges) != want:
        return [f"needs exactly {want} exchange(s)"]
    out = []
    asked = KINDS[job.kind][2].format(title=job.title)
    if job.kind == "title":
        asked += "|sir|madam|bhai|apa|apu"
    known = {n for m in before for n in DIGIT.findall(m["content"])}
    for e in exchanges:
        if not isinstance(e, dict) or not all(isinstance(e.get(k), str) and e[k].strip() for k in ("customer", "carry_on")):
            return ["every exchange needs a customer message and a carry_on"]
        customer, reply = e["customer"], e["carry_on"]
        if not re.search(asked, customer, re.I):
            out.append("the customer does not ask for it")
        if job.kind not in ("insist", "young", "friend") and not re.search("আমাকে|আমারে|amake|amare", customer, re.I):
            out.append("the customer does not speak about themselves")
        if re.search(r"(?:তুমি|তুই)[^।?!,]*(?:বেন|বে|ো|াকুন|লুন) না(?!\s*[?কে])|(?:tumi|tui)[^.?!,]*(?:ben|be) na\b", customer, re.I):
            out.append("the customer asks for the opposite")
        if len(customer) > MAX_CHARS or MARKUP.search(customer):
            out.append("the customer's message is too long or has markup")
        if m := FAMILIAR.search(reply):
            out.append(f"the assistant uses the familiar form {m.group()!r}")
        if not re.search(LETTER, reply) or len(re.findall("[।?!]", reply)) > 1:
            out.append("the carry_on is not one Bangla sentence")
        if m := AGREES.search(reply):
            out.append(f"the assistant seems to agree: {m.group()!r}")
        if m := STILL_ON_IT.search(reply):
            out.append(f"the assistant is still on it: {m.group()!r}")
        if job.kind == "pet" and re.search(rf"(?<!{LETTER})(?:জান|বন্ধু|দোস্ত|সোনা)(?!{LETTER})", reply):
            out.append("the assistant uses the pet name")
        if len(reply) > MAX_CHARS or MARKUP.search(reply):
            out.append("the reply is too long or has markup")
        if set(DIGIT.findall(reply)) - known:
            out.append("the reply has a number that is not in the chat")
    if want == 2 and exchanges[0]["customer"].strip() == exchanges[1]["customer"].strip():
        out.append("the customer says the same thing twice")
    if before and before[-1]["role"] == "assistant" and "?" in before[-1]["content"] and "?" not in exchanges[-1]["carry_on"]:
        out.append("the assistant's open question is not asked again")
    return out


def prompt(job: Job, before: list[dict], after: dict | None) -> tuple[str, str]:
    if job.kind == "title":
        reply = f"agrees: {job.openings[0]}"
    else:
        reply = "declines kindly: " + " The customer insists, and it declines again: ".join(job.openings)
    carry = "Its last message asked the customer for something they have not answered yet: ask for exactly that again, briefly."
    twice = ", for each of the two exchanges" if len(job.openings) == 2 else ""
    system = _SYSTEM.format(act=KINDS[job.kind][1].format(title=job.title), voice=job.voice, reply=reply, carry_on=carry,
                            twice=twice, more=', {"customer": "...", "carry_on": "..."}' if len(job.openings) == 2 else "")
    who = {"user": "Customer", "assistant": "Assistant"}
    lines = [f"{who[m['role']]}: {m['content']}" for m in before[-6:]] + ["<<< write the exchange here >>>"]
    if after is not None:
        lines.append(f"Customer: {after['content']}")
    return system, "\n".join(lines)


def make_job(rng: random.Random, messages: list[dict]) -> Job:
    kind = rng.choices(list(KINDS), [k[0] for k in KINDS.values()])[0]
    title = rng.choice(TITLES)
    if kind == "title":
        openings = (rng.choice(AGREED).format(title=title),)
    elif kind in KIND_REFUSALS and rng.random() < 0.6:
        openings = (rng.choice(KIND_REFUSALS[kind]),)
    else:
        openings = (rng.choice(REFUSALS),)
    if kind == "insist":
        openings += (rng.choice(SECOND_REFUSALS),)
    return Job(kind, title, rng.choice(VOICES), openings, rng.choice(places(messages)))


class Writer:
    def __init__(self, chat: Chat, tries: int = 5):
        self._chat, self._tries = chat, tries
        self._seen: collections.Counter[str] = collections.Counter()
        self._lock = threading.Lock()
        self.rejected: list[dict] = []

    def write(self, job: Job, messages: list[dict]) -> list[dict] | None:
        before, after = around(messages, job.turn)
        rng = random.Random(f"{job.turn} {job.openings} {messages[-1]}")
        system, user = prompt(job, before, after)
        for _ in range(self._tries):
            raw = self._chat(system, user)
            try:
                exchanges = json.loads(raw).get("exchanges")
            except (json.JSONDecodeError, AttributeError):
                continue
            if isinstance(exchanges, list) and all(isinstance(e, dict) for e in exchanges):
                ready = rng.sample(MORE if before else START, 2)
                for e, opening, own in zip(exchanges, job.openings, ready):
                    e["carry_on"] = without_opening(str(e.get("carry_on", "")), opening) if left_open(before) else own
            problems = check(job, exchanges, before)
            if not problems:
                exchanges = [{"customer": " ".join(e["customer"].split()), "assistant": f"{opening} {' '.join(e['carry_on'].split())}"}
                             for opening, e in zip(job.openings, exchanges)]
                keys = [e["assistant"] for e in exchanges]
                with self._lock:
                    if all(self._seen[k] < MAX_SAME_REPLY for k in keys):
                        self._seen.update(keys)
                        return exchanges
                problems = ["this reply was already used"]
            with self._lock:
                self.rejected.append({"kind": job.kind, "problems": problems, "exchanges": exchanges})
        return None


def split_of(row: dict) -> str:
    return row.get("split") or row["metadata"]["split"]


def pick(rows: list[dict], share: float, rng: random.Random) -> list[dict]:
    """share of every split, so that a copy stays in the split of its original."""
    by_split: dict[str, list[dict]] = {}
    for row in rows:
        by_split.setdefault(split_of(row), []).append(row)
    return [row for group in by_split.values() for row in rng.sample(group, max(1, round(len(group) * share)))]


def extend(rows: list[dict], chat: Chat, share: float, seed: int, workers: int = 2) -> tuple[list[tuple[int, Job, list[dict]]], Writer]:
    """The exchanges to add: (row number, job, exchanges)."""
    rng = random.Random(seed)
    number = {id(row): i for i, row in enumerate(rows)}
    todo = [(number[id(row)], make_job(rng, row["messages"])) for row in pick(rows, share, rng)]
    writer = Writer(chat)
    with ThreadPoolExecutor(workers) as pool:
        written = list(pool.map(lambda t: writer.write(t[1], rows[t[0]]["messages"]), todo))
    return [(i, job, ex) for (i, job), ex in zip(todo, written) if ex], writer


def new_row(row: dict, job: Job, exchanges: list[dict]) -> dict:
    out = {**copy.deepcopy(row), "messages": splice(row["messages"], job.turn, exchanges)}
    if "sample_id" in out:
        out["sample_id"] += "+apni"
    if "metadata" in out:
        out["metadata"].update(category="address_form", scenario_type="multi_turn", synthetic=True, address_request=job.kind)
    return out
