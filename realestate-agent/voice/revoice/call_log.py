"""The call log, written for people to read: where every second of each reply went. In the layout of
Sellora-Agent-Service's logs/.

<logs_dir>/turns/<channel>_<date>_<time>_<conversation id>.log
    One file per call (local time of its start; the id is the conversation's in the dashboard and the database). It
    opens with how to read it and the call's settings; then one block per reply (what was said, every step in the order
    it started, its timing, running averages), with what happens in between on lines of its own; a call summary at the
    end.
<logs_dir>/latency-<YYYY-MM-DD>.jsonl
    The same steps for scripts, one JSON object each, by UTC date. Holds nothing that was said.

Phone numbers and emails are masked (reapp.log_files). Names in free text can remain: VOICE_LOG_CUSTOMER_TEXT=off
leaves out the customer's words, the replies and the tools' arguments and results. Logging never fails a call.
"""

import functools
import json
import logging
import re
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from reapp.log_files import mask
from voicebot.turn_files import timeline

log = logging.getLogger("agent.timing")

_MAX_TEXT, _MAX_RESULT = 400, 160
_LABEL_WIDTH, _PART_WIDTH = 34, 15
_JSONL_NAME = re.compile(r"^latency-(\d{4}-\d{2}-\d{2})\.jsonl$")
_PRUNE_EVERY_S = 24 * 60 * 60

_LEGEND = """\
How to read this file
  One block per reply: what the agent did for one thing the customer said.
  Each line: clock time | seconds since the customer stopped talking | how long
  it took | the part | what happened. Lines are in the order the steps started,
  so steps running side by side overlap (the voice speaks while the AI model is
  still writing). Lines between the blocks are clock time | seconds since the
  call started | the part | what happened.

  Silence         the wait that makes sure the customer has finished
  Speech-to-text  the customer's voice into text
  Diarization     checking that it is the customer, not someone else nearby
  AI model        one request to the LLM; a reply that uses a tool takes two or more
  Tool            the agent looking something up or booking
  Intent          Jev, a small model, saying what the message needs; a sure search starts early
  Quick line      the short line the customer hears while the answer is worked out
  Text-to-speech  one sentence of the reply into voice, as the voice gets it
  Playback        the customer's browser playing the reply
  Barge-in        the customer spoke over the agent

  First sound     customer stops talking -> hears the agent (a quick line counts)
  Answer ready    customer stops talking -> the answer itself has audio
                  (only shown when a quick line played first)

  Costs are what OpenRouter reported. A reply the customer cut off, and the
  slower of two requests when the AI model was asked twice, report none.
"""

_PARTS = {"Silence": "Silence", "STT": "Speech-to-text", "Diarization": "Diarization", "RAG": "Knowledge",
          "Playback": "Playback", "Barge-in": "Barge-in", "Step": "Step"}
_ENDINGS = {"end_call": "the agent said goodbye and hung up", "disconnect": "the customer hung up or closed the page",
            "timeout": "nothing came from the browser any more", "start_timeout": "the call took too long to start"}


def _safe(method):
    """A logging failure must never reach the call."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        try:
            with self._lock:
                return method(self, *args, **kwargs)
        except Exception:
            log.exception("the call log could not be written")
    return run


def _one_line(text, limit: int = _MAX_TEXT) -> str:
    """Masked first, so the cut can't leave half a number unmasked."""
    text = " ".join(mask(str(text)).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _json(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _s(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.2f} s"


def _usd(value: float) -> str:
    return f"${value:.6f}" if 0 < value < 0.0001 else f"${value:.4f}"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _row(label: str, value: str) -> str:
    return f"    {(label + ' ').ljust(_LABEL_WIDTH, '.')} {value}"


def _clock(at: datetime) -> str:
    return at.strftime("%H:%M:%S.%f")[:-3]


def _usage(call: dict) -> str:
    bits = []
    if (tokens_in := call.get("prompt_tokens")) is not None:
        cached = call.get("cached_tokens") or 0
        share = f" ({100 * cached / tokens_in:.0f}% cached)" if cached and tokens_in else ""
        thought = f" ({call['reasoning_tokens']:,} reasoning)" if call.get("reasoning_tokens") else ""
        bits.append(f"{tokens_in:,} in{share} / {call.get('completion_tokens') or 0:,} out{thought}")
    if call.get("cost") is not None:
        bits.append(_usd(call["cost"]))
    return ", ".join(bits)


def _model(call: dict) -> str:
    return f"{call.get('model') or 'LLM'}" + (f" via {call['provider']}" if call.get("provider") else "")


@dataclass
class _Tally:
    """A running average, in milliseconds."""

    count: int = 0
    total: float = 0.0
    fastest: float = float("inf")
    slowest: float = 0.0

    def add(self, ms: float) -> None:
        self.count += 1
        self.total += ms
        self.fastest, self.slowest = min(self.fastest, ms), max(self.slowest, ms)

    def describe(self) -> str:
        if not self.count:
            return "n/a"
        return (f"{_s(self.total / self.count)} over {_count(self.count, 'turn')} "
                f"(fastest {self.fastest / 1000:.2f}, slowest {self.slowest / 1000:.2f})")


_shared_lock = threading.Lock()   # the averages below and the JSONL file are shared by the calls running at once
_all_turns = _Tally()
_by_kind: dict[str, _Tally] = {}


def _kind_of(record: dict) -> str:
    return {0: "no lookup", 1: "one lookup"}.get(len(record.get("tool_calls") or []), "several lookups")


def steps(record: dict, *, with_text: bool = True) -> list[dict]:
    """A turn record's steps: {name, part, at_ms, ms, details, metadata}, in the order they started."""
    marks, llm_calls = record.get("marks") or {}, record.get("llm_calls") or []
    rows = []
    for row in timeline(record):
        name = row["name"]
        if name.startswith(("tool.", "tts.")) or (llm_calls and name.startswith("llm.")):
            continue   # told in more detail below
        if name == "stt":
            row["details"] = f"final transcript, {record.get('stt_final') or 'STT'}"
            if record.get("stt_error"):
                row["details"] += f", ERROR {record['stt_error']}"
        elif name == "silence_wait":
            row["details"] = "making sure the customer has finished"
        elif name == "barge_in":
            row["details"] = "the customer spoke over the agent" + (
                f", voice cut after {_s(row['metadata'].get('cut_ms'))}" if row["metadata"].get("cut_ms") else "")
        rows.append({**row, "part": _PARTS.get(row["part"], row["part"])})

    for call in llm_calls:
        picks = [name for name in call.get("tools") or [] if name]
        bits = [f"asks for {', '.join(picks)}" if picks else "writes the reply", _model(call)]
        if call.get("first_text_ms") is not None:
            bits.append(f"first text after {_s(call['first_text_ms'])}")
        if call.get("asked_twice"):
            bits.append("slow, so asked twice")
        if call.get("error"):
            bits.append(f"FAILED {call['error']}")
        bits.append(_usage(call))
        rows.append({"name": "llm.call", "part": "AI model", "at_ms": call.get("at_ms"), "ms": call.get("ms"),
                     "details": ", ".join(b for b in bits if b),
                     "metadata": {k: v for k, v in call.items() if k not in ("at_ms", "ms") and v is not None}})

    for call in record.get("tool_calls") or []:
        result = call.get("result")
        failed = isinstance(result, dict) and "error" in result
        details = str(call.get("name"))
        if with_text:
            shown = result.get("error" if failed else "result", result) if isinstance(result, dict) else result
            details += f" {_one_line(_json(call.get('arguments')))} -> {_one_line(_json(shown), _MAX_RESULT)}"
        rows.append({"name": f"tool.{call.get('name')}", "part": "Tool", "at_ms": call.get("at_ms"), "ms": call.get("ms"),
                     "details": details + (" (REFUSED)" if failed else "") + (" (started early)" if call.get("planned") else ""),
                     "metadata": {"tool": call.get("name"), "failed": failed, "planned": bool(call.get("planned"))}})

    assist = record.get("assist") or {}
    if assist:
        if assist.get("next"):
            details = f"next step {assist['next']} ({assist['p']:.2f}), {_usd(assist.get('cost') or 0)} for the small models"
        else:
            details = "no answer"
        if assist.get("failed"):
            details += f", FAILED {', '.join(assist['failed'])}"
        if assist.get("line_dropped"):
            details += ", quick line not said" + (f': "{_one_line(assist["line_dropped"])}"' if with_text else "")
        rows.append({"name": "intent", "part": "Intent", "at_ms": assist.get("at_ms"), "ms": assist.get("decide_ms"),
                     "details": details, "metadata": {k: v for k, v in assist.items() if k not in ("lines", "line_dropped")}})
    if record.get("filler") and marks.get("tts_first_audio") is not None:
        said = " / ".join(assist.get("lines") or [])
        rows.append({"name": "filler", "part": "Quick line", "at_ms": marks["tts_first_audio"], "ms": None,
                     "details": f'"{_one_line(said)}"' if with_text and said else "starts", "metadata": {}})

    for i, sentence in enumerate(record.get("tts_sentences") or [], 1):
        details = f"sentence {i}, {sentence.get('audio_s')} s of voice"
        if with_text and sentence.get("text"):
            details += f': "{_one_line(sentence["text"])}"'
        if sentence.get("error"):
            details += f", ERROR {sentence['error']}"
        rows.append({"name": "tts.sentence", "part": "Text-to-speech", "at_ms": sentence.get("at_ms"),
                     "ms": sentence.get("synth_ms"), "details": details,
                     "metadata": {"sentence": i, "audio_s": sentence.get("audio_s"), "error": sentence.get("error"),
                                  "first_chunk_ms": sentence.get("first_chunk_ms")}})
    # Steps that start in the same millisecond read in the order one led to the other.
    order = ("Quick line", "Playback", "Tool")
    return sorted(rows, key=lambda r: (r["at_ms"] is None, r["at_ms"] or 0,
                                       order.index(r["part"]) if r["part"] in order else len(order)))


def answer_ready_ms(record: dict) -> int | None:
    """Customer stops talking -> the answer's own audio, for a turn where a quick line was heard first."""
    first = next(iter(record.get("tts_sentences") or []), {})
    if not record.get("filler") or first.get("at_ms") is None or first.get("first_chunk_ms") is None:
        return None
    return first["at_ms"] + first["first_chunk_ms"]


class CallLog:
    """One call's file. Its methods may be called from any thread, before start() (nothing is written) and after end()."""

    def __init__(self, logs_dir: Path, *, with_text: bool = True) -> None:
        self._dir, self._with_text = Path(logs_dir), with_text
        self._lock = threading.RLock()
        self._file = None
        self.path: Path | None = None
        self._began = time.monotonic()
        self._tags: dict = {}
        self._turns = 0
        self._averages, self._tools, self._counts = _Tally(), Counter(), Counter()
        self._cost, self._tokens_in, self._tokens_out = 0.0, 0, 0
        self._slowest: tuple[float, int] | None = None
        self._error_turn_open = False

    # ---------- writing ----------

    def _write(self, *lines: str) -> None:
        if self._file is not None:
            self._file.write("\n".join(lines) + "\n")

    def _event(self, part: str, text: str) -> None:
        self._write(f"  {_clock(datetime.now()):<12}  {f'+{time.monotonic() - self._began:.2f} s':>8}  "
                    f"{part:<{_PART_WIDTH}} {text}")

    def _said(self, text) -> str:
        return f'"{_one_line(text)}"' if self._with_text else "(text not logged)"

    # ---------- the call ----------

    @_safe
    def start(self, channel: str, conversation_id, settings: dict[str, object]) -> None:
        """Opens the call's file. settings: what the call runs on, by name; None values are left out."""
        key = str(conversation_id or uuid.uuid4())
        now = datetime.now()
        self._tags = {"channel": channel, "conversation_id": key}
        folder = self._dir / "turns"
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{channel}_{now:%Y-%m-%d_%H-%M-%S}_{key}.log"
        self._file = open(self.path, "a", encoding="utf-8", buffering=1)
        self._write(_LEGEND, f"Call {key}", f"  Started {now:%A %d %B %Y, %H:%M:%S}, {channel}")
        self._write(*(f"  {name}: {value}" for name, value in settings.items() if value not in (None, "")), "")
        log.info("call %s started (%s)", key, channel)

    @_safe
    def end(self, reason: str) -> None:
        if self._file is None:
            return
        rows = [("Ended", _ENDINGS.get(reason, reason)),
                ("Length", str(timedelta(seconds=round(time.monotonic() - self._began)))),
                ("Replies", str(self._turns)), ("First sound", self._averages.describe())]
        if self._slowest is not None:
            rows.append(("Slowest", f"turn {self._slowest[1]}, {_s(self._slowest[0])}"))
        rows.append(("Tools", ", ".join(f"{name} x{n}" for name, n in self._tools.most_common()) or "none"))
        for key, label in (("barge_in", "Interruptions"), ("ignored", "Other voices ignored"), ("error", "Errors")):
            if self._counts[key]:
                rows.append((label, str(self._counts[key])))
        rows.append(("AI model", f"{_count(self._counts['llm'], 'call')}, {self._tokens_in:,} in / {self._tokens_out:,} "
                                 f"out, {_usd(self._cost)}"))
        self._write("", "=== Call summary ".ljust(78, "="), *(_row(*row) for row in rows))
        log.info("call %s ended (%s): %s, first sound %s, %s", self._tags["conversation_id"], reason,
                 _count(self._turns, "turn"), self._averages.describe(), _usd(self._cost))
        self._file.close()
        self._file = None

    # ---------- what happens during it ----------

    @_safe
    def event(self, event: dict, *, greeting: bool = False) -> None:
        """One of the session's events, as it goes to the browser. greeting: this assistant_done ends the greeting."""
        kind = event.get("type")
        if self._file is None:
            return
        if kind == "user_transcript":
            if event.get("ignored"):
                self._counts["ignored"] += 1
                which = event.get("note") or f"speaker {event.get('speaker')}"
                self._event("Other voice", f"ignored ({which}): "
                                           f"{self._said(event.get('text'))}")
            else:
                self._event("Speech-to-text", f"heard {self._said(event.get('text'))}")
        elif kind == "assistant_done" and greeting:
            cut = ", interrupted" if event.get("interrupted") else ""
            self._event("Agent", f"greeting{cut}: {self._said(event.get('text'))}")
        elif kind == "assistant_done" and self._error_turn_open:
            self._error_turn_open = False
            self._event("Agent", f"said instead of a reply: {self._said(event.get('text'))}")
        elif kind == "barge_in":
            self._counts["barge_in"] += 1
            self._event("Barge-in", "the customer interrupted the agent")
        elif kind == "error":
            self._counts["error"] += 1
            self._error_turn_open = event.get("code") in ("llm_error", "tts_error")
            self._event("Error", f"{event.get('code')}: {_one_line(event.get('message'))}")
        elif kind == "shortlist":
            self._event("Screen", f"{_count(len(event.get('items') or []), 'listing card')} sent")
        elif kind == "listing_focus":
            self._event("Screen", "one listing opened")
        elif kind == "booking_form":
            self._event("Screen", "booking form updated")
        elif kind == "booking_form_result":
            fields = ", ".join(event.get("errors") or {})
            self._event("Screen", "booking form accepted" if event.get("ok") else f"booking form refused ({fields})")
        elif kind == "end_call":
            self._event("Agent", "is ending the call")

    @_safe
    def command(self, kind: str) -> None:
        """Something the customer did on the page."""
        if kind.startswith("booking_form_"):
            self._event("Screen", f"the customer pressed {kind.removeprefix('booking_form_')} on the booking form")

    @_safe
    def record(self, record: dict) -> None:
        """A record of the session's metrics_sink: a finished turn, or an event of the voice pipeline."""
        if self._file is None:
            return
        if "event" not in record:
            self._turn(record)
        elif record["event"] == "llm_warm":
            self._add_usage(record)
            took = f"in {_s(record.get('ms'))}" if "error" not in record else f"FAILED {record['error']}"
            self._event("AI model", ", ".join(b for b in (f"read the call's instructions ahead {took}", _model(record),
                                                          _usage(record)) if b))
        elif record["event"] == "barge_false_fire":
            self._event("Barge-in", "false alarm: a noise, not speech")

    def _add_usage(self, call: dict) -> None:
        self._counts["llm"] += 1
        self._cost += call.get("cost") or 0
        self._tokens_in += call.get("prompt_tokens") or 0
        self._tokens_out += call.get("completion_tokens") or 0

    def _turn(self, record: dict) -> None:
        self._turns += 1
        n, spans = self._turns, record.get("spans") or {}
        rows = steps(record, with_text=self._with_text)
        for call in record.get("llm_calls") or []:
            self._add_usage(call)
        self._cost += (record.get("assist") or {}).get("cost") or 0
        self._tools.update(c.get("name") for c in record.get("tool_calls") or [])
        heard_ms = spans.get("perceived_ms")
        if heard_ms is not None:
            self._averages.add(heard_ms)
            if self._slowest is None or heard_ms > self._slowest[0]:
                self._slowest = heard_ms, n
            with _shared_lock:
                _all_turns.add(heard_ms)
                _by_kind.setdefault(_kind_of(record), _Tally()).add(heard_ms)
        self._write(*self._block(record, rows, n), "")
        self._append_jsonl(record, rows, n)
        log.info("call %s turn %d: first sound %s, %s, %s", self._tags.get("conversation_id"), n, _s(heard_ms),
                 _count(len(record.get("llm_calls") or []), "AI call"), _count(len(record.get("tool_calls") or []), "tool"))

    def _block(self, record: dict, rows: list[dict], n: int) -> list[str]:
        origin = _origin(record)
        local = origin.astimezone() if origin is not None else None
        title = (f"=== Turn {n} | {self._tags.get('channel')} | {f'{local:%Y-%m-%d %H:%M:%S}' if local else '-'} "
                 f"| turn {record.get('turn_id', '?')} ")
        lines = ["", title.ljust(78, "=")]
        if self._with_text:
            if record.get("transcript"):
                lines.append(f"Customer: {self._said(record['transcript'])}")
            lines.append(f"Reply: {self._said(record.get('reply') or '')}")
            if record.get("heard") is not None:
                lines.append(f"Heard before the interruption: {self._said(record['heard'])}")
        lines += ["", f"  {'Clock':<12}  {'Offset':>8}  {'Took':>8}  {'Part':<{_PART_WIDTH}} Details"]
        for row in rows:
            at = row["at_ms"]
            clock = _clock(local + timedelta(milliseconds=at)) if local is not None and at is not None else "-"
            offset = "-" if at is None else f"{at / 1000:+.2f} s"
            took = "" if row["ms"] is None else _s(row["ms"])
            lines.append(f"  {clock:<12}  {offset:>8}  {took:>8}  {row['part']:<{_PART_WIDTH}} {row['details']}")
        return lines + ["", f"  Turn {n} timing", *(_row(*r) for r in self._timing(record)), *self._running()]

    def _timing(self, record: dict) -> list[tuple[str, str]]:
        spans = record.get("spans") or {}
        out = [(label, _s(spans[key])) for label, key in (("Silence wait", "silence_wait_ms"), ("Speech-to-text", "stt_ms"),
                                                          ("Diarization", "diar_wait_ms")) if spans.get(key) is not None]
        for label, noun, calls in (("AI model", "call", record.get("llm_calls") or []),
                                   ("Tools", "call", record.get("tool_calls") or [])):
            if calls:
                usage = _usage({k: sum(c.get(k) or 0 for c in calls) for k in
                                ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "cost")
                                if any(c.get(k) is not None for c in calls)})
                out.append((label, f"{_s(sum(c.get('ms') or 0 for c in calls))} in {_count(len(calls), noun)}"
                                   + (f" ({usage})" if usage else "")))
        if sentences := record.get("tts_sentences") or []:
            out.append(("Text-to-speech", f"{_s(sum(s.get('synth_ms') or 0 for s in sentences))} for "
                                          f"{_count(len(sentences), 'sentence')}, "
                                          f"{sum(float(s.get('audio_s') or 0) for s in sentences):.1f} s of voice"))
        out.append(("First sound", _s(spans.get("perceived_ms")) + (" (quick line)" if record.get("filler") else "")))
        if (ready := answer_ready_ms(record)) is not None:
            out.append(("Answer ready", _s(ready)))
        out.append(("Whole turn", _s(spans.get("total_ms"))))
        out.append(("Finish", "interrupted" if record.get("interrupted") else "completed"))
        return out

    def _running(self) -> list[str]:
        """The averages of the first sound."""
        rows = [_row("Average, this call", self._averages.describe())]
        with _shared_lock:
            if _all_turns.count:
                kinds = ", ".join(f"{kind} {t.total / t.count / 1000:.2f}" for kind, t in sorted(_by_kind.items()))
                rows.append(_row("Average, all since start", f"{_all_turns.describe()}; {kinds}"))
        return rows

    def _append_jsonl(self, record: dict, rows: list[dict], n: int) -> None:
        origin, spans = _origin(record), record.get("spans") or {}
        tags = {**self._tags, "turn": n, "turn_id": record.get("turn_id"), "source": record.get("source"),
                "stt_model": record.get("stt_final"), "llm_model": record.get("llm_model") or record.get("model_label"),
                "tts_model": record.get("tts_model"), "tool_calls": len(record.get("tool_calls") or []),
                "filler": bool(record.get("filler")),
                "finish_reason": "interrupted" if record.get("interrupted") else "completed"}
        totals = (("turn.first_sound", spans.get("perceived_ms")), ("turn.answer_ready", answer_ready_ms(record)),
                  ("turn.total", spans.get("total_ms")))
        rows = rows + [{"name": name, "at_ms": 0, "ms": ms, "metadata": {}} for name, ms in totals if ms is not None]
        lines = []
        for row in rows:
            start = origin + timedelta(milliseconds=row["at_ms"]) if origin is not None and row["at_ms"] is not None else None
            lines.append(json.dumps({"span_id": uuid.uuid4().hex[:12], "name": row["name"],
                                     "start_ts": start.isoformat() if start else None, "duration_ms": row["ms"],
                                     "metadata": row["metadata"], **tags}, ensure_ascii=False, default=str) + "\n")
        with _shared_lock, open(self._dir / f"latency-{datetime.now(timezone.utc):%Y-%m-%d}.jsonl", "a",
                                encoding="utf-8") as file:
            file.write("".join(lines))


def _origin(record: dict) -> datetime | None:
    """When the customer stopped talking (the turn's offsets count from it)."""
    try:
        return datetime.fromisoformat(str(record.get("origin_ts") or record.get("ts")))
    except ValueError:
        return None


# ---------- retention ----------


def prune(logs_dir: Path, days: int, *, now: datetime | None = None) -> int:
    """Removes the call logs not written to for days days and the JSONL files older than that; how many went. Only the
    files this module writes are touched."""
    cutoff, removed = (now or datetime.now(timezone.utc)) - timedelta(days=days), 0
    old = [p for p in (Path(logs_dir) / "turns").glob("*.log")
           if datetime.fromtimestamp(p.stat().st_mtime, timezone.utc) < cutoff]
    for path in Path(logs_dir).glob("latency-*.jsonl"):
        if (found := _JSONL_NAME.match(path.name)) and found.group(1) < f"{cutoff:%Y-%m-%d}":
            old.append(path)
    for path in old:
        try:
            path.unlink(missing_ok=True)
            removed += 1
        except OSError as exc:
            log.warning("old log not removed: %s (%s)", path.name, type(exc).__name__)
    return removed


def start_retention(logs_dir: Path, days: int) -> threading.Event:
    """Prunes now and once a day on a thread of its own, until the returned event is set. days 0: never."""
    stop = threading.Event()

    def run() -> None:
        while True:
            try:
                if removed := prune(logs_dir, days):
                    log.info("%s older than %d days removed", _count(removed, "log"), days)
            except Exception:
                log.exception("log retention failed")
            if stop.wait(_PRUNE_EVERY_S):
                return
    if days > 0:
        threading.Thread(target=run, name="log-retention", daemon=True).start()
    return stop
