"""Detailed per-conversation turn logs, in the layout of Sellora-Agent-Service's logs/.

logs/turns/voice_<local start time>_<conversation id>.log
    One readable file per conversation (a new one after Clear / Start call): for every turn what you said, the
    reply, a timeline of each step (clock time, offset from the turn's start, how long it took, the part, details)
    and the turn's totals, all in seconds.
logs/latency-<YYYY-MM-DD>.jsonl
    One JSON line per timeline step (span), for scripts: name, start_ts, duration_ms, metadata and the turn's ids.

TurnFileLog is a metrics_sink: it takes the session's turn and event records. It never raises.
"""
from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

log = logging.getLogger(__name__)

HEADER = """How to read this file
  One block per turn: what the voice agent did for one thing you said (or typed).
  Each line: clock time | seconds since the turn started | how long it took |
  the part | what happened. Lines are in the order the steps started, so steps
  running side by side overlap (the LLM keeps streaming while the TTS speaks).

  The turn starts when you stop speaking (a typed turn: when the text arrived).

  Silence     the wait for silence that ends your turn
  STT         speech to text: your recording to the final transcript
  RAG         knowledge retrieval for the prompt
  LLM         the language model: first token, and the whole reply streamed
  Tool        the assistant looking something up (mock shop)
  TTS         text to speech: first audio, then each sentence's synthesis
  Playback    the browser playing the reply
  Barge-in    you spoke over the bot

  Response    end of your speech (or send) until the bot was heard
  Whole turn  end of your speech until the reply finished playing

"""

_TEXT_CHARS = 120


def _secs(ms) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.2f} s"


def _short(text, n: int = _TEXT_CHARS) -> str:
    s = " ".join(str(text).split())
    return s if len(s) <= n else s[: n - 3] + "..."


def _json(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def _parse_ts(ts) -> datetime | None:
    try:
        return datetime.fromisoformat(str(ts))
    except (TypeError, ValueError):
        return None


def timeline(record: dict) -> list[dict]:
    """The turn's steps: {name, part, at_ms (from the turn's start, None if unknown), ms, details, metadata}, in start order."""
    m = record.get("marks") or {}
    sp = record.get("spans") or {}
    rows: list[dict] = []

    def add(name, part, at, ms, details, **meta):
        if ms is None and at is None:
            return
        rows.append({"name": name, "part": part, "at_ms": at, "ms": ms, "details": details,
                     "metadata": {k: v for k, v in meta.items() if v is not None}})

    if sp.get("silence_wait_ms") is not None:
        add("silence_wait", "Silence", m.get("speech_end"), sp["silence_wait_ms"], "waiting for silence to end your turn")
    if sp.get("stt_ms") is not None:
        chunks, windows = len(record.get("stt_chunks") or []), len(record.get("stt_windows") or [])
        det = [str(record.get("stt_final") or record.get("stt_model") or "STT"), "final transcript",
               f"{chunks} chunk(s), {windows} window(s)"]
        if record.get("stt_flush_decode_ms") is not None:
            det.append(f"last decode {_secs(record['stt_flush_decode_ms'])}")
        if record.get("stt_retries"):
            det.append(f"{record['stt_retries']} retries")
        if record.get("stt_error"):
            det.append(f"ERROR {record['stt_error']}")
        add("stt", "STT", m.get("endpoint"), sp["stt_ms"], ", ".join(det), model=record.get("stt_final"),
            chunks=chunks, windows=windows, flush_decode_ms=record.get("stt_flush_decode_ms"))
    if sp.get("diar_wait_ms") is not None:
        add("diarization", "Diarization", m.get("diar_start"), sp["diar_wait_ms"],
            f"speaker {record.get('diar_speaker', '?')}", speaker=record.get("diar_speaker"))
    if sp.get("retrieval_ms") is not None:
        hits = record.get("rag_hits") or []
        det = ", ".join(f"{h.get('name')} part {int(h.get('chunk', 0)) + 1} ({h.get('score')})" for h in hits) or "no hits"
        add("rag", "RAG", m.get("retrieval_start"), sp["retrieval_ms"], det, hits=len(hits),
            embedder=record.get("rag_embedder"))
    llm_start = next((m.get(k) for k in ("retrieval_done", "diar_done", "input", "stt_done") if m.get(k) is not None), None)
    model = record.get("llm_model") or record.get("model_label") or "LLM"
    if sp.get("llm_ttft_ms") is not None:
        add("llm.first_token", "LLM", llm_start, sp["llm_ttft_ms"], f"first token, {model}", model=model)
    if sp.get("llm_total_ms") is not None:
        add("llm.total", "LLM", llm_start, sp["llm_total_ms"],
            f"whole reply streamed, {record.get('reply_chars', 0)} chars", model=model, reply_chars=record.get("reply_chars"))
    for c in record.get("tool_calls") or []:
        add(f"tool.{c.get('name')}", "Tool", c.get("at_ms"), c.get("ms"),
            _short(f"{c.get('name')} {_json(c.get('arguments'))} -> {_json(c.get('result'))}", 160), tool=c.get("name"))
    if sp.get("filter_ms"):
        add("filter", "Step", m.get("llm_first_token"), sp["filter_ms"], "speech filter: first speakable text")
    tts_model = record.get("tts_model") or "TTS"
    if sp.get("first_sentence_ms") is not None:
        add("tts.first_sentence", "Step", m.get("first_text"), sp["first_sentence_ms"],
            "waiting for the LLM to finish the first sentence")
    if sp.get("tts_first_audio_ms") is not None:
        ref = f", ref {record['tts_ref']}" if record.get("tts_ref") else ""
        add("tts.first_audio", "TTS", m.get("first_text"), sp["tts_first_audio_ms"], f"first audio, {tts_model}{ref}",
            model=tts_model, ref=record.get("tts_ref"))
    for i, s in enumerate(record.get("tts_sentences") or [], 1):
        det = f"sentence {i}: {s.get('audio_s')} s audio"
        if s.get("first_chunk_ms") is not None:
            det += f", first chunk {_secs(s['first_chunk_ms'])}"
        if s.get("error"):
            det += f", ERROR {s['error']}"
        add("tts.sentence", "TTS", s.get("at_ms"), s.get("synth_ms"), f'{det}, "{_short(s.get("text", ""), 80)}"',
            sentence=i, audio_s=s.get("audio_s"), first_chunk_ms=s.get("first_chunk_ms"), error=s.get("error"))
    if sp.get("playback_ms") is not None:
        add("playback.start", "Playback", m.get("tts_first_audio"), sp["playback_ms"], "browser starts playing")
    if m.get("play_done") is not None:
        add("playback.done", "Playback", m.get("play_done"), None, "reply finished playing")
    if m.get("barge_onset") is not None:
        add("barge_in", "Barge-in", m.get("barge_onset"), sp.get("barge_detect_ms"),
            f"you spoke over the bot, audio cut after {_secs(sp.get('barge_cut_ms'))}", cut_ms=sp.get("barge_cut_ms"))
    order = {id(r): i for i, r in enumerate(rows)}
    return sorted(rows, key=lambda r: (r["at_ms"] is None, r["at_ms"] or 0, order[id(r)]))


def _totals(record: dict) -> list[tuple[str, str]]:
    sp = record.get("spans") or {}
    out = [("Silence wait", _secs(sp.get("silence_wait_ms"))), ("STT", _secs(sp.get("stt_ms")))]
    if sp.get("diar_wait_ms") is not None:
        out.append(("Diarization", _secs(sp["diar_wait_ms"])))
    if sp.get("retrieval_ms") is not None:
        out.append(("RAG", _secs(sp["retrieval_ms"])))
    out += [("LLM first token", _secs(sp.get("llm_ttft_ms"))), ("LLM whole reply", _secs(sp.get("llm_total_ms")))]
    calls = record.get("tool_calls") or []
    if calls:
        out.append(("Tools", f"{_secs(sum(int(c.get('ms') or 0) for c in calls))} in {len(calls)} call(s)"))
    out.append(("TTS first audio", _secs(sp.get("tts_first_audio_ms"))))
    if sp.get("first_sentence_ms") is not None:
        out.append(("TTS wait for 1st sentence", _secs(sp["first_sentence_ms"])))
    if sp.get("tts_synth_first_ms") is not None:
        out.append(("TTS synth 1st sentence", _secs(sp["tts_synth_first_ms"])))
    sents = record.get("tts_sentences") or []
    if sents:
        audio = sum(float(s.get("audio_s") or 0) for s in sents)
        out.append(("TTS synthesis", f"{_secs(sum(int(s.get('synth_ms') or 0) for s in sents))} for {len(sents)} "
                                     f"sentence(s), {audio:.2f} s of audio"))
    out += [("Playback start", _secs(sp.get("playback_ms"))), ("Response", _secs(sp.get("perceived_ms"))),
            ("Whole turn", _secs(sp.get("total_ms")))]
    if sp.get("barge_cut_ms") is not None:
        out.append(("Barge-in cut", _secs(sp["barge_cut_ms"])))
    return out


def format_block(record: dict, n: int, conversation_id: str) -> str:
    """One turn as a readable block, all times in seconds."""
    origin = _parse_ts(record.get("origin_ts")) or _parse_ts(record.get("ts"))
    local = origin.astimezone() if origin else None
    head = f"=== Turn {n} | {record.get('source', '?')}"
    if record.get("interrupted"):
        head += " | interrupted"
    head += f" | {local.strftime('%Y-%m-%d %H:%M:%S') if local else '-'} | turn {record.get('turn_id', '?')} "
    lines = [head.ljust(79, "=")]
    models = [f"STT {record.get('stt_final') or record.get('stt_model') or '-'}",
              f"LLM {record.get('llm_model') or record.get('model_label') or '-'}",
              f"TTS {record.get('tts_model') or '-'}" + (f" (ref {record['tts_ref']})" if record.get("tts_ref") else "")]
    lines.append("Models: " + " | ".join(models))
    if record.get("transcript"):
        lines.append(f'You: "{record["transcript"]}"')
    lines.append(f'Bot: "{record.get("reply", "")}"')
    if record.get("heard") is not None:
        lines.append(f'Heard before the cut: "{record["heard"]}"')
    lines += ["", f"  {'Clock':<14}{'Offset':>8}{'Took':>10}  {'Part':<13}Details"]
    for r in timeline(record):
        clock = (local + timedelta(milliseconds=r["at_ms"])).strftime("%H:%M:%S.%f")[:12] if local and r["at_ms"] is not None else "-"
        offset = "-" if r["at_ms"] is None else f"+{r['at_ms'] / 1000:.2f} s"
        took = "" if r["ms"] is None else _secs(r["ms"])
        lines.append(f"  {clock:<14}{offset:>8}{took:>10}  {r['part']:<13}{r['details']}")
    lines += ["", f"  Turn {n} timing"]
    for label, value in _totals(record):
        lines.append(f"    {label} {'.' * max(3, 32 - len(label))} {value}")
    return "\n".join(lines) + "\n\n"


def span_lines(record: dict, conversation_id: str, n: int) -> list[dict]:
    """The latency-<date>.jsonl lines of one turn: one per timeline step, plus response and whole_turn."""
    origin = _parse_ts(record.get("origin_ts")) or _parse_ts(record.get("ts"))
    base = {"conversation_id": conversation_id, "turn": n, "turn_id": record.get("turn_id"),
            "source": record.get("source"), "interrupted": record.get("interrupted", False),
            "stt_model": record.get("stt_final"), "llm_model": record.get("llm_model") or record.get("model_label"),
            "tts_model": record.get("tts_model"), "tts_ref": record.get("tts_ref")}
    sp = record.get("spans") or {}
    rows = timeline(record) + [
        {"name": "response", "part": "Response", "at_ms": 0, "ms": sp.get("perceived_ms"), "metadata": {}},
        {"name": "whole_turn", "part": "Whole turn", "at_ms": 0, "ms": sp.get("total_ms"), "metadata": {}}]
    out = []
    for r in rows:
        if r["ms"] is None and r["name"] in ("response", "whole_turn"):
            continue
        start = (origin + timedelta(milliseconds=r["at_ms"])).isoformat() if origin and r["at_ms"] is not None else None
        out.append({**base, "name": r["name"], "part": r["part"], "start_ts": start, "offset_ms": r["at_ms"],
                    "duration_ms": r["ms"], "metadata": r["metadata"]})
    return out


class TurnFileLog:
    """metrics_sink for logs/turns/<conversation>.log and logs/latency-<date>.jsonl (see the module docstring)."""

    def __init__(self, logs_dir: Path, channel: str = "voice") -> None:
        self.logs_dir, self.channel = Path(logs_dir), channel
        self._lock = threading.Lock()
        self._path: Path | None = None
        self._conversation_id = ""
        self._n = 0

    @property
    def path(self) -> Path | None:
        return self._path

    def __call__(self, record: dict) -> None:
        try:
            with self._lock:
                self._write(record)
        except Exception:
            log.exception("could not write the turn log")

    def _write(self, record: dict) -> None:
        if "event" in record:
            if record["event"] == "conversation_cleared":
                self._path = None   # the next turn opens a new file
            elif self._path is not None:
                from voicebot.timing import format_turn
                self._append(self._path, format_turn(record))
            return
        if self._path is None:
            self._open()
        self._n += 1
        self._append(self._path, format_block(record, self._n, self._conversation_id))
        day = datetime.now().astimezone().strftime("%Y-%m-%d")
        lines = span_lines(record, self._conversation_id, self._n)
        self._append(self.logs_dir / f"latency-{day}.jsonl",
                     "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))

    def _open(self) -> None:
        self._conversation_id = str(uuid.uuid4())
        self._n = 0
        now = datetime.now().astimezone()
        self._path = self.logs_dir / "turns" / f"{self.channel}_{now.strftime('%Y-%m-%d_%H-%M-%S')}_{self._conversation_id}.log"
        self._append(self._path, HEADER)

    @staticmethod
    def _append(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
