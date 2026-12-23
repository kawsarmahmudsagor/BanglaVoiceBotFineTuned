import json
import logging
import os
from datetime import datetime, timedelta, timezone

import pytest

from reapp.log_files import mask, save_service_log
from revoice.call_log import CallLog, prune

T0 = datetime(2026, 12, 22, 10, 53, 34, tzinfo=timezone.utc)
RECORD = {
    "turn_id": 29, "source": "voice", "interrupted": False, "origin_ts": T0.isoformat(), "ts": T0.isoformat(),
    "transcript": "মিরপুরে ফ্ল্যাট দেখান, আমার নম্বর 01711234567", "reply": "মিরপুরে ৫টি ফ্ল্যাট আছে।", "heard": None,
    "stt_final": "r-stt", "tts_model": "r-tts", "llm_model": "gpt-6-luna", "filler": True,
    "assist": {"at_ms": 612, "next": "search_apartments", "p": 0.97, "several": 0.1, "decide_ms": 280, "cost": 0.0005,
               "lines": ["মিরপুরে ফ্ল্যাট দেখছি।"]},
    "marks": {"speech_end": 0, "endpoint": 602, "stt_done": 611, "tts_first_audio": 1884, "play_done": 9000},
    "spans": {"silence_wait_ms": 602, "stt_ms": 9, "perceived_ms": 1900, "total_ms": 9000, "llm_total_ms": 4900},
    "llm_calls": [
        {"at_ms": 611, "ms": 1200, "first_text_ms": None, "tools": ["search_apartments"], "model": "openai/gpt-6-luna",
         "provider": "OpenAI", "prompt_tokens": 5000, "cached_tokens": 4000, "completion_tokens": 30, "cost": 0.001},
        {"at_ms": 1900, "ms": 3000, "first_text_ms": 2900, "tools": [], "model": "openai/gpt-6-luna", "provider": "OpenAI",
         "prompt_tokens": 5600, "completion_tokens": 90, "cost": 0.002, "asked_twice": True}],
    "tool_calls": [{"name": "search_apartments", "arguments": {"location": "Mirpur", "budget_max": 15000000},
                    "result": {"result": "Found 5 matching listings."}, "ms": 9, "at_ms": 1850}],
    "tts_sentences": [{"text": "মিরপুরে পাঁচটি ফ্ল্যাট আছে।", "synth_ms": 209, "first_chunk_ms": 209, "audio_s": 3.49,
                       "at_ms": 5120}],
}


@pytest.mark.parametrize("text, hidden", [
    ("নম্বর 01711234567 ধন্যবাদ", "নম্বর 017******67 ধন্যবাদ"),
    ("০১৭১১-২৩৪৫৬৭", "০১৭*******৬৭"),
    ("+880 1711 234567", "+88***********67"),
    ("me@example.com-এ", "[email]-এ"),
    ("জিরো ওয়ান সেভেন ডাবল ওয়ান টু থ্রি ফোর ফাইভ সিক্স সেভেন, ঠিক?", "[phone number], ঠিক?"),
    ("শূন্য এক সাত এক এক দুই তিন", "[phone number]"),
])
def test_phone_numbers_and_emails_are_masked(text, hidden):
    assert mask(text) == hidden


@pytest.mark.parametrize("text", [
    "১ কোটি ৫৪ লাখ টাকা, 1,900 বর্গফুট", '{"budget_max": 15000000}', "2026-12-01T15:00:00", "turn timing: stt_ms=1200",
    "একটা না দুই তিন রুম", "f0a01234567b"])
def test_prices_dates_and_ids_are_left_alone(text):
    assert mask(text) == text


def _call(tmp_path, **kwargs) -> CallLog:
    call = CallLog(tmp_path, **kwargs)
    call.start("inbound_chat", "11111111-2222", {"AI model": "Luna", "Voice": None})
    return call


def test_a_call_writes_one_readable_file(tmp_path):
    call = _call(tmp_path)
    call.record({"event": "llm_warm", "model": "openai/gpt-6-luna", "ms": 800, "prompt_tokens": 5000,
                 "completion_tokens": 1, "cost": 0.004})
    call.event({"type": "assistant_done", "text": "আসসালামু আলাইকুম", "interrupted": False}, greeting=True)
    call.event({"type": "user_transcript", "text": "অন্য কেউ", "ignored": True, "speaker": 1})
    call.event({"type": "shortlist", "items": [{}, {}]})
    call.record(RECORD)
    call.event({"type": "barge_in", "turn_id": 30})
    call.end("disconnect")
    [path] = (tmp_path / "turns").iterdir()
    assert path == call.path and path.name.startswith("inbound_chat_") and path.name.endswith("_11111111-2222.log")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("How to read this file") and "AI model: Luna" in text and "Voice:" not in text
    assert "greeting: \"আসসালামু আলাইকুম\"" in text and "2 listing cards sent" in text
    assert "=== Turn 1 | inbound_chat |" in text and "017******67" in text and "01711234567" not in text
    rows = text.splitlines()
    order = [next(i for i, line in enumerate(rows) if part in line) for part in
             ("asks for search_apartments", "search_apartments {", "মিরপুরে ফ্ল্যাট দেখছি", "writes the reply", "sentence 1")]
    assert order == sorted(order)
    assert "5,000 in (80% cached) / 30 out, $0.0010" in text and "asked twice" in text and "15000000" in text
    assert "next step search_apartments (0.97)" in text and '"মিরপুরে ফ্ল্যাট দেখছি।"' in text
    assert "First sound ...................... 1.90 s (quick line)" in text
    assert "Answer ready ..................... 5.33 s" in text
    summary = text.split("=== Call summary")[1]
    assert "the customer hung up" in summary and "search_apartments x1" in summary
    assert "3 calls, 15,600 in / 121 out, $0.0075" in summary and "Other voices ignored" in summary


def test_the_jsonl_holds_the_steps_but_nothing_that_was_said(tmp_path):
    _call(tmp_path).record(RECORD)
    [path] = tmp_path.glob("latency-*.jsonl")
    text = path.read_text(encoding="utf-8")
    spans = [json.loads(line) for line in text.splitlines()]
    assert {"stt", "llm.call", "tool.search_apartments", "tts.sentence", "turn.first_sound"} <= {s["name"] for s in spans}
    assert all(s["conversation_id"] == "11111111-2222" and s["turn"] == 1 for s in spans)
    assert "ফ্ল্যাট" not in text and "Mirpur" not in text


def test_customer_text_can_be_left_out(tmp_path):
    call = _call(tmp_path, with_text=False)
    call.event({"type": "user_transcript", "text": "মিরপুরে"})
    call.record(RECORD)
    text = call.path.read_text(encoding="utf-8")
    assert "মিরপুরে" not in text and "Mirpur" not in text and "ফ্ল্যাট" not in text and "search_apartments" in text


def test_a_failed_reply_is_told(tmp_path):
    call = _call(tmp_path)
    call.event({"type": "error", "code": "llm_error", "message": "OpenRouter failed"})
    call.event({"type": "assistant_done", "text": "দুঃখিত"})
    text = call.path.read_text(encoding="utf-8")
    assert "llm_error: OpenRouter failed" in text and 'said instead of a reply: "দুঃখিত"' in text


def test_nothing_is_written_before_start_or_after_end_and_failures_stay_inside(tmp_path):
    call = CallLog(tmp_path)
    call.record(RECORD)
    call.end("disconnect")
    assert not list(tmp_path.iterdir())
    call = _call(tmp_path)
    call.end("end_call")
    before = call.path.read_text(encoding="utf-8")
    call.record(RECORD)
    assert call.path.read_text(encoding="utf-8") == before and not list(tmp_path.glob("*.jsonl"))
    blocked = tmp_path / "file"
    blocked.write_text("")
    CallLog(blocked).start("inbound_chat", None, {})   # a folder that can't be made: logged, not raised


def test_old_logs_are_removed_and_other_files_left(tmp_path):
    turns = tmp_path / "turns"
    turns.mkdir()
    now = datetime(2026, 12, 22, tzinfo=timezone.utc)
    for name, age in (("old.log", 15), ("new.log", 1), ("old.txt", 15)):
        (turns / name).write_text("x")
        stamp = (now - timedelta(days=age)).timestamp()
        os.utime(turns / name, (stamp, stamp))
    for name in ("latency-2026-12-01.jsonl", "latency-2026-12-20.jsonl", "latency-junk.jsonl"):
        (tmp_path / name).write_text("x")
    assert prune(tmp_path, 14, now=now) == 2
    assert {p.name for p in turns.iterdir()} == {"new.log", "old.txt"}
    assert {p.name for p in tmp_path.glob("*.jsonl")} == {"latency-2026-12-20.jsonl", "latency-junk.jsonl"}


def test_the_service_log_is_saved_masked_and_without_tickets(tmp_path):
    root, access = logging.getLogger(), logging.getLogger("uvicorn.access")
    before, level = list(root.handlers), root.level
    try:
        save_service_log("voice", tmp_path)
        save_service_log("voice", tmp_path)
        logging.getLogger("x").warning("phone %s", "01711234567")
        access.warning('"GET /ws?ticket=%s HTTP/1.1"', "abc.def")
        text = (tmp_path / "services" / "voice.log").read_text(encoding="utf-8")
        assert text.count("phone 017******67") == 1 and "[redacted]" in text and "abc.def" not in text
    finally:
        for handler in [h for h in root.handlers if h not in before]:
            root.removeHandler(handler)
            handler.close()
        root.setLevel(level)
