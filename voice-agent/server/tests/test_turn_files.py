import json

from voicebot.turn_files import TurnFileLog, format_block, span_lines, timeline

SPANS = {"silence_wait_ms": 600, "stt_ms": 320, "diar_wait_ms": None, "retrieval_ms": 40, "llm_ttft_ms": 410,
         "filter_ms": 0, "tts_first_audio_ms": 250, "playback_ms": 20, "perceived_ms": 1640, "llm_total_ms": 1200,
         "total_ms": 6000, "barge_detect_ms": None, "barge_cut_ms": None}
MARKS = {"speech_end": 0, "endpoint": 600, "stt_start": 600, "stt_done": 920, "retrieval_start": 920,
         "retrieval_done": 960, "llm_first_token": 1370, "first_text": 1370, "tts_first_audio": 1620,
         "playback_started": 1640, "llm_done": 2160, "play_done": 6000}


def turn(**kw):
    rec = {"turn_id": 7, "source": "voice", "interrupted": False, "marks": MARKS, "spans": SPANS,
           "ts": "2026-12-11T10:00:06.000+00:00", "origin_ts": "2026-12-11T10:00:00.000+00:00",
           "stt_final": "whisper-bn", "llm_model": "gemma4", "tts_model": "f5-run", "tts_ref": "Sonya",
           "transcript": "আমি একটা শাড়ি চাই", "reply": "অবশ্যই।", "reply_chars": 7,
           "stt_chunks": [{}], "stt_windows": [{}, {}], "stt_flush_decode_ms": 150,
           "rag_hits": [{"name": "shop.txt", "chunk": 0, "score": 0.71}],
           "tool_calls": [{"name": "search_products", "arguments": {"q": "শাড়ি"}, "result": {"n": 2}, "ms": 30, "at_ms": 1000}],
           "tts_sentences": [{"text": "অবশ্যই।", "synth_ms": 900, "audio_s": 1.2, "first_chunk_ms": 240, "error": None,
                              "at_ms": 1375}]}
    rec.update(kw)
    return rec


def test_timeline_is_in_start_order_with_every_step():
    names = [r["name"] for r in timeline(turn())]
    assert names == ["silence_wait", "stt", "rag", "llm.first_token", "llm.total", "tool.search_products",
                     "tts.first_audio", "tts.sentence", "playback.start", "playback.done"]


def test_block_shows_seconds_and_totals():
    text = format_block(turn(), 3, "c")
    assert text.startswith("=== Turn 3 | voice |")
    assert 'You: "আমি একটা শাড়ি চাই"' in text and 'Bot: "অবশ্যই।"' in text
    assert "+0.60 s    0.32 s  STT" in text
    assert "LLM          first token, gemma4" in text
    assert "STT ............................. 0.32 s" in text
    assert "TTS synthesis ................... 0.90 s for 1 sentence(s), 1.20 s of audio" in text
    assert "Response ........................ 1.64 s" in text
    assert "Tools ........................... 0.03 s in 1 call(s)" in text


def test_first_sentence_wait_has_a_row_and_totals():
    rec = turn(spans={**SPANS, "first_sentence_ms": 180, "tts_synth_first_ms": 70},
               marks={**MARKS, "first_sentence": 1550})
    assert "tts.first_sentence" in [r["name"] for r in timeline(rec)]
    text = format_block(rec, 3, "c")
    assert "TTS wait for 1st sentence ....... 0.18 s" in text and "TTS synth 1st sentence .......... 0.07 s" in text


def test_typed_turn_has_no_stt_line_but_says_na_in_totals():
    sp = {**SPANS, "silence_wait_ms": None, "stt_ms": None}
    text = format_block(turn(spans=sp, transcript=None), 1, "c")
    assert "  STT  " not in text.split("Turn 1 timing")[0].split("Details")[1]
    assert "STT ............................. n/a" in text


def test_span_lines_carry_ids_and_start_times():
    lines = span_lines(turn(), "conv", 2)
    stt = next(x for x in lines if x["name"] == "stt")
    assert stt["duration_ms"] == 320 and stt["offset_ms"] == 600 and stt["conversation_id"] == "conv"
    assert stt["start_ts"] == "2026-12-11T10:00:00.600000+00:00" and stt["turn"] == 2
    assert {x["name"] for x in lines} >= {"response", "whole_turn"}


def test_file_per_conversation_and_daily_latency(tmp_path):
    sink = TurnFileLog(tmp_path)
    sink({"event": "conversation_cleared"})          # no turn yet: no file
    assert not (tmp_path / "turns").exists()
    sink(turn()); sink(turn(turn_id=8))
    first = sink.path
    assert first.parent == tmp_path / "turns" and first.name.startswith("voice_")
    body = first.read_text(encoding="utf-8")
    assert body.startswith("How to read this file") and "=== Turn 1 |" in body and "=== Turn 2 |" in body
    sink({"event": "conversation_cleared"}); sink(turn(turn_id=9))
    assert sink.path != first and "=== Turn 1 |" in sink.path.read_text(encoding="utf-8")
    (daily,) = tmp_path.glob("latency-*.jsonl")
    rows = [json.loads(x) for x in daily.read_text(encoding="utf-8").splitlines()]
    assert len({r["conversation_id"] for r in rows}) == 2


def test_sink_never_raises(tmp_path):
    TurnFileLog(tmp_path)({"turn_id": 1, "spans": "not a dict"})
