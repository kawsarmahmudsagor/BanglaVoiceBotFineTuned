import logging
from types import SimpleNamespace

from reapp.agent.usage_log import UsageLogger


def _llm(inp, out, cached=0):
    return SimpleNamespace(
        type="llm_usage", provider="google", model="gemini-3.1-flash-lite",
        input_tokens=inp, input_cached_tokens=cached, output_tokens=out,
    )


def test_each_update_logs_the_increase_and_the_session_total(caplog):
    log = UsageLogger("room-1")
    with caplog.at_level(logging.INFO, logger="agent.usage"):
        log.log_usage([_llm(1000, 40)])
        log.log_usage([_llm(2500, 90, cached=800)])
    first, second = caplog.messages
    assert first == (
        "[room-1] LLM google/gemini-3.1-flash-lite: 1000 input tokens, 40 output tokens"
        " | session total: 1000 input tokens, 40 output tokens"
    )
    assert "1500 input tokens (800 cached), 50 output tokens" in second
    assert "session total: 2500 input tokens (800 cached), 90 output tokens" in second


def test_unchanged_models_are_not_logged_again(caplog):
    log = UsageLogger()
    stt = SimpleNamespace(type="stt_usage", provider="local", model="whisper", audio_duration=3.25)
    tts = SimpleNamespace(
        type="tts_usage", provider="local", model="f5", characters_count=120, audio_duration=4.0
    )
    with caplog.at_level(logging.INFO, logger="agent.usage"):
        log.log_usage([stt, tts])
        log.log_usage([stt, tts])
    assert len(caplog.messages) == 2
    assert "STT local/whisper: 3.2s audio" in caplog.messages[0]
    assert "TTS local/f5: 120 chars, 4.0s audio" in caplog.messages[1]


def test_tool_calls_are_logged_with_arguments(caplog):
    with caplog.at_level(logging.INFO, logger="agent.usage"):
        UsageLogger().log_tool("search_apartments", {"area": "উত্তরা", "bedrooms": 2})
        UsageLogger().log_tool("search_offers", '{"location": "Gulshan"}')
    assert caplog.messages == [
        'tool search_apartments({"area": "উত্তরা", "bedrooms": 2})',
        'tool search_offers({"location": "Gulshan"})',
    ]


def test_totals_are_logged_per_model(caplog):
    log = UsageLogger()
    log.log_usage([_llm(1000, 40)])
    with caplog.at_level(logging.INFO, logger="agent.usage"):
        log.log_totals()
    assert caplog.messages[0] == "session usage totals:"
    assert "LLM google/gemini-3.1-flash-lite: 1000 input tokens, 40 output tokens" in caplog.messages[1]
