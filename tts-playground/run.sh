#!/usr/bin/env bash
# Start the TTS playground: http://localhost:7862 (PORT, TTS_RUNS_ROOT, TTS_LOG, TTS_SYNTH_TIMEOUT_S)
cd "$(dirname "$0")" && exec uv run python tts_ui.py
