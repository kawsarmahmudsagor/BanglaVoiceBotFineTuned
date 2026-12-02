# Ported from LocalVoiceAgent

- Source repo: `C:\Users\BS23-DESKTOP-00038\Projects\LocalVoiceAgent`
- Commit: `19f8d29d0144097d1441fb90a596cd783dc6e9b3`
- Date copied: 2026-12-02
- Copied with `git archive` from the commit (no uncommitted reference changes).

## Not copied

`RealtimeSTT/`, `RealtimeTTS/` (git dependencies at rev fd6bb52 instead), `bench/pool.toml`, `bench/overrides.toml`, `bench/families/`, `scripts/bench_*.sh`, `scripts/*.ps1`, `run-local.bat`, `graphify-out/`, `docs/`, `server/voicebot/catalog.toml` (Task 4 writes a Bangla one). Also not copied: CLAUDE.md, ENGINEERING.md, README.md, VENDORED.md, .githooks, .gitleaks.toml, scripts/ollama.sh, assets/ref_voice.wav is generated, not tracked.

## Test results on the PC (Task 1)

- Server: `scripts/test.sh` runs `uv run --extra dev --extra runtime --extra rag pytest -q`: 356 passed, 33 skipped (32 skipped in Task 1 because they read the excluded pool.toml or catalog.toml, plus 1 skipped in the reference).
- `uv run --extra dev pytest -q` alone fails to import RealtimeTTS, torch, chromadb, pypdf and docx, so the `runtime` and `rag` extras are needed.
- Web: `npm --prefix web test -- --run`: 19 files, 84 tests passed (the plan said 48; the reference has grown).

## Tests skipped in Task 1 (replaced in Task 4)

- tests/test_audio_io.py::test_make_recorder_from_entries
- tests/test_audio_io.py::test_make_recorder_entry_paths_and_compute_type
- tests/test_audio_io.py::test_make_tts_from_entry
- tests/test_audio_io.py::test_realtime_download_root_reaches_recorder
- tests/test_audio_io.py::test_make_tts_kokoro_pacing_v1_and_entry
- tests/test_audio_io.py::test_browser_mode_stream_opens_no_output_device
- tests/test_bench_fetch.py::test_fetch_commands
- tests/test_bench_matrix.py::test_load_rows_states
- tests/test_bench_resolve.py::test_catalog_toml_round_trips
- tests/test_bench_runners.py::test_server_and_bench_commands
- tests/test_bench_runners.py::test_engine_kwargs_build_voice_objects
- tests/test_bench_runners.py::test_server_command_lifts_recorder_level_options
- tests/test_bench_runners.py::test_realtime_families_can_run_the_baseline_final
- tests/test_bench_runners.py::test_engine_kwargs_coqui_reference_voice
- tests/test_bench_selftest.py::test_check_imports_records_failures
- tests/test_catalog.py::test_pool_is_valid
- tests/test_catalog.py::test_server_catalog_never_mixes_sherpa_and_kroko
- tests/test_catalog.py::test_sherpa_entries_point_at_fetched_models
- tests/test_catalog.py::test_user_requested_entries_in_pool
- tests/test_models.py::test_switch_rebuilds_and_restores_on_failure
- tests/test_models.py::test_validate_roles
- tests/test_models.py::test_failed_switch_hands_back_restored_object
- tests/test_models.py::test_start_rejects_unknown_slug
- tests/test_session.py::test_select_model_bad_slug
- tests/test_session.py::test_select_model_while_listening_restarts_loop
- tests/test_session.py::test_switch_while_listening_loses_no_turn
- tests/test_session.py::test_tts_switch_sends_new_output_format
- tests/test_session.py::test_partials_and_metrics_slugs
- tests/test_session.py::test_config_has_model_fields
- tests/test_session.py::test_metrics_record_keeps_transcript_and_reply
- tests/test_session.py::test_words_mode_falls_back_when_realtime_unloaded
- tests/test_session.py::test_stt_switch_clears_recording
- tests/test_session.py::test_model_switch_resets_the_diarizer

## Edits to copied files

| File | Change | Why |
|---|---|---|
| server/pyproject.toml | added `numpy`, `bangla-voice-backend` deps, `runtime` extra, `[tool.uv]` environments and sources (path dep, RealtimeSTT/RealtimeTTS git deps at fd6bb52) | git deps replace the vendored libraries; platform backend path dep |
| scripts/setup_venv.sh | torch 2.7.1 from the cu128 index; install `server[runtime,dev,rag,diarization]`; dropped gitleaks hook step | vendored libraries became git deps; this repo has its own hooks |
| server/voicebot/stt.py | import-time `whisper_fixes.install()`; `make_recorder` merges `whisper_fixes.recorder_kwargs(final)` (language `bn`, beam 5, batch 16, no forced period) instead of `language="en"` | Whisper P1-P6 fixes; the spawned STT child re-imports this module |
| server/tests/test_audio_io.py::test_make_recorder_kwargs | expected kwargs now `language="bn"` plus the three Bangla recorder kwargs | follows the stt.py change |
| server/tests/* (32 tests above) | `@pytest.mark.skip` added (and `import pytest` where missing) | they read bench/pool.toml or catalog.toml, which are not copied |
| server/voicebot/session.py | `VoiceSession(stt_stream=None)` kwarg; `_listen_loop` calls `self.stt_stream.text(recorder)` instead of `recorder.text()` when set; `on_recording_start` first chains `self.stt_stream.on_recording_start(self.audio.recorder)` (exceptions logged); the diarization reject branch calls `self.stt_stream.discard()` | Whisper P7 streaming decode (Task 3); None keeps the reference path for the copied tests |
| server/voicebot/web.py | `build_session` passes `stt_stream=StreamingTranscriber(s.stt_silence_sec)` | wires P7 into the real server |
