# Ported from LocalVoiceAgent

- Source repo: `C:\Users\BS23-DESKTOP-00038\Projects\LocalVoiceAgent`
- Commit: `19f8d29d0144097d1441fb90a596cd783dc6e9b3`
- Date copied: 2026-12-02
- Copied with `git archive` from the commit (no uncommitted reference changes).

## Not copied

`RealtimeSTT/`, `RealtimeTTS/` (git dependencies at rev fd6bb52 instead), `bench/pool.toml`, `bench/overrides.toml`, `bench/families/`, `scripts/bench_*.sh`, `scripts/*.ps1`, `run-local.bat`, `graphify-out/`, `docs/`, `server/voicebot/catalog.toml` (replaced by the Bangla one in Task 4). Also not copied: CLAUDE.md, ENGINEERING.md, README.md, VENDORED.md, .githooks, .gitleaks.toml, scripts/ollama.sh, assets/ref_voice.wav is generated, not tracked.

## Test results on the PC (Task 1)

- Server: `scripts/test.sh` runs `uv run --extra dev --extra runtime --extra rag pytest -q`: 356 passed, 33 skipped at Task 1 (32 skipped because they read the excluded pool.toml or catalog.toml, plus 1 skipped in the reference). After Task 4: 424 passed, 9 skipped (only the 9 test_bench_* tests, owned by Task 9).
- `uv run --extra dev pytest -q` alone fails to import RealtimeTTS, torch, chromadb, pypdf and docx, so the `runtime` and `rag` extras are needed.
- Web: `npm --prefix web test -- --run`: 19 files, 84 tests passed (the plan said 48; the reference has grown).

## Edits to copied files

| File | Change | Why |
|---|---|---|
| server/pyproject.toml | added `numpy`, `bangla-voice-backend` deps, `runtime` extra, `[tool.uv]` environments and sources (path dep, RealtimeSTT/RealtimeTTS git deps at fd6bb52) | git deps replace the vendored libraries; platform backend path dep |
| scripts/setup_venv.sh | torch 2.7.1 from the cu128 index; install `server[runtime,dev,rag,diarization]`; dropped gitleaks hook step | vendored libraries became git deps; this repo has its own hooks |
| server/voicebot/stt.py | import-time `whisper_fixes.install()`; `make_recorder` merges `whisper_fixes.recorder_kwargs(final)` (language `bn`, beam 5, batch 16, no forced period) instead of `language="en"` | Whisper P1-P6 fixes; the spawned STT child re-imports this module |
| server/tests/test_audio_io.py::test_make_recorder_kwargs | expected kwargs now `language="bn"` plus the three Bangla recorder kwargs | follows the stt.py change |
| server/voicebot/session.py | `VoiceSession(stt_stream=None)` kwarg; `_listen_loop` calls `self.stt_stream.text(recorder)` instead of `recorder.text()` when set; `on_recording_start` first chains `self.stt_stream.on_recording_start(self.audio.recorder)` (exceptions logged); the diarization reject branch calls `self.stt_stream.discard()` | Whisper P7 streaming decode (Task 3); None keeps the reference path for the copied tests |
| server/voicebot/web.py | `build_session` passes `stt_stream=StreamingTranscriber(s.stt_silence_sec)` | wires P7 into the real server |
| server/voicebot/catalog.py | `Entry` gained `language` and `label` (both default None) | Bangla STT language for the recorder; display name for run entries |
| server/voicebot/models.py | `ModelManager.rescan(entries)` | rescan finished runs without a restart; models in use keep their entries |
| server/voicebot/session.py | `VoiceSession.rescan(entries)` | backs `POST /api/catalog/rescan` |
| server/voicebot/stt.py | `entry_kwargs` passes a faster_whisper model through `bn.ct2.ensure_ct2` | HF repos / transformers dirs are converted to CT2 once |
| server/voicebot/web.py | catalog = `load_entries(catalog.toml, VOICE_RUNS_ROOT)`; `POST /api/catalog/rescan`; startup fallback `whisper-turbo-bn` / `off` / `indicf5` (`FALLBACK`) | Bangla catalog plus fine-tuned runs |
| server/voicebot/catalog.toml | new, Bangla base entries | the reference's English catalog was not copied |
| server/tests/fixtures/en_pool.toml | new: 6 entries copied from the reference bench/pool.toml (19f8d29) | the copied test_audio_io/test_models/test_session/test_catalog tests keep their English entries; their Task 1 skips were removed |
| server/tests/test_models.py | `POOL`/pool path re-pointed to `tests/fixtures/en_pool.toml`; `from pathlib import Path` added; Task 1 `@pytest.mark.skip` lines removed | the tests keep their English entries from the fixture instead of bench/pool.toml |
| server/tests/test_session.py | `POOL`/pool path re-pointed to `tests/fixtures/en_pool.toml`; `from pathlib import Path` added; Task 1 `@pytest.mark.skip` lines removed | the tests keep their English entries from the fixture instead of bench/pool.toml |
| server/tests/test_audio_io.py | `POOL`/pool path re-pointed to `tests/fixtures/en_pool.toml`; `from pathlib import Path` added; Task 1 `@pytest.mark.skip` lines removed | the tests keep their English entries from the fixture instead of bench/pool.toml |
| server/tests/test_catalog.py | `test_pool_is_valid` became `test_en_pool_fixture_is_valid` (6 entries); `test_server_catalog_never_mixes_sherpa_and_kroko` reads the Bangla catalog; `test_user_requested_entries_in_pool` removed (qwen3-asr-1-7b / coqui-xtts-v2 are not in the Bangla catalog or fixture) | follows the catalog change; also `POOL` re-pointed to the fixture, `Path` import added, skips removed |
| server/voicebot/tts.py | `make_tts`: an entry with `engine == "worker"` returns `bn.tts_worker.make_worker_stream(entry, settings)`; `warm_up` speaks `"নমস্কার।"` instead of `"Warming up."` | Bangla TTS runs in the tts-playground worker processes (Task 5); a Bangla warm-up phrase |
| server/voicebot/audio_io.py | `play_kwargs` returns the fixed Global Constraints stream kwargs (`minimum_sentence_length=10`, `fast_sentence_fragment=False`, `force_first_fragment_after_words=30`, `sentence_silence_duration=0`, `tokenize_sentences=textsplit.split`); the `TTS_*` pacing settings no longer reach play() | tts-playground's PLAY_KWARGS, so its measurements carry over; danda-aware sentence split |
| server/tests/test_audio_io.py::test_play_forces_first_fragment_after_words | the `make_audio_io` play_kwargs assertion expects the Bangla kwargs; the TTS_FAST_SENTENCE_FRAGMENT / TTS_SENTENCE_SILENCE_MS override assertion removed | follows the audio_io.py change |
| server/voicebot/session.py | `VoiceSession(unsupported=None)` kwarg; `word_align` true and `barge_in_mode` "words" refused with the `unsupported` reason (word_align is not enabled at startup either); `config()` gains `unsupported` and `defaults.tts_ref` / `defaults.nfe_step`; `tts_refs()`; settings `tts_ref` (a `tts_refs()` id) and `nfe_step` (8-64) for worker streams; after `audio.play` a worker crash (`stream.engine.take_crash()`) emits `tts_error` | Bangla: no word alignment or realtime STT; reference voice and F5 steps from the UI; a crashed TTS worker shows in the UI (Task 5). None/no worker stream keeps the reference behaviour |
| server/voicebot/web.py | `build_session` passes `unsupported=voicebot.bn.UNSUPPORTED`; `GET /api/tts/refs` | the refusals reach the UI through /api/config; the reference voice dropdown |
| server/voicebot/session.py | `VoiceSession(record_extras=None)` kwarg; `_rec_wall` set in `on_recording_start`; `_finish_metrics` merges `record_extras(stt_since, turn_since)` into the turn record (new keys and `stt_model` only; exceptions logged); `_run_turn`'s finally calls `record_extras.discard()` | Bangla turn-record fields (Task 6); the reference span names are unchanged, None keeps the reference record |
| server/voicebot/web.py | `build_session` starts a `GpuSampler`, passes `record_extras=make_record_extras(...)`; the sampler stops with `session.close` | per-turn STT/TTS/GPU fields in logs/turns.jsonl; `latency_report --by` needed no edit (it groups by any record field) |
| server/voicebot/config.py | Bangla defaults (`STT_FINAL=r-5af3e11f`, `TTS_MODEL=r-238b721e`, `RAG_EMBEDDER=hf:BAAI/bge-m3`, `WEB_PORT=8020`, `LLAMA_PORT=8091`, `DEFAULT_SYSTEM_PROMPT_BN`); new settings `llama_container` (`LLAMA_CONTAINER`, default `voice-agent-llama`) and `voice_runs_root` (`VOICE_RUNS_ROOT`, default `/srv/mlops/runs`) | own ports and container so the stack runs beside LocalVoiceAgent; VOICE_RUNS_ROOT now has one source (Settings). Kokoro-only settings stay, unused |
| server/voicebot/llm/llama_server.py | `CONTAINER` constant removed; docker run/rm/stop use `settings.llama_container` | own container name |
| server/voicebot/bn/runs.py, server/voicebot/web.py | `runs_root()` removed; `build_session` and `/api/catalog/rescan` read `settings.voice_runs_root` | one source for VOICE_RUNS_ROOT |
| server/voicebot/rag/chunker.py | `_SEPARATORS` gains `"। "` before `". "` | split Bangla sentences at the danda |
| server/voicebot/rag/embedders.py, server/voicebot/rag/library.py | `DEFAULT_HF` and `RagSettings.embedder` default `hf:BAAI/bge-m3` | the UI embedder list must contain the default embedder |
| web/vite.config.ts, web/src/devProxy.ts, scripts/dev.sh, scripts/make_cert.sh, .env.example | dev server port 5180, API default 8020, ssh forward/hints, example values follow the new defaults | own dev ports |
| server/tests/test_config.py, test_llama_server.py, test_rag_service.py, test_rag_embedders.py, web/src/devProxy.test.ts | expected values follow the new defaults (ports, container name, Bangla prompt, bge-m3) | defaults changed |
| server/tests/test_models.py, test_session.py | `Settings.load` gets `STT_FINAL=whisper-small-en`, `TTS_MODEL=kokoro` | they use the English fixture pool; startup slugs must be in it |
| server/tests/test_bn_catalog_wiring.py::test_rescan_endpoint | passes `VOICE_RUNS_ROOT` through `Settings.load(env=...)` instead of monkeypatching os.environ | runs root is a setting now |
| web/src/protocol.ts | `CatalogEntry.family`, `TtsRef`, `Defaults.tts_ref` / `nfe_step`, `ServerConfig.unsupported` | the catalog already carries family (asdict of Entry); the config carries the refusal reasons (Task 8) |
| web/src/state.ts | on `config`, `settings.tts_ref` / `nfe_step` follow the server like the barge-in settings | they belong to the TTS model in use, so a model switch must replace them |
| web/src/components/SettingsPanel.tsx | "Reference voice" select, "F5 steps" input (family f5 only), "Rescan runs" button; `words` barge-in option and word-alignment toggle disabled with `config.unsupported` reason as title; new optional props `ttsRefs`, `onRescan` | Bangla TTS controls; features refused for Bangla (Task 8) |
| web/src/App.tsx | fetches `/api/tts/refs` when the TTS model changes; rescan dispatches the returned catalog | wires the new SettingsPanel props |
| web/src/tts.ts (new) | `fetchTtsRefs`, `rescanCatalog`, `NFE_MIN/NFE_MAX` | small API helpers, testable with a fake fetch |
| scripts/check_vm.sh | also checks the f5/chatterbox/cosyvoice backend venvs and `nvidia-smi`; no longer `exec`s vmcheck | Bangla TTS workers need those venvs (Task 10) |
| web/src/styles.css, web/src/call/call.css, web/index.html, web/call.html | `Noto Sans Bengali` in the font chains; Google Fonts link in both pages; number-input style | Bangla script rendering |
| web/src/components/SettingsPanel.test.tsx | new tests for the Bangla controls, refusal titles, rescan, refs | Task 8 |
| server/voicebot/bench/run_tts.py | catalog = `load_entries(server/voicebot/catalog.toml, VOICE_RUNS_ROOT)` (`--catalog` replaces `--pool`); an entry with engine "worker" is timed through `bn.tts_worker.make_worker_stream` and shut down with `stream.shutdown()`; `is_worker()`; warm-up text "নমস্কার।" | Bangla entries and the worker TTS engine (Task 9) |
| server/voicebot/bench/run_stt.py | catalog = `load_entries` (`--catalog`); `BASELINE_FINAL` = `whisper-turbo-bn`; server `--language` is the entry's language (default `en`) | Bangla final STT baseline (Task 9) |
| server/voicebot/bench/matrix.py | `BASELINE_FINAL` = `whisper-turbo-bn`, `BASELINE_TTS` = `indicf5`; `DEFAULT_POOL` = the Bangla catalog; `load_rows(..., runs_root=None)` adds the runs when given, main passes `VOICE_RUNS_ROOT` | Bangla shortlist baselines (Task 9) |
| server/tests/test_bench_*.py | the 9 Task 1 skips removed. test_bench_runners server/bench command test and test_bench_matrix::test_load_rows_states read the Bangla catalog (whisper-turbo-bn, indicf5, chatterbox-bangla, cosyvoice3-base); the shortlist tests use the new baseline slugs; the engine_kwargs voice-object test keeps only piper/kokoro and the recorder-level-options test reads `tests/fixtures/en_pool.toml`; test_bench_fetch, test_bench_selftest and test_bench_resolve::test_catalog_toml_round_trips read the fixture (piper replaces chatterbox as the worker entry; UTF-8 explicit). Removed: test_engine_kwargs_coqui_reference_voice, test_realtime_families_can_run_the_baseline_final (no coqui entry or families dir in the Bangla port) | the pool.toml / families they read were not copied (Task 9) |
| bench/sentences.txt, bench/prompts.txt | replaced with 20 Bangla TTS sentences (5 from stt-playground/test_sentences_bn.txt, 15 written for the bot) and 20 Bangla LLM timing prompts | Bangla benchmark data (Task 9) |
| bench/llm_prompts_bn.txt, server/voicebot/bn/llm_check.py | new: 20 prompts and `python -m voicebot.bn.llm_check` | decide LLM_MAX_TOKENS and the Bangla system prompt (Task 9) |
| server/voicebot/llm/llamacpp_backend.py | `stream()` sends `stream_options={"include_usage": True}` and sets `last_finish_reason` and `last_usage` (completion_tokens) after each stream; tests/test_llamacpp_backend.py gained a test for them | llm_check needs the real token count and the "length" finish reason: chunks drop empty deltas (partial UTF-8) and undercount (Task 9 fix) |
| server/voicebot/session.py | `_update_settings` applies `tts_ref` on a `tts-ref` thread (`_spawn`), reporting a `ValueError` as `bad_settings` from the thread; validation stays synchronous | `select_ref` may download a docs voice (up to 60 s) and `handle()` runs on the event loop (final review fix) |
| server/voicebot/stt.py | comments and the preflight docstring: RealtimeSTT's transcription worker is a thread on Linux and a spawned child process on Windows | wording only (final review fix) |
| server/tests/test_bn_tts.py | `test_tts_ref_and_nfe_step_settings_reach_engine` waits for the tts_ref (applied off the caller's thread); new `test_tts_ref_download_does_not_block_handle` | tts_ref moved off the event loop |
