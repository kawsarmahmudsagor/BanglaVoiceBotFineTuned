# Bangla voice agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A standalone `voice-agent/` that is LocalVoiceAgent `19f8d29` speaking Bangla with the platform's fine-tuned Whisper and TTS models, with every fix from `model-specification/` applied.

**Architecture:** Copy the reference's `server/voicebot/`, tests, `web/` and scripts unchanged, then add Bangla adapters in `server/voicebot/bn/` and the few hooks the copied code needs (each listed in `voice-agent/PORTED.md`). STT stays RealtimeSTT + faster-whisper with the Whisper fixes P1–P7; TTS stays RealtimeTTS `TextToAudioStream` driving the existing `tts-playground` worker processes in the backend venvs.

**Tech Stack:** Python 3.12, FastAPI, RealtimeSTT / RealtimeTTS (fork pin `fd6bb52`), faster-whisper 1.2.1, CTranslate2 4.9.1, torch 2.7.1+cu128, llama-server (Docker), chromadb + sentence-transformers, transformers 5.23.0 (diarizer); React + Vite + vitest.

**Spec:** `docs/superpowers/specs/2026-12-02-voice-agent-design.md`

## Global Constraints

- Reference source: `C:\Users\BS23-DESKTOP-00038\Projects\LocalVoiceAgent` at commit `19f8d29d0144097d1441fb90a596cd783dc6e9b3`. Never modify that repo. Copy with plain file copies; record the commit in `voice-agent/PORTED.md`.
- Edit a copied file only where a hook is unavoidable. Every edit to a copied file (code or test) gets one row in `PORTED.md`: file, what changed, why.
- RealtimeSTT and RealtimeTTS: git dependencies `https://github.com/kawsarmahmudsagor/LocalVoiceAgent`, subdirectories `RealtimeSTT` / `RealtimeTTS`, rev `fd6bb52258a3154a20d75249ee803dcd99dc3df7`. Do not copy or edit their source.
- Pins: `faster-whisper==1.2.1`, `ctranslate2==4.9.1`, `torch==2.7.1` (cu128 index), Python `>=3.12,<3.13`.
- Runtime is the Linux VM only. Lock/install commands must work there (`environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'", "sys_platform == 'win32'"]` so tests also run on the Windows PC).
- Tests run with no GPU, network or models. Heavy imports (torch, faster_whisper, RealtimeSTT, RealtimeTTS, numpy-heavy model code) stay inside functions, as in the reference.
- Bangla only: STT `language="bn"`; TTS text through `app.core.text.bn_normalize(text, mode="tts")`.
- Whisper fixes are always on, with no switch: `MAX_LENGTH = 880`, `WINDOW_S = 10`, `RETRY_WINDOW_S = 5`, `OVERLAP_S = 1`, `MIN_TOK_PER_S = 12`, retry only if more tokens and compression ratio ≤ 2.4, VAD `min_silence_duration_ms=160`, `speech_pad_ms=400`; P7 `PAUSE_S = 0.3` (capped at 0.75 × turn-end silence), `MIN_CHUNK_S = 1.5`, `POLL_S = 0.1`, `VAD_PAD_MS = 100`.
- TTS stream kwargs: `minimum_sentence_length=10`, `fast_sentence_fragment=False`, `force_first_fragment_after_words=30`, `sentence_silence_duration=0`, `tokenize_sentences=textsplit.split` (from `tts-playground/textsplit.py`).
- The `tts-playground` worker scripts and their client/engine/protocol modules are reused, not copied or edited.
- Ports: API `8020`, Vite `5180`, llama-server `8091`, container `voice-agent-llama`.
- Slugs stay kebab-case (the reference's `SLUG_RE`). A scanned run's slug is its run id (`r-5af3e11f`); base slugs are `whisper-turbo-bn`, `indicf5`, `chatterbox-bangla`, `cosyvoice3-bengali`, `cosyvoice3-base`.
- Commit after each task with a conventional message ending in `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never commit `.env`.
- Every fix found during implementation that concerns model behaviour also goes in the matching `model-specification/` file.

## Review Focus

1. **A long Bangla turn (15–25 s) with pauses** must come back whole: P7 chunks plus the flush must not drop the phrase after a pause or duplicate words at a forced cut. Pinned by Task 3 `test_long_turn_chunks_join_without_loss_or_duplicates`.
2. **Barge-in while a P7 chunk decode is in flight**: the interrupting utterance must become the next turn's text, not be merged into or lost from the previous one. Pinned by Task 3 `test_new_recording_resets_streamer_state`.
3. **Switching TTS model while a reply is speaking**: the old worker must stop, the new one load, and no audio from the old worker reach the browser. Pinned by Task 5 `test_switch_stops_old_worker_and_drops_its_audio`.
4. **A run directory that is half-written or has an unexpected export** (training still running, export missing `manifest.json`, NeMo/Qwen3-ASR run) must not break the catalog or startup. Pinned by Task 4 `test_scan_skips_unfinished_and_unsupported_runs`.
5. **Startup with a default model slug that no longer exists** (run deleted): the server must fall back to the base entries, not to the reference's English `whisper-small-en`/`kokoro`. Pinned by Task 4 `test_startup_falls_back_to_base_entries`.

---

### Task 1: Scaffold `voice-agent/` from the reference

**Files:**
- Create: `voice-agent/` with `server/voicebot/**`, `server/tests/**`, `web/**` (no `node_modules`, no `dist`), `scripts/{install_system_deps.sh,setup_venv.sh,dev.sh,check_vm.sh,build_llama_image.sh,make_cert.sh}`, `bench/{sentences.txt,prompts.txt,conversation.md}`, `.env.example`, `.gitignore`, `assets/` (only what copied code or tests reference) — all copied from the reference at `19f8d29`.
- Create: `voice-agent/PORTED.md`, `voice-agent/scripts/test.sh`
- Modify (copied): `voice-agent/server/pyproject.toml`, `voice-agent/scripts/setup_venv.sh`

**Not copied** (ruling: they install or describe English engines the user excluded): `RealtimeSTT/`, `RealtimeTTS/`, `bench/pool.toml`, `bench/overrides.toml`, `bench/families/`, `scripts/bench_*.sh`, `scripts/*.ps1`, `run-local.bat`, `graphify-out/`, `docs/`, `server/voicebot/catalog.toml` (Task 4 writes a Bangla one). Tests that read an excluded file are adapted in Task 4/7, not here: mark them `@pytest.mark.skip(reason="… replaced in Task N")` and list them in `PORTED.md`.

**Interfaces:**
- Produces: package `voicebot` importable from `voice-agent/server`; `scripts/test.sh` runs `pytest` in `server/` and `npm test` in `web/`.

- [ ] **Step 1:** Copy the files. Write `PORTED.md` with the source repo, commit, date, the not-copied list above, and an empty "Edits to copied files" table (columns: File, Change, Why).
- [ ] **Step 2:** `server/pyproject.toml`: keep the reference's dependencies and extras; add `numpy` and `bangla-voice-backend` (path `../../backend`, editable) to the base deps, `[tool.uv] environments` as in Global Constraints, and `[tool.uv.sources]` for RealtimeSTT/RealtimeTTS at the pinned rev. Extras gain `runtime = ["RealtimeSTT[faster-whisper]", "RealtimeTTS[minimal]", "faster-whisper==1.2.1", "ctranslate2==4.9.1", "pyaudio>=0.2.14", "soundfile"]`.
- [ ] **Step 3:** `scripts/setup_venv.sh`: install torch 2.7.1 from the cu128 index, then `server[runtime,dev,rag,diarization]` (the vendored `-e RealtimeSTT …` lines become the git deps), keep the NLTK punkt_tab and CUDA checks. Drop the gitleaks hook line (this repo has its own hooks setup). `scripts/test.sh`: `cd server && uv run --extra dev pytest -q`, then `npm --prefix web test -- --run`.
- [ ] **Step 4:** Run `cd voice-agent/server && uv run --extra dev pytest -q` on the PC. Expected: the reference's tests pass except `test_catalog_toml_round_trips` (known Windows encoding issue, reference ENGINEERING.md §Status) and the tests skipped in Step 1. Record the counts in `PORTED.md`.
- [ ] **Step 5:** `npm --prefix voice-agent/web install && npm --prefix voice-agent/web test -- --run`. Expected: 48 passed.
- [ ] **Step 6:** Commit `feat(voice-agent): copy LocalVoiceAgent 19f8d29 as the base`.

### Task 2: Whisper fixes P1–P6 in the recorder

**Files:**
- Create: `voice-agent/server/voicebot/bn/__init__.py`, `voice-agent/server/voicebot/bn/whisper_fixes.py`
- Modify (copied): `voice-agent/server/voicebot/stt.py` (`make_recorder`)
- Test: `voice-agent/server/tests/test_bn_whisper_fixes.py`

**Interfaces:**
- Consumes: `stt-playground/whisper_chunking.py` as the source to port (`Window`, `_speech_regions`, `_quietest_split`, `plan_windows`, `join_overlap`, `_suspicious`, `_decode`, `transcribe`, `install`).
- Produces: `whisper_fixes.install() -> None` (idempotent; patches `faster_whisper.WhisperModel.__init__` to set `self.max_length = MAX_LENGTH` and routes `BatchedInferencePipeline.transcribe(vad_filter=True)` through the windowed `transcribe`); `plan_windows(audio, regions, window_s) -> tuple[list[Window], int]`; `join_overlap(prev: str, nxt: str, max_words: int = 8) -> str`; `WINDOWS_LOG: Path` (`voice-agent/logs/stt_windows.jsonl`); `read_windows_since(ts: float) -> list[dict]`; `recorder_kwargs(entry) -> dict` returning `{"language": entry.language or "bn", "ensure_sentence_ends_with_period": False, "beam_size": 5, "batch_size": 16}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_install_sets_max_length_880(fake_faster_whisper):        # fake module with WhisperModel / BatchedInferencePipeline
    whisper_fixes.install(); m = fake_faster_whisper.WhisperModel("x")
    assert m.max_length == 880
def test_install_is_idempotent(fake_faster_whisper):
    whisper_fixes.install(); whisper_fixes.install()
    assert fake_faster_whisper.WhisperModel("x").max_length == 880   # not double-wrapped
def test_windows_split_at_pause_and_cap_10s():
    # regions 0–6 s, 6.5–12 s, 13–16 s at 16 kHz -> windows end at pauses, none longer than 10 s
    ws, forced = plan_windows(audio, regions, 10.0)
    assert all((w.end - w.start) / 16000 <= 10.0 for w in ws) and forced == 0
def test_unbroken_speech_forced_split_overlaps_1s():
    ws, forced = plan_windows(audio_14s_one_region, [(0, 14 * 16000)], 10.0)
    assert forced == 1 and ws[1].overlap_prev and (ws[0].end - ws[1].start) == 16000
def test_join_overlap_drops_repeated_words():
    assert join_overlap("আমি আজ বাজারে গেলাম", "বাজারে গেলাম এবং ফিরলাম") == "আমি আজ বাজারে গেলাম এবং ফিরলাম"
def test_suspicious_flags_token_cap_and_low_rate():
    assert _suspicious(seg(tokens=438), 9.0, 440) == "token_cap"
    assert _suspicious(seg(tokens=20), 3.0, 440) == "low_rate"      # 6.7 tok/s < 12
    assert _suspicious(seg(tokens=60), 2.0, 440) is None            # under 2.5 s
def test_recorder_kwargs_bangla():
    kw = recorder_kwargs(entry(language=None))
    assert kw["language"] == "bn" and kw["ensure_sentence_ends_with_period"] is False
def test_make_recorder_uses_bangla_kwargs_and_installs_fixes(): # copied stt.make_recorder with a fake recorder_cls
    kw = captured_kwargs()
    assert kw["language"] == "bn" and kw["ensure_sentence_ends_with_period"] is False
def test_window_log_round_trip(tmp_path):
    # the decode in the child appends one JSON line; read_windows_since(ts) returns lines with ts >= ts
```

- [ ] **Step 2:** Run `uv run --extra dev pytest tests/test_bn_whisper_fixes.py -q`. Expected: FAIL (module not found).
- [ ] **Step 3:** Implement `whisper_fixes.py` by porting `whisper_chunking.py` with the constants from Global Constraints. The per-decode log (P6) appends to `WINDOWS_LOG` with `ts` (wall clock), `audio_s`, `window_s`, `token_cap`, `windows`, `forced_splits`, `retries` — the decode runs in RealtimeSTT's child process, so the parent reads it back with `read_windows_since`. In `stt.make_recorder`, call `whisper_fixes.install()` at module import (so the spawned child runs it) and merge `recorder_kwargs(final)` instead of the hard-coded `language="en"`. Add a `PORTED.md` row.
- [ ] **Step 4:** Run the new tests and the copied `test_stt*`/`test_session.py`. Expected: PASS (update a copied test only where it asserted `language="en"`; add a `PORTED.md` row).
- [ ] **Step 5:** Commit `feat(voice-agent): Whisper P1–P6 fixes in the recorder`.

### Task 3: P7 streaming decode in the listen loop

**Files:**
- Create: `voice-agent/server/voicebot/bn/stream.py`
- Modify (copied): `voice-agent/server/voicebot/session.py` (`_listen_loop`, `on_recording_start`), `voice-agent/server/voicebot/web.py` (`build_session` wiring)
- Test: `voice-agent/server/tests/test_bn_stream.py`

**Interfaces:**
- Consumes: `whisper_fixes.plan_windows`, `join_overlap`, `OVERLAP_S`, `WINDOW_S`, `_quietest_split` (Task 2); `stt-playground/live_stream.py` `TurnStreamer` as the source to port.
- Produces: `class StreamingTranscriber(silence_s: float, *, vad=None, frames=None)` with `on_recording_start(recorder) -> None`, `text(recorder) -> str`, `last_turn() -> dict` (`chunks`: list of `{start_s, end_s, reason, decode_ms, text}`, `flush_wait_ms`, `flush_decode_ms`, `fallback`: bool, `error`: str | None), `discard() -> None`. `vad` and `frames` are injectable for tests (default: silero via faster-whisper, `RealtimeSTT.core.recording_buffers.snapshot_frames`).

- [ ] **Step 1: Write the failing tests** (fake recorder with `is_recording`, `wait_audio()`, `perform_final_transcription(audio_bytes=…)` returning canned text per chunk, `transcribe()`; fake VAD regions):

```python
def test_chunk_committed_at_pause_after_min_chunk(): # 2 s speech, 0.4 s pause, more speech -> one chunk, reason "pause"
def test_no_chunk_before_1_5s():                      # 1.2 s speech + pause -> no chunk
def test_forced_chunk_after_10s_without_pause():      # reason "forced", next chunk starts 1 s earlier
def test_pause_capped_at_75_percent_of_silence():
    assert StreamingTranscriber(silence_s=0.3).pause_s == pytest.approx(0.225)
def test_text_flushes_only_the_rest():               # perform_final_transcription called for the rest only
def test_flush_skipped_when_rest_has_no_speech():
def test_chunk_periods_stripped_except_last():       # "এক." + "দুই." -> "এক দুই."
def test_failed_chunk_redecoded_in_flush():
def test_streamer_failure_falls_back_to_whole_turn():
    assert t.text(rec) == rec.whole_turn_text and t.last_turn()["fallback"] is True
def test_long_turn_chunks_join_without_loss_or_duplicates():  # 22 s turn, 2 pauses + 1 forced cut
def test_new_recording_resets_streamer_state():      # on_recording_start during an in-flight decode: next text() returns only the new utterance
def test_discard_drops_chunks():                     # rejected speaker: discard() then last_turn()["chunks"] == []
```

- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `stream.py` (port `TurnStreamer`; partial-word duplicate check from whisper-specs P7). Hook: in `session._listen_loop` replace `text = recorder.text()` with `text = self.stt_stream.text(recorder)` when `self.stt_stream` is set (new optional `VoiceSession` kwarg `stt_stream=None`, so copied tests keep the old path); chain `self.stt_stream.on_recording_start(self.audio.recorder)` at the start of `on_recording_start`; call `discard()` where the diarization check rejects a turn. `build_session` creates `StreamingTranscriber(s.stt_silence_sec)`. Add `PORTED.md` rows.
- [ ] **Step 4:** Run new tests + copied `test_session.py`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(voice-agent): P7 streaming decode while the user speaks`.

### Task 4: Bangla catalog, run scanner, CT2 cache, rescan

**Files:**
- Create: `voice-agent/server/voicebot/catalog.toml`, `voice-agent/server/voicebot/bn/runs.py`, `voice-agent/server/voicebot/bn/ct2.py`
- Modify (copied): `catalog.py` (`Entry` gains `language: str | None = None`, `label: str | None = None`), `models.py` (`ModelManager.rescan`), `web.py` (catalog = base + runs; `POST /api/catalog/rescan`; startup fallback), `stt.py` (model path through `ensure_ct2`)
- Test: `voice-agent/server/tests/test_bn_runs.py`

**Interfaces:**
- Produces: `scan_runs(root: Path) -> list[Entry]`; `load_entries(catalog: Path, runs_root: Path) -> list[Entry]` (base first, then runs newest first, duplicates by slug dropped); `ensure_ct2(model: str, cache: Path) -> str` (CT2 dir as is; HF repo or HF dir converted once with `ctranslate2.converters.TransformersConverter`, quantization float16, copying `tokenizer.json`/`preprocessor_config.json` as `stt-playground` does); `ModelManager.rescan(entries: list[Entry]) -> None` (keeps current slugs that still exist); TTS entries have `engine="worker"`, `family` in `f5|chatterbox|cosyvoice`, `model` = export dir or repo id, `options = {"refs_dir": "<export>/refs"}` when present.
- Run detection rules (read the playgrounds' `registry.py` for the run-dir layout): finished = `export/manifest.json` exists; `ct2` → STT final entry (`faster_whisper`, device cuda, `compute_type float16`); `f5-ckpt`, `chatterbox-dir`, `cosyvoice-dir` → TTS; label like the playgrounds plus eval WER/CER from `eval/results.json`.
- `VOICE_RUNS_ROOT` (default `/srv/mlops/runs`), `VOICE_CT2_CACHE` (default `~/.cache/voice-agent/ct2`).

- [ ] **Step 1: Write the failing tests** on a fake runs tree in `tmp_path`:

```python
def test_scan_finds_each_export_type():   # ct2, f5-ckpt, chatterbox-dir, cosyvoice-dir -> 1 stt + 3 tts entries, slugs == run ids
def test_scan_skips_unfinished_and_unsupported_runs():  # no manifest, nemo export, qwen safetensors export, empty dir -> skipped, no exception
def test_label_carries_eval_metric():
    assert "WER 14.4%" in by_slug(entries)["r-5af3e11f"].label
def test_base_catalog_loads_five_bangla_entries():
    assert [e.slug for e in load_catalog(CATALOG)] == ["whisper-turbo-bn", "indicf5", "chatterbox-bangla", "cosyvoice3-bengali", "cosyvoice3-base"]
def test_entries_base_first_runs_newest_first():
def test_rescan_keeps_current_models():
def test_startup_falls_back_to_base_entries():   # STT_FINAL=r-gone -> whisper-turbo-bn, TTS_MODEL=r-gone -> indicf5
def test_ensure_ct2_passes_ct2_dir_through(tmp_path):     # dir with model.bin -> same path, converter not called
def test_ensure_ct2_converts_once(tmp_path):              # fake converter called once for two calls
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. `catalog.toml` base entries: `whisper-turbo-bn` (`mozilla-ai/whisper-large-v3-turbo-bn`, faster_whisper, cuda, float16, language bn), `indicf5` (`ai4bharat/IndicF5`, family f5), `chatterbox-bangla` (`BosonLab/chatterbox-bangla`), `cosyvoice3-bengali` (`kawshikbuet17/bengali-cosyvoice3-tts`), `cosyvoice3-base` (`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`). The startup fallback in `build_session` uses `whisper-turbo-bn` / `off` / `indicf5`. Copied tests that read the reference's catalog or English slugs are re-pointed to the new catalog (remove the Task 1 skips; `PORTED.md` rows).
- [ ] **Step 4:** Run new + copied `test_catalog.py`, `test_models.py`, `test_web.py`. Expected: PASS (except the known Windows round-trip test).
- [ ] **Step 5:** Commit `feat(voice-agent): Bangla catalog with fine-tuned runs and rescan`.

### Task 5: TTS through the playground workers

**Files:**
- Create: `voice-agent/server/voicebot/bn/playground.py`, `voice-agent/server/voicebot/bn/tts_worker.py`
- Modify (copied): `tts.py` (`make_tts` for `engine == "worker"`; Bangla warm-up phrase), `audio_io.py` (`play_kwargs` = the Global Constraints stream kwargs), `session.py` (settings commands `tts_ref`, `nfe_step`; `word_align` refused with reason `"word alignment does not support Bangla script"`), `web.py` (`GET /api/tts/refs`)
- Test: `voice-agent/server/tests/test_bn_tts.py`

**Interfaces:**
- Consumes: `tts-playground/client.py` (`WorkerClient`, `worker_command(family, repo)`, `WorkerError`), `engine.py` (`WorkerEngine`, `SentenceTiming`), `textsplit.split`, `registry.py` (`refs_for`, `doc_refs`, `fetch_ref`, `ref_wav`, `Ref`). `playground.py` puts `<repo>/tts-playground` on `sys.path` once and re-exports these.
- Produces: `class BanglaWorkerEngine(WorkerEngine)` whose `synthesize(text)` sends `bn_normalize(text, mode="tts").strip()` (skips empty) and whose `configure(ref_wav, ref_text, seed, nfe_step)` is the playground's; `make_worker_stream(entry, settings) -> TextToAudioStream`; `list_refs(entry, entries) -> list[dict]` (`{"id", "label", "wav", "text"}`; the run's own clip first, then dataset voices, docs voices; Chatterbox also `{"id": "builtin", …}`); `take_sentence_timings(engine) -> list[dict]` (`text`, `synth_ms`, `audio_s`, `first_chunk_ms`, `error`; clears the log).

- [ ] **Step 1: Write the failing tests** (fake `WorkerClient` yielding `("A", pcm)` and `("E", {...})` frames):

```python
def test_synthesize_sends_normalized_text():   # "৳৫০০ দিন" -> worker receives bn_normalize(..., mode="tts")
def test_blank_after_normalize_is_skipped():
def test_failed_sentence_logged_and_reply_continues():
def test_worker_crash_surfaces_tts_error():
def test_sentence_timings_taken_and_cleared():
def test_play_kwargs_bangla():
    assert play_kwargs(settings)["tokenize_sentences"] is textsplit.split and play_kwargs(settings)["sentence_silence_duration"] == 0
def test_refs_own_clip_first_and_builtin_for_chatterbox():
def test_tts_ref_and_nfe_step_settings_reach_engine():
def test_word_align_refused_for_bangla():
def test_switch_stops_old_worker_and_drops_its_audio():   # ModelManager.switch_tts with fake streams
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Worker command: `worker_command(entry.family, REPO)` with `REPO` = this repo's root (the backend venvs at `backend/workers/backends/<family>`). Worker log: `voice-agent/logs/tts-worker-<family>.log`. Defaults: `seed` 0, `nfe_step` 32, ref = first of `list_refs`. Warm-up phrase: `"নমস্কার।"`. Add `PORTED.md` rows.
- [ ] **Step 4:** Run new + copied `test_tts*`, `test_session.py`, `test_models.py`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(voice-agent): Bangla TTS through the playground workers`.

### Task 6: Turn record fields and GPU sampling

**Files:**
- Create: `voice-agent/server/voicebot/bn/record.py`
- Modify (copied): `session.py` (optional `record_extras: Callable[[], dict] | None` merged into the turn record next to `self.info`), `latency_report.py` (`--by` accepts the new fields), `web.py`
- Test: `voice-agent/server/tests/test_bn_record.py`

**Interfaces:**
- Consumes: `StreamingTranscriber.last_turn()` (Task 3), `read_windows_since` (Task 2), `take_sentence_timings` (Task 5), `ModelManager.current`.
- Produces: `class GpuSampler(interval_s: float = 1.0, *, query=None)` with `start()`, `stop()`, `latest() -> dict` (`gpu_mem_used_mb`, `gpu_util_pct`; empty dict when `nvidia-smi` is missing); `turn_extras(...) -> dict` with keys `stt_model`, `tts_model`, `tts_ref`, `nfe_step`, `stt_chunks`, `stt_flush_wait_ms`, `stt_flush_decode_ms`, `stt_fallback`, `stt_error`, `stt_windows`, `stt_retries`, `stt_audio_wav`, `tts_sentences`, `whisper_max_length` (880), `window_s` (10), plus the GPU fields.
- P6 audio: `turn_extras` writes `recorder.last_transcription_bytes` to `voice-agent/logs/audio/<UTC timestamp>.wav` (16 kHz) and records the path.

- [ ] **Step 1: Write the failing tests:**

```python
def test_turn_record_has_all_bn_fields():          # fake session parts -> every key above present
def test_stt_ms_spans_unchanged_names():           # the reference's span names still in the record
def test_turn_audio_written_as_16k_wav(tmp_path):
def test_gpu_sampler_without_nvidia_smi_returns_empty():
def test_latency_report_groups_by_stt_model_and_tts_model():
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement and wire in `build_session`. `PORTED.md` rows.
- [ ] **Step 4:** Run new + copied `test_session.py`, `test_latency_report.py`, `test_timing.py`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(voice-agent): Bangla turn record fields and GPU sampling`.

### Task 7: Bangla defaults, LLM container, RAG

**Files:**
- Modify (copied): `config.py` (defaults), `.env.example`, `llm/llama_server.py` (`CONTAINER` from setting `LLAMA_CONTAINER`, default `voice-agent-llama`), `rag/chunker.py` (`_SEPARATORS` gains `"। "` before `". "`), `web/vite.config.ts` + `web/src/devProxy.ts` (dev port 5180, API 8020), `scripts/dev.sh`
- Test: `voice-agent/server/tests/test_bn_defaults.py`

**Interfaces:**
- Produces defaults: `WEB_PORT=8020`, `LLAMA_PORT=8091`, `LLAMA_CONTAINER=voice-agent-llama`, `STT_FINAL=r-5af3e11f`, `STT_REALTIME=off`, `TTS_MODEL=r-238b721e`, `RAG_EMBEDDER=hf:BAAI/bge-m3`, `SYSTEM_PROMPT` = `DEFAULT_SYSTEM_PROMPT_BN` below, `LLM_MAX_TOKENS=256` (Task 9's check may change it), `VOICE_RUNS_ROOT=/srv/mlops/runs`. Kokoro-only settings stay (unused) so copied tests hold.

```python
DEFAULT_SYSTEM_PROMPT_BN = (
    "তুমি একজন বন্ধুসুলভ ভয়েস সহকারী। এক থেকে তিনটি ছোট, বলার মতো বাক্যে উত্তর দাও। শুধু বাংলা লিপিতে লেখো, "
    "ইংরেজি অক্ষর ব্যবহার করো না। তালিকা, মার্কডাউন, কোড বা ইমোজি ব্যবহার করো না। সংখ্যা, একক ও সংক্ষিপ্ত রূপ "
    "শব্দে লেখো, যেভাবে মুখে বলা হয়।"
)
```

- [ ] **Step 1: Write the failing tests:**

```python
def test_defaults_bangla():
    s = Settings.load(env={}, platform="linux")
    assert (s.web_port, s.llama_port, s.stt_final, s.stt_realtime, s.tts_model, s.rag_embedder) == \
           (8020, 8091, "r-5af3e11f", "off", "r-238b721e", "hf:BAAI/bge-m3")
    assert s.system_prompt == DEFAULT_SYSTEM_PROMPT_BN
def test_llama_container_name_from_setting():
def test_chunker_splits_bangla_danda():
    assert chunk_text("ক। খ। গ।", size=4, overlap=0) == ["ক।", "খ।", "গ।"]   # adapt to chunk_text's real signature
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement; update copied tests that asserted English defaults (`PORTED.md` rows).
- [ ] **Step 4:** Run the whole server suite and web suite. Expected: PASS (known Windows test excepted).
- [ ] **Step 5:** Commit `feat(voice-agent): Bangla defaults, own ports and llama container`.

### Task 8: Web UI changes

**Files:**
- Modify (copied): `web/src/components/SettingsPanel.tsx`, `web/src/protocol.ts`, `web/src/styles.css`, `web/src/call/call.css`, `web/index.html`, `web/call.html`
- Test: `web/src/components/SettingsPanel.test.tsx`

**Interfaces:**
- Consumes: `GET /api/tts/refs?slug=<tts slug>` → `[{id, label}]`; settings command keys `tts_ref` (id) and `nfe_step` (8–64); `POST /api/catalog/rescan` → new catalog list; `word_align` / `barge_in_mode: "words"` refusal reasons from `/api/config`.
- Produces: Settings gains "Reference voice" select, "F5 steps" number input (shown only when the TTS entry's family is `f5`), "Rescan runs" button; `words` barge-in option and word-alignment toggle disabled with the server's reason as title text; Bangla text in `Noto Sans Bengali` (Google Fonts link in both HTML files, `font-family` fallback chain in CSS).

- [ ] **Step 1: Write the failing tests:**

```tsx
it("lists reference voices for the TTS model and sends tts_ref")
it("shows F5 steps only for f5 models and sends nfe_step")
it("rescan replaces the model lists")
it("disables words barge-in and word alignment with the reason")
```

- [ ] **Step 2:** `npm --prefix voice-agent/web test -- --run`. Expected: FAIL.
- [ ] **Step 3:** Implement. `PORTED.md` rows.
- [ ] **Step 4:** Web suite and `npm --prefix voice-agent/web run build`. Expected: PASS, build succeeds.
- [ ] **Step 5:** Commit `feat(voice-agent): Bangla settings and font in the web UI`.

### Task 9: LLM Bangla check and Bangla benchmark data

**Files:**
- Create: `voice-agent/server/voicebot/bn/llm_check.py`, `voice-agent/bench/llm_prompts_bn.txt` (20 prompts), `voice-agent/bench/sentences.txt` (replaced with Bangla), `voice-agent/bench/prompts.txt` (replaced with Bangla)
- Modify (copied): `bench/run_tts.py`, `bench/run_stt.py`, `bench/matrix.py` only as needed to take entries from `load_entries` and the worker TTS engine
- Test: `voice-agent/server/tests/test_bn_llm_check.py`, adapted copied `test_bench_*.py`

**Interfaces:**
- Produces: `check_reply(text: str, tokens: int, max_tokens: int, vocab: set[str]) -> dict` (`tokens`, `hit_max_tokens`, `latin_chars` list, `missing_vocab` list after `bn_normalize(mode="tts")` and en/em dash → `, `); `python -m voicebot.bn.llm_check [--max-tokens N] [--vocab PATH]` sends each prompt through the configured backend, writes `logs/llm_check.jsonl` and a summary (median/max tokens, replies that hit the cap, replies with Latin letters, missing characters). Vocab default: `/srv/mlops/runs/r-238b721e/export/f5-ckpt/vocab.txt`.
- Prompts cover: greetings, a factual question, a how-to, numbers/dates/money (৳, %, times), a follow-up needing history, a request for a list (must answer without a list), an English-word-heavy topic (must stay in Bangla script).
- `bench/sentences.txt`: 20 Bangla sentences from `stt-playground/test_sentences_bn.txt` (TTS time to first audio). `bench/prompts.txt`: the prompts the reference uses for LLM timing, in Bangla.

- [ ] **Step 1: Write the failing tests:**

```python
def test_check_reply_flags_latin_and_cap():
    r = check_reply("আমি AI ব্যবহার করি", tokens=256, max_tokens=256, vocab=VOCAB)
    assert r["hit_max_tokens"] and r["latin_chars"] == ["A", "I"]
def test_check_reply_missing_vocab_after_normalize():   # "৳৫০০" normalized to words -> no ৳ or digits reported
def test_prompts_file_has_20_bangla_prompts():
def test_bench_runners_accept_worker_entries():
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run new + copied bench tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(voice-agent): Bangla LLM check and benchmark data`.

### Task 10: Docs, VM scripts, checks runbook

**Files:**
- Create: `voice-agent/README.md`, `voice-agent/docs/vm-checks.md`
- Modify: `voice-agent/PORTED.md` (final), `voice-agent/scripts/check_vm.sh` (also checks `backend/workers/backends/{f5,chatterbox,cosyvoice}/.venv` exist and `nvidia-smi` works), `README.md` (repo root: one line pointing at `voice-agent/`), `docs/superpowers/specs/2026-11-23-bangla-voice-mlops-design.md` (§8 header: "Superseded by 2026-12-02-voice-agent-design.md")

**Interfaces:** none (docs).

- [ ] **Step 1:** `README.md`: what it is, setup (`scripts/install_system_deps.sh`, `scripts/setup_venv.sh`, `cp .env.example .env`), run (`scripts/dev.sh`; production build), tunnel `ssh -L 8020:localhost:8020 -L 5180:localhost:5180 xr23@<vm-ip>`, settings, logs (`logs/turns.jsonl`, `logs/audio/`, `logs/stt_windows.jsonl`, worker logs), comparing with LocalVoiceAgent via `latency_report`.
- [ ] **Step 2:** `docs/vm-checks.md`: the spec §8 GPU checks in order (vmcheck; LLM check and the `LLM_MAX_TOKENS` decision; STT token-cap 224 vs natural end at 880, pause drop, no false retries, streaming latency on `stt-playground/logs/audio/20261127-054133-755.wav` and `20261127-055458-311.wav` copied to `voice-agent/bench/clips/`; TTS CER ≈ 0.05, trailing silence, first audio < ~2 s, vocab, one Chatterbox and one CosyVoice sentence; Bangla RAG retrieval with `BAAI/bge-m3` on 3 documents with known answers; WAV smoke turn) with the command and pass condition for each, then the user's tunnel checks.
- [ ] **Step 3:** Run `bash voice-agent/scripts/test.sh` (on the PC: the pytest and vitest parts). Expected: all pass (known Windows test excepted).
- [ ] **Step 4:** Commit `docs(voice-agent): README, VM checks, ported-code ledger`.

### Task 11 (user-gated, not for subagents): VM verification

Run only after the user says the GPU is free. Follow `voice-agent/docs/vm-checks.md` in order; stop at the first failure and report. Record numbers in the spec's results section and in `model-specification/` files where they concern a model.
