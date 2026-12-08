# YTDS ElevenLabs Voice TTS Dataset — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a second Studio source to `youtube-tts-dataset`: generate one clip per sheet line with an ElevenLabs cloned voice, check each clip with Scribe, and review and export it like YouTube clips. The first use is the prosody-first dataset `lina`, fed by two sheets.

**Architecture:** A dataset gets `kind` (`youtube` | `elevenlabs`). An ElevenLabs batch (one uploaded `.xlsx`) is a `videos` row with `origin="elevenlabs"`. It runs its own stage list (`parse, generate, prepare, check, transliterate`) in the existing `JobRunner`. Each line is a `clips` row, and every generated audio is a row in a new `takes` table. Review, stats and export reuse the clip machinery, with small branches for generated clips. The frontend adds a source choice when creating a dataset, a sheet import panel, an ElevenLabs step list, and a review card for generated clips.

**Tech Stack:** Python 3.12, FastAPI, SQLite, httpx, openpyxl, numpy/soundfile/soxr, pytest; React 18 + TypeScript + Vite, vitest + Testing Library.

**Spec:** `docs/superpowers/specs/2026-12-08-ytds-elevenlabs-tts-dataset-design.md` (§1.1 = the two input sheets and the credit plan)

**Deliberate deviations from the spec (all inside its intent):**
1. **Regenerate does not re-run transliterate.** Every take of a clip has the same `text_src`, so the machine Bangla text is computed once into a new column `text_auto`. `reset_text` restores `text_final = text_auto`.
2. **Files go under the existing per-video folder** `video_dir(data_dir, ds, batch)` = `var/videos/<ds>/<batch>/{sheet.xlsx, tts/, clips/}` (spec §2 wrote `var/<dataset>/<batch>`).
3. **Duplicates are checked twice:** in `parse` for the preview, and again in `generate` right before each line. Pilot lines generated after the parse are still skipped.
4. **The Generate step reuses `PrepareProgress`** through a `steps` prop. It is not a separate component.

## Global Constraints

- All work happens in worktree `.claude/worktrees/ytds-el-tts` on branch `feat/ytds-el-tts`. Never touch the live `var/` or port 8765. Dev runs use `YTDS_DATA_DIR=var-studio` and `YTDS_PORT=8766`.
- **No ElevenLabs call that costs credits** (TTS or Scribe, any key) in tests, checks or dev runs. Tests use `httpx.MockTransport` / mocked fetch. Browser checks use the fake server (Task 8). Free GETs (`/v2/voices`, `/v1/user/subscription`) hit the real API only if the user asks.
- Key values (`ELEVENLABS_TTS_KEY`, `ELEVENLABS_API_KEYS`) never appear in exceptions, logs, API responses or UI. `/api/settings` exposes only `tts.key_set: bool`.
- Existing YouTube flows are unchanged. The existing backend suite (368) and frontend suite (175) stay green.
- Values pinned by the spec:
  - mismatch flag: `cer > 0.15`;
  - minimum clip length: **1.0 s**;
  - end pause: exactly **0.3 s**;
  - lead-in: **50 ms**;
  - TTS concurrency: **2**;
  - retry waits: **1, 2, 4, 8 s**;
  - `similarity_boost 0.75`;
  - stability: Creative/Natural/Robust = **0.0/0.5/1.0** (default 0.5);
  - output format: `pcm_24000` with fallback `mp3_44100_128`;
  - `language_code`: `"bn"` (TTS), `"ben"` (Scribe);
  - models: `eleven_v3` | `eleven_v4`.
- Nothing is approved automatically. Only approved clips export. Clip ids are `<batch_id>_<idx:04d>`.
- UI copy: sentence case, plain verbs, buttons name their action, errors say what to fix. Strings the spec pins are quoted in the tasks.
- Commands: backend `cd youtube-tts-dataset/backend && uv run pytest <file> -q`; frontend `cd youtube-tts-dataset/frontend && npx vitest run <file>`.

## Review Focus

1. **Prices and order numbers.** Scribe writes `2450` where the line has `২৪৫০`. Expected: digits are unified before CER, so the line is **not** flagged. Test: Task 3 `test_tts_cer_unifies_digits`.
2. **App restart in the middle of `generate`.** Expected: the batch resumes, and lines that already have a take are **never** sent again, so no credits are spent twice. Test: Task 5 `test_generate_resume_after_restart_sends_only_pending`.
3. **The same `.xlsx` uploaded twice to one dataset.** Expected: 409 with the existing `video_id`, and no second batch. Test: Task 6 `test_sheet_upload_dedupes_same_file`.
4. **A credit cap smaller than the next line, with shorter lines later.** Expected: generation stops at the first line that doesn't fit (order kept) and pauses with `pause_reason="cap"`. A start whose cap is below the first pending line → 400. Tests: Task 5 `test_generate_stops_at_first_line_over_cap`, Task 6 `test_start_rejects_cap_below_first_line`.
5. **Sheets made by hand:** header cells with trailing spaces (`"ক্রেতা "`), an empty sheet, empty cells, an extra `source` column (both §1.1 sheets have one). Expected: the header is matched after `strip()`, an empty sheet contributes nothing, empty cells are skipped and extra columns ignored. A first row without both headers fails parse with a message naming the sheet. Test: Task 3 `test_parse_sheet_tolerates_hand_made_sheets`.

---

### Task 1: Settings, ElevenLabs base URL and store schema

**Files:**
- Modify: `youtube-tts-dataset/backend/ytds/config.py`, `ytds/pipeline/elevenlabs.py`, `ytds/store.py`, `ytds/pipeline/__init__.py`
- Test: `tests/test_store.py`, `tests/test_config.py`, `tests/test_elevenlabs.py`

**Interfaces:**
- Produces:
  - `Settings.elevenlabs_tts_key: str = ""` (env `ELEVENLABS_TTS_KEY`) and `Settings.elevenlabs_base_url: str = "https://api.elevenlabs.io"` (env `ELEVENLABS_BASE_URL`).
  - `ElevenLabsClient(..., base_url="https://api.elevenlabs.io")`, which posts to `f"{base_url}/v1/speech-to-text"`.
  - `ytds.pipeline.EL_STAGES = ("parse", "generate", "prepare", "check", "transliterate")` and `stages_of(video: dict) -> tuple[str, ...]` (`EL_STAGES` when `origin == "elevenlabs"`, else `STAGES`).
  - `Stage` gains the five names. `VideoStatus` gains `"paused"`.
  - New columns:

    | Table | Columns |
    |---|---|
    | datasets (via a new `_NEW_DATASET_COLS` in `_migrate`) | `kind TEXT DEFAULT 'youtube'`, `voice_id`, `voice_name`, `tts_model` |
    | videos (+ `VIDEO_COLS`) | `side`, `credit_cap INTEGER`, `chars_used INTEGER DEFAULT 0`, `stability REAL`, `pilot INTEGER DEFAULT 0`, `pause_reason`, `parent` |
    | clips (+ `CLIP_COLS`) | `text_src`, `text_auto`, `context_prev`, `conv`, `turn INTEGER`, `gen_state`, `gen_error`, `checked INTEGER` |

  - New table `takes(dataset_id, clip_id, take INTEGER, seed INTEGER, raw_file TEXT, wav_file TEXT, fmt TEXT, scribe_text TEXT, cer REAL, chars INTEGER, chosen INTEGER DEFAULT 0, created REAL, PRIMARY KEY(dataset_id, clip_id, take))`.
  - Store methods:
    - `create_dataset(name, speaker, *, kind="youtube", voice_id=None, voice_name=None, tts_model=None) -> str`
    - `add_take(ds, clip_id, *, seed, raw_file, fmt, chars) -> int`: the next take number; it becomes the only `chosen`.
    - `update_take(ds, clip_id, take, **fields)`, allowing `wav_file, scribe_text, cer`.
    - `takes(ds, clip_id) -> list[dict]`, ordered by take.
    - `chosen_take(ds, clip_id) -> dict | None`.
    - `choose_take(ds, clip_id, take) -> bool`.
    - `delete_video` also deletes the batch's takes (`clip_id LIKE '<video_id>_%'`).

- [ ] **Step 1:** Run `cd youtube-tts-dataset/backend && uv sync` and `cd ../frontend && npm ci`, then `uv run pytest -q` and `npx vitest run`. Expected: everything passes (baseline 368 / 175). Record the counts.
- [ ] **Step 2: Write the failing tests**
  - `test_migration_adds_tts_schema_to_old_db`: an old-schema DB with one dataset and one video → `kind == "youtube"`, `takes` exists with `chosen`, and `update_video(ds, vid, side="seller", chars_used=5)` works.
  - `test_takes_choose_and_delete`: `add_take` returns 1 then 2 and only 2 is chosen; `choose_take(...,1)` → only 1 chosen; `choose_take(...,9) is False`; `delete_video` → `takes(...) == []`.
  - `test_create_dataset_elevenlabs_fields`.
  - `test_stages_of`.
  - `test_config.py::test_tts_key_and_base_url_from_env`.
  - `test_elevenlabs.py::test_client_uses_base_url`: MockTransport sees `http://fake/v1/speech-to-text`.
- [ ] **Step 3:** Run these tests. Expected: FAIL.
- [ ] **Step 4:** Implement (`takes` in `_SCHEMA` with `IF NOT EXISTS`; columns through the `_migrate` loop).
- [ ] **Step 5:** Run the new tests, then the full backend suite. Expected: PASS.
- [ ] **Step 6: Commit:** `feat(ytds): schema and settings for ElevenLabs TTS batches`

### Task 2: ElevenLabs text-to-speech client

**Files:**
- Create: `youtube-tts-dataset/backend/ytds/pipeline/eltts.py`
- Test: `tests/test_eltts.py`

**Interfaces:**
- Consumes: `_detail` from `ytds.pipeline.elevenlabs`.
- Produces:
  - Exceptions: `TtsOutOfCredits`, `TtsKeyRejected`, `TtsFailed` (all `RuntimeError`).
  - `TtsResult(audio: bytes, fmt: str, cost: int)`, a dataclass.
  - `class TtsClient(key, base_url="https://api.elevenlabs.io", transport=None, sleep=time.sleep, timeout=120.0)` with:
    - `available: bool`;
    - `context_ok: bool` (starts True);
    - `fmt: str` (starts `"pcm_24000"`);
    - `voices() -> list[dict]`: `[{id, name, category, languages}]`, only `cloned`/`generated`, cloned first, then by name;
    - `subscription() -> dict`: `{remaining, limit, used, reset_unix, tier}`;
    - `speak(text, *, voice_id, model_id, seed, stability, context=None) -> TtsResult`.
  - Constants: `RETRY_WAITS = (1.0, 2.0, 4.0, 8.0)`, `FORMATS = ("pcm_24000", "mp3_44100_128")`, and `CONTEXT_FIELD`/`CONTEXT_MAX` taken from the current API reference (check it in the docs, which costs nothing, and record the URL in the module docstring).

- [ ] **Step 1: Write the failing tests** (MockTransport, recorded `sleep`)
  - `test_voices_filters_and_orders`
  - `test_subscription_remaining`: limit 30018, count 71 → `remaining == 29947`
  - `test_speak_sends_body_and_reads_cost`:
    - path `/v1/text-to-speech/VID`, query `output_format=pcm_24000`, header `xi-api-key`;
    - JSON `model_id`, `text`, `language_code == "bn"`, `seed`, `voice_settings == {"stability": 0.5, "similarity_boost": 0.75}`, and `CONTEXT_FIELD` cut to `CONTEXT_MAX`;
    - header `character-cost: 42` → `cost == 42`; without it, `cost == len(text)`.
  - `test_context_field_rejected_falls_back_once`: a 422 naming the field → resent without it, `context_ok is False`, and later calls send no context.
  - `test_pcm_refused_falls_back_to_mp3`: a 4xx mentioning the output format → resent as `mp3_44100_128`, `result.fmt` and `client.fmt` are mp3.
  - `test_out_of_credits`: 402, and 401 with `quota_exceeded`.
  - `test_key_rejected`: a plain 401.
  - `test_retries_then_fails`: 429/500/`ConnectError` → sleeps `[1, 2, 4, 8]`, then `TtsFailed`.
  - `test_unprocessable_text`: a 422 with another message → `TtsFailed` carrying the message.
  - `test_key_never_in_errors`
- [ ] **Step 2:** Run `uv run pytest tests/test_eltts.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement (redaction as in `ElevenLabsClient._redact`).
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(ytds): ElevenLabs text-to-speech client`

### Task 3: Sheet parsing, line normalization and CER

**Files:**
- Create: `ytds/pipeline/sheet.py`, `ytds/pipeline/ttscheck.py`
- Modify: `youtube-tts-dataset/backend/pyproject.toml` (add `"openpyxl"`), then `uv lock && uv sync`
- Test: `tests/test_sheet.py`, `tests/test_ttscheck.py`

**Interfaces:**
- Produces:
  - `HEADERS = {"customer": "ক্রেতা", "seller": "বিক্রেতা"}` and `class SheetError(ValueError)`.
  - `parse_sheet(path: Path, side: str) -> list[dict]`: rows `{conv, turn, text_src, context_prev, gen_state}` in sheet order then row order.
    - `conv` = the sheet title; `turn` = 1-based data row.
    - `text_src = normalize_line(cell)`.
    - Seller context = the customer cell in the same row. Customer context = the seller cell of the previous row, or None.
    - `gen_state = "skipped_cut"` when `is_cut`, else `"pending"`.
    - Columns after the two header columns are ignored.
  - `normalize_line(text) -> str`: trim and collapse whitespace; a `.` followed by whitespace or end and not between two digits becomes `।`; append `।` when the line does not end in `।?!`.
  - `is_cut(text) -> bool`: True iff the text contains the replacement character U+FFFD (`chr(0xFFFD)` in Python).
  - `dedupe_key(text) -> str`: `normalize_line` + casefold + collapsed whitespace.
  - `ttscheck.MISMATCH_CER = 0.15` and `ttscheck.tts_cer(src, heard) -> float`: normalize both (strip `।?!,.;:"'()—–-`, Latin digits → Bangla digits, casefold, remove spaces), then edit distance / `max(1, len(src_norm))`.

- [ ] **Step 1: Write the failing tests.** Type the Bangla characters directly in the test file.
  - `test_normalize_line`:

    | Input | Output |
    |---|---|
    | `"CityPack একটু compact."` | `"CityPack একটু compact।"` |
    | `"৬.৫ ফুট"` | `"৬.৫ ফুট।"` |
    | `"Bashundhara R/A-তে থাকি"` | `"Bashundhara R/A-তে থাকি।"` |
    | `"আছে?"` | unchanged |
    | `"  দুই   চুলা।  "` | `"দুই চুলা।"` |
    | `"জি, COD available. চাইলে bKash-এও দিতে পারেন।"` | `"জি, COD available। চাইলে bKash-এও দিতে পারেন।"` |

  - `test_parse_sheet_seller_and_customer`: a fixture workbook built with openpyxl (two sheets × 3 rows) checks the context rules and `conv`.
  - `test_parse_sheet_marks_cut_lines`: a cell containing `chr(0xFFFD)` → `skipped_cut`.
  - `test_parse_sheet_tolerates_hand_made_sheets` (Review Focus 5).
  - `test_parse_real_sheets`: skipped unless the files exist under `REPO_ROOT / "TTS-elevenlabs-data"`.
    - `lina_prosody_from_conversations_17k.xlsx`: 12 distinct `conv`, 282 rows, raw stripped seller chars 16,984.
    - `lina_prosody_written_9k.xlsx`: 9 `conv`, 280 rows, 8,876 chars.
  - `test_tts_cer_unifies_digits` (Review Focus 1): `tts_cer("মোট ২৪৫০ টাকা।", "মোট 2450 টাকা") == 0.0`.
  - `test_tts_cer_ignores_punct_and_case`: `tts_cer("CityPack আছে।", "citypack আছে") == 0.0`.
  - `test_tts_cer_counts_skipped_words`: `tts_cer("আমি আজ বাজারে যাব।", "আমি যাব") > 0.15`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement (`openpyxl.load_workbook(path, read_only=True, data_only=True)`).
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(ytds): parse conversation sheets and score TTS clips`

### Task 4: Take preparation (trim and end pause)

**Files:**
- Create: `ytds/pipeline/ttsprep.py`
- Test: `tests/test_ttsprep.py`

**Interfaces:**
- Produces:
  - Constants: `OUT_SR = 24000`, `LEAD_S = 0.05`, `END_PAUSE_S = 0.3`, `MIN_CLIP_S = 1.0`.
  - `decode(raw: bytes, fmt: str) -> tuple[np.ndarray, int]`: `pcm_24000` is little-endian int16 mono at 24 kHz; mp3 goes through `soundfile`, with `librosa.load` as the fallback.
  - `prepare_take(raw, fmt, out_wav: Path) -> float`: 24 kHz mono PCM_16, returns seconds.
    - Speech = 10 ms frames with RMS ≥ `max(10**(-50/20), peak_rms * 10**(-35/20))`.
    - Keep `[max(0, first - LEAD_S), last_end]`, append exactly `END_PAUSE_S` of zeros, 10 ms fade-in.
    - No speech → `ValueError("no speech")`. Resample with `soxr`.

- [ ] **Step 1: Write the failing tests**
  - `test_prepare_trims_lead_and_sets_exact_tail`: 0.8 s silence + 1.5 s tone + 0.9 s silence → duration 1.85 ± 0.011, last 0.3 s zeros, onset within 0.06 s.
  - `test_prepare_resamples_mp3_path`: output sample rate 24000.
  - `test_prepare_silence_raises`.
  - `test_pcm_decode`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(ytds): trim generated takes and set the 0.3 s end pause`

### Task 5: Runner stages for ElevenLabs batches

**Files:**
- Create: `youtube-tts-dataset/backend/ytds/eltts_runner.py` (mixin `ElevenLabsStages`)
- Modify: `ytds/runner.py`
- Test: `tests/test_runner_el.py` (reuse `FakeBus`, `FakeGpu`, `Fakes`, `stages_for` from `test_runner.py`)

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces:
  - `class BatchPaused(Exception)` with `reason`: `"cap"` | `"credits"` | `"key"`.
  - `JobRunner(store, bus, gpu, llm, settings, stages=None, tts_factory=None)`.
    - Default factory: `TtsClient(settings.elevenlabs_tts_key, settings.elevenlabs_base_url)`.
    - `self.eleven` is built with `base_url=settings.elevenlabs_base_url`.
  - `class JobRunner(ElevenLabsStages)` gains:
    - `_stage_parse`, `_stage_generate`, `_stage_prepare`, `_stage_check`, `_stage_transliterate`;
    - `start_batch(ds, vid)`: status `queued`, `pause_reason=None`, enqueue;
    - `resume_batch(ds, vid, credit_cap: int | None)`: optionally sets the cap, unmarks generate/prepare/check/transliterate, then `start_batch`;
    - `regenerate_clip(ds, clip_id, reset_text: bool) -> dict`.
  - Paths:
    - `sheet_path = video_dir(...)/"sheet.xlsx"`;
    - raw take `video_dir(...)/"tts"/f"{safe(conv)}_{turn}_t{take}.{pcm|mp3}"`;
    - prepared `video_dir(...)/"clips"/f"{safe(conv)}_{turn}_t{take}.wav"`;
    - `safe` replaces `[^\w\-]` with `_`.
  - Runner changes:
    - `_next_step` and `_ready` use `stages_of(video)`.
    - `"transliterate"` is added to `GPU_STAGES` and `LLM_STAGES`; the other EL stages run in the pool.
    - `_run_step` catches `BatchPaused` before the generic handler: status `paused` + `pause_reason`, publishes `{"type": "paused", "reason"}`, no stage mark.
    - After `parse`, a batch with `credit_cap` NULL moves to `awaiting_cut` and publishes `awaiting_cut`.
    - `start()` leaves `paused` alone.
    - `retry()` on an EL batch whose next step is `generate` calls `resume_batch(ds, vid, None)`.
- Stage rules:
  - **parse:** `parse_sheet(sheet_path, side)` → `replace_clips` (ids `f"{vid}_{i:04d}"`, `idx=i`, `status=None`, `start_s=end_s=0`). Lines whose `dedupe_key` matches a `done` clip of another batch, or an earlier line in this batch, → `skipped_dup`. `SheetError` fails the stage with its message.
  - **generate:**
    - Uses `tts_factory()`.
    - Pending lines run in `idx` order: re-check dup (deviation 3), then reserve the line's length under a lock. Stop submitting at the first line where `chars_used + reserved + len > credit_cap`.
    - `ThreadPoolExecutor(max_workers=2)` → `speak(text_src, voice_id, model_id=ds.tts_model, seed=random.randrange(2**31), stability, context=context_prev)`.
    - Each success writes the raw file, calls `add_take`, sets `gen_state="done"`, adds cost to `chars_used` (persisted per line), and calls `progress(done, total, chars_used=..., credit_cap=...)`.
    - `TtsFailed` → `failed` + `gen_error`.
    - `TtsOutOfCredits`/`TtsKeyRejected` → finish in-flight lines, then `BatchPaused("credits"/"key")`.
    - Stopped by the cap with pending lines left → `BatchPaused("cap")`.
  - **prepare:** chosen takes without `wav_file` → `prepare_take` → `update_take(wav_file)`, `end_s`. Duration < 1.0 or `ValueError` → `dropped`/`length` (`gen_error="no speech"` for the latter).
  - **check:**
    - `self.eleven.transcribe(16 kHz FLAC of the wav)`, joining word texts → `tts_cer` → `update_take(scribe_text, cer)`.
    - Clip fields: `text_a`, `cer`, `checked=1`, and `flagged/mismatch` if `cer > 0.15`, else `needs_review`.
    - `ElevenLabsExhausted` → `not_checked` for this clip and all remaining ones, and the stage completes.
    - `ElevenLabsFailed` → `not_checked` for that clip.
  - **transliterate:** every clip with `text_src` → `self.stages.transliterate([...], self.llm)` → `text_auto`. `text_final = text_auto` only where `text_final` is NULL. A guard failure → `flag="script_guard"` unless the flag is already `mismatch`.
  - `_finalize` marks the batch `done`.
- `regenerate_clip`:
  1. new client;
  2. `speak` with a new seed;
  3. `add_take`;
  4. `prepare_take`;
  5. single-clip check;
  6. the clip follows the new take (`end_s`, `text_a`, `cer`, `flag`, `status`, `gen_state="done"`);
  7. `chars_used += cost`;
  8. `reset_text` → `text_final = text_auto`.

  It runs in the caller's thread inside `_guarded(ds, vid, "regenerate", ...)`. Credit and key errors propagate without touching the clip.

- [ ] **Step 1: Write the failing tests.** Use `FakeTts` (records calls, returns 1.2 s of int16 tone, scriptable per text) and a Scribe stub on `runner.eleven`.
  - `test_el_batch_runs_its_own_stages` (a YouTube video in the same dataset still runs `STAGES`)
  - `test_parse_then_awaits_start`
  - `test_generate_stops_at_first_line_over_cap` (Review Focus 4): lengths 10, 50, 5 with cap 20 → only line 1, `paused/cap`, `chars_used == 10`
  - `test_generate_resume_after_restart_sends_only_pending` (Review Focus 2)
  - `test_out_of_credits_pauses_and_resume_continues`
  - `test_failed_line_does_not_stop_batch`
  - `test_dup_lines_skipped_and_free`
  - `test_prepare_drops_short_clips`
  - `test_check_flags_mismatch_and_not_checked`
  - `test_transliterate_fills_text_auto_and_keeps_edits`
  - `test_regenerate_adds_take_and_keeps_text`
  - `test_regenerate_out_of_credits_leaves_clip`
- [ ] **Step 2:** Run `uv run pytest tests/test_runner_el.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `tests/test_runner_el.py` and `tests/test_runner.py`. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(ytds): runner stages for ElevenLabs batches`

### Task 6: Batch API (datasets, voices, sheets, plan, start, resume)

**Files:**
- Create: `ytds/api/elevenlabs.py`
- Modify: `ytds/api/__init__.py`, `ytds/api/jobs.py`, `ytds/api/studio.py`, `ytds/api/settings.py`, `tests/test_api.py` (`FakeRunner` gains `start_batch`, `resume_batch`, `regenerate_clip`)
- Test: `tests/test_el_api.py`

**Interfaces:**
- Consumes: `TtsClient` (from settings, or `app.state.tts_factory` when set), `parse_sheet`, and the Task 5 runner methods.
- Produces (errors use `detail: {error, ...}`):

  | Endpoint | Behaviour |
  |---|---|
  | `POST /api/datasets` | Gains `kind` (default `youtube`), `voice_id`, `voice_name`, `tts_model` (`eleven_v3` \| `eleven_v4`). For elevenlabs: urls empty; voice_id and tts_model required (422); no key → 400 `tts_key_missing`. |
  | `GET /api/elevenlabs/voices`, `GET /api/elevenlabs/subscription` | Missing key → 400 `tts_key_missing`; rejected → 400 `tts_key_rejected`. Both messages name `ELEVENLABS_TTS_KEY`. |
  | `POST /api/datasets/{ds}/studio/sheets?filename=&side=seller\|customer` | Raw body streamed like `upload`; id `"sheet_" + sha1[:11]`; stored as `sheet.xlsx`; `add_video(origin="elevenlabs", source="sheet", status="queued")`, title, side; enqueue; `{"video_id"}`. Duplicate → 409 with `video_id`. Non-`.xlsx` → 400. |
  | Kind guards | `studio/videos` and `studio/upload` on elevenlabs, and `studio/sheets` on youtube → 400 `wrong_dataset_kind`. |
  | `GET …/videos/{vid}/plan` | Live: `{conversations: [{conv, lines, chars, dup, cut}], lines, chars, pilot: {conv, lines, chars}}`, counting pending non-dup lines. 409 until parse is done. |
  | `POST …/videos/{vid}/start` | For elevenlabs batches (dispatch on `origin`; YouTube keeps `StartBody`). Body `{credit_cap: int, stability: 0.0\|0.5\|1.0, pilot: bool=false}`, status `awaiting_cut` required. Cap clamped to `subscription().remaining`; cap below the first pending line → 400 `cap_below_first_line`. `pilot` → new batch `f"{vid}-pilot"` (`pilot=1`, `parent=vid`, title + " (pilot)") with the first conversation's rows re-indexed and `parse` marked done, then `start_batch`; the parent stays `awaiting_cut`. Returns `{video_id, credit_cap}`. |
  | `POST …/videos/{vid}/resume` | Body `{credit_cap?}`; needs `paused` or `failed` (409 otherwise); same clamp → `resume_batch`. |
  | `GET /api/settings` | Gains `tts: {key_set, model_choices: ["eleven_v3","eleven_v4"]}`. |
  | `GET …/studio/videos` | Includes elevenlabs rows: `source: "sheet"`, `stages` via `stages_of`, `tts: {side, credit_cap, chars_used, pause_reason, pilot, parent, lines: {total, done, failed, skipped}}` (null for YouTube). `GET /api/datasets/{id}` stages use `stages_of`. |

- [ ] **Step 1: Write the failing tests**
  - `test_create_elevenlabs_dataset_requires_voice_and_key`
  - `test_voices_and_subscription_routes` (+ missing-key message)
  - `test_sheet_upload_creates_batch_and_enqueues`
  - `test_sheet_upload_dedupes_same_file` (Review Focus 3)
  - `test_wrong_kind_refused_both_ways`
  - `test_plan_counts_and_pilot`
  - `test_start_clamps_cap_and_calls_runner`
  - `test_start_rejects_cap_below_first_line` (Review Focus 4)
  - `test_start_pilot_splits_first_conversation`
  - `test_resume_requires_paused`
  - `test_settings_reports_tts_key_set_without_key`
  - `test_studio_list_includes_batches_with_tts_block`
  - `test_get_dataset_stages_use_batch_list`
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `tests/test_el_api.py`, `tests/test_studio_api.py` and `tests/test_api.py`. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(ytds): API for ElevenLabs datasets, sheets and batches`

### Task 7: Clip API and export for generated clips

**Files:**
- Modify: `ytds/api/review.py` (`clip_audio`), `ytds/api/studio.py` (`video_clips`), `ytds/api/elevenlabs.py`, `ytds/exporter.py`
- Test: `tests/test_el_api.py`, `tests/test_exporter.py`

**Interfaces:**
- Produces:

  | Endpoint / function | Behaviour |
  |---|---|
  | `GET …/clips/{id}/audio` | For `text_src` clips: `_write_slice` over the chosen take's `wav_file` (trim works the same way); no wav → 404 `"take not prepared yet"`. |
  | `GET …/videos/{vid}/clips` | Generated clips add `takes: [{take, seed, chosen, cer}]`. |
  | `POST …/clips/{id}/regenerate` | Body `{reset_text=false}`. `TtsOutOfCredits` → 402 `out_of_credits`; `TtsKeyRejected` → 400 `tts_key_rejected`; non-generated clip → 400. Returns the clip with `takes`. |
  | `POST …/clips/{id}/take` | Body `{take}` → `choose_take`; `end_s`, `text_a`, `cer`, `flag` follow the take; the trim is cleared; unknown → 404. |
  | `exporter._render` | For `text_src` clips: the chosen take's wav → `process_tts(y, sr, [(start_s, end_s)], pad_s=0.0, out_sr=OUT_SR)`. |
  | `curation.json` | When `kind == "elevenlabs"`: `source: "elevenlabs"`, `synthetic: true`, `tts: {model, voice_id, voice_name}`, `clips: [{id, conv, turn, take, seed, stability, text_src, scribe_cer, checked}]`. YouTube exports unchanged. |

- [ ] **Step 1: Write the failing tests**
  - `test_clip_audio_serves_chosen_take`
  - `test_choose_take_moves_clip_fields`
  - `test_regenerate_route_maps_errors`
  - `test_export_generated_clip_keeps_end_pause`: last 0.25 s silent (`|x| < 1e-3`), and `metadata.csv` text = `text_final`
  - `test_export_curation_marks_synthetic`
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run these tests, then the full backend suite. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(ytds): review audio, takes, regenerate and export for generated clips`

### Task 8: Fake ElevenLabs server for browser checks

**Files:**
- Create: `ytds/devtools/__init__.py`, `ytds/devtools/fake_elevenlabs.py`
- Test: `tests/test_fake_elevenlabs.py`

**Interfaces:**
- Produces: `app: FastAPI` and `python -m ytds.devtools.fake_elevenlabs --port 8799`.
  - `GET /v2/voices`: `{"voice_id": "fake_lina", "name": "Lina_ATN_news (fake)", "category": "cloned"}` plus one premade voice.
  - `GET /v1/user/subscription`: `character_limit 30018`, `character_count` = the total served so far.
  - `POST /v1/text-to-speech/{id}`: pcm_24000 tone of `max(0.5, 0.07 × len(text))` s, with header `character-cost`. Texts containing `FAIL` → 500. Above `FAKE_EL_CREDITS` (env) → 402 `quota_exceeded`.
  - `POST /v1/speech-to-text`: words of the last synthesized text.
  - Prints `FAKE ElevenLabs — no real credits used` on start.
- [ ] **Step 1: Write the failing test:** `test_fake_server_end_to_end_with_clients` drives `TtsClient` and `ElevenLabsClient` through `starlette.testclient.TestClient(app)` as the transport (`base_url="http://testserver"`): voices, cost header, and 402 after credits.
- [ ] **Step 2:** Run the test. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the test. Expected: PASS.
- [ ] **Step 5: Commit:** `test(ytds): fake ElevenLabs server for credit-free browser checks`

### Task 9: Frontend types, API, step lists and the New dataset popover

**Files:**
- Modify: `youtube-tts-dataset/frontend/src/types.ts`, `src/api.ts`, `src/studio/steps.ts`, `src/studio/StepHeader.tsx`, `src/studio/TopBar.tsx`, `src/studio/StudioApp.tsx`
- Test: `src/__tests__/steps.test.ts`, `src/__tests__/NewDataset.test.tsx` (new)

**Interfaces:**
- Produces:
  - **Types:**
    - `EL_STAGES`, with `Stage` = YouTube stages | EL stages;
    - `VideoStatus` + `"paused"`;
    - `DatasetKind`, and `Dataset` + `kind`, `voice_id`, `voice_name`, `tts_model`;
    - `StudioVideo.source` + `"sheet"`, and `StudioVideo.tts: TtsBatch | null`;
    - `TtsBatch`, `Voice`, `Subscription`, `SheetPlan`, `Take`;
    - `Clip` gains the optional generated fields and `takes`;
    - `ClipFlag` + `"mismatch" | "not_checked" | "script_guard"`;
    - `AppSettings.tts`.
  - **API:**
    - `getVoices`, `getSubscription`;
    - `uploadSheet(id, file, side, onProgress)`, reusing the XHR upload helper;
    - `getPlan`, `startBatch`, `resumeBatch`;
    - `regenerateClip(id, clipId, resetText)`, `chooseTake`.
  - **Steps:**
    - `stepOrder(kind)`: YouTube keeps six steps; elevenlabs = `["import","generate","review","export"]`; `STEP_LABEL.generate = "Generate"`.
    - `studioStep(video, uploading, view, wantExport, kind="youtube")` for elevenlabs:
      - no video, uploading, `awaiting_cut`, or queued/running before parse is done → `import`;
      - queued/running/paused/failed/skipped → `generate`;
      - done → review/export.
  - **TopBar** `onCreateDataset(body: NewDatasetBody)` with `NewDatasetBody = {name, speaker, kind, voice_id?, voice_name?, tts_model?}`. The popover:
    - **Source** radios: *YouTube / local video* (default), *ElevenLabs voice*;
    - for ElevenLabs, **Voice** (from `getVoices()`) and **Model** (`eleven_v3` default, `eleven_v4`);
    - on a voices error, the text `Set ELEVENLABS_TTS_KEY in youtube-tts-dataset/.env and restart.` and a disabled Create.
- [ ] **Step 1: Write the failing tests**
  - steps: `stepOrder("elevenlabs")` and the `studioStep` table.
  - `NewDataset.test.tsx`: ElevenLabs submits `{kind: "elevenlabs", voice_id: "fake_lina", voice_name: "Lina_ATN_news (fake)", tts_model: "eleven_v3"}`; a voices 400 shows the exact key message and disables Create; YouTube submits as before.
- [ ] **Step 2:** Run these tests. Expected: FAIL.
- [ ] **Step 3:** Implement (`createNew` passes the body with `urls: "", allow_empty: true`; `StepHeader` receives `stepOrder(dataset.kind)`).
- [ ] **Step 4:** Run the full `npx vitest run` and `npm run typecheck`. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(ytds-ui): ElevenLabs dataset kind, voice picker and step list`

### Task 10: Frontend sheet import, generate progress and rail

**Files:**
- Create: `src/studio/SheetImport.tsx`
- Modify: `src/studio/progressModel.ts`, `src/studio/PrepareProgress.tsx`, `src/studio/VideoRail.tsx`, `src/studio/StudioApp.tsx`, `src/useJobEvents.ts`
- Test: `src/__tests__/SheetImport.test.tsx` (new), `src/__tests__/PrepareProgress.test.tsx`, `src/__tests__/Studio.test.tsx`

**Interfaces:**
- Produces:
  - `EL_PROGRESS_STEPS`: Read sheet `["parse"]` w5 · Generate `["generate"]` w70 · Prepare `["prepare"]` w5 · Scribe check `["check"]` w15 · Bangla script `["transliterate"]` w5. The progress functions take `steps`.
  - `<SheetImport datasetId video onUploaded onStarted>`:
    - **No batch:** a drop zone for `.xlsx` and a **Side** toggle (*Seller (বিক্রেতা)* default / *Customer*).
    - **`awaiting_cut`:**
      - the conversation table (sheet, lines, characters, duplicates, cut-off);
      - `N lines · M characters planned`;
      - `Credits left: R · resets <date>`;
      - **Credit cap** (default `min(M, R)`, max R);
      - the warning `Generation stops after about K lines.` when M > cap;
      - **Stability** (Creative / Natural / Robust);
      - **Generate pilot (P credits)** and **Generate all (M credits)**.
    - **A done pilot** (`tts.pilot === 1`) shows **Generate all with these settings**, which starts `tts.parent`.
  - `PrepareProgress` gets `steps` and `onResume(cap?)`. Paused messages:

    | Reason | Text |
    |---|---|
    | cap | `Credit cap reached.` |
    | credits | `Out of ElevenLabs credits.` |
    | key | `Key rejected: check ELEVENLABS_TTS_KEY.` |

    It also shows an editable cap and **Resume**. The Generate sub-bar reads `done / total lines · used / cap credits`.
  - **VideoRail** for elevenlabs: a sheet icon, the title, `done / total lines`, an amber `Paused` badge, and an add control that uploads sheets.
- [ ] **Step 1: Write the failing tests**
  - `SheetImport.test.tsx`:
    - plan rendering;
    - cap clamp and warning;
    - the pilot and all buttons send `{credit_cap, stability: 0.5, pilot}`;
    - Customer side → `side=customer`;
    - the "Generate all with these settings" path.
  - `PrepareProgress.test.tsx`: EL steps; the three paused messages; Resume with the edited cap.
  - `Studio.test.tsx`: an elevenlabs dataset → four steps and SheetImport; a running batch → Generate; done → Review.
- [ ] **Step 2:** Run these tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full `npx vitest run` and `npm run typecheck`. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(ytds-ui): sheet import, generate progress and batch rail`

### Task 11: Frontend review card for generated clips

**Files:**
- Create: `src/components/GeneratedCard.tsx`
- Modify: `src/components/StudioReview.tsx`
- Test: `src/__tests__/GeneratedCard.test.tsx` (new), `src/__tests__/StudioReview.test.tsx`

**Interfaces:**
- Consumes: `wordDiff` and the trim/waveform pieces from `ReviewCard.tsx`; `regenerateClip`, `chooseTake`, `patchClip`.
- Produces: `<GeneratedCard clip datasetId onApprove onReject onChanged>`:
  - waveform and trim;
  - `Customer: "<context_prev>"`;
  - editable **Dataset text** (autosaved);
  - read-only **Original line**;
  - **What Scribe heard** with `wordDiff(text_src, text_a)` (missing words struck through, extra words underlined) and `CER n%`;
  - badges *Mismatch* / *Not checked* / *Script guard* / *Failed* (+ `gen_error`);
  - **Regenerate (N credits)** with `window.confirm("Regenerate this line for N credits? R credits left.")`, plus a `Reset text from new take` checkbox;
  - a take switcher `Take i of n` with ← → and **Use this take**;
  - `StudioReview` for generated batches: filters All / Needs review / Mismatch / Failed / Approved / Rejected, with mismatch sorted first.
- [ ] **Step 1: Write the failing tests**
  - `GeneratedCard.test.tsx`:
    - the diff marks a missing word;
    - each badge shows;
    - regenerate confirms and sends `resetText`;
    - a 402 shows `Out of ElevenLabs credits.`;
    - the take switcher calls `chooseTake`;
    - approve sends the edited text.
  - `StudioReview.test.tsx`: the new filters, and mismatch first.
- [ ] **Step 2:** Run these tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full `npx vitest run` and `npm run typecheck`. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(ytds-ui): review card for generated clips with takes and regenerate`

### Task 12: Design pass and credit-free browser check

**Files:**
- Modify: `src/styles/studio.css`, `src/styles/components.css` and the Task 9–11 components, as the design review asks
- Create: `youtube-tts-dataset/docs/elevenlabs-tts.md` (key, dataset, sheets, pilot, resume, fake server), linked from `youtube-tts-dataset/README.md`

- [ ] **Step 1:** Invoke the `frontend-design` skill, then `ui-ux-pro-max`. Write the token/layout plan for the three new surfaces (sheet import, paused generate, generated card) inside the existing night-edit-suite tokens (marigold accent, no new palette), review it against the brief, and apply it.
- [ ] **Step 2:** Run `uv run python -m ytds.devtools.fake_elevenlabs --port 8799`. Then `npm run build` and start the app with process env `ELEVENLABS_TTS_KEY=fake ELEVENLABS_API_KEYS=fake ELEVENLABS_BASE_URL=http://127.0.0.1:8799 YTDS_DATA_DIR=var-studio YTDS_PORT=8766`. Check the fake banner. Process env beats `.env` (see `load_settings`).
- [ ] **Step 3:** At `http://127.0.0.1:8766/studio`:
  1. create dataset `lina` (ElevenLabs, fake voice);
  2. upload `TTS-elevenlabs-data/lina_prosody_written_9k.xlsx`; the plan shows 9 sheets / 280 lines / 8,876 chars;
  3. run the pilot;
  4. Generate all with `FAKE_EL_CREDITS` low → paused with *Out of ElevenLabs credits.*;
  5. raise the credits, Resume until done;
  6. upload `lina_prosody_from_conversations_17k.xlsx` as the second batch; its plan shows 282 lines minus any duplicates against batch 1;
  7. review a mismatch (a small sheet with a `FAIL` line), regenerate, switch takes, approve 3 clips, export.

  Screenshot import, generating, paused, review and export; fix and re-shoot against the design plan.
- [ ] **Step 4:** Confirm the export: `metadata.csv` with Bangla-script text, `curation.json` with `synthetic: true`, and a wav whose last 0.25 s is silent.
- [ ] **Step 5:** Run the full backend `uv run pytest -q`, the frontend `npx vitest run` and `npm run typecheck`. Expected: PASS, with counts ≥ baseline + new.
- [ ] **Step 6:** `git status` shows only the intended files (`var-studio` ignored).
- [ ] **Step 7: Commit:** `feat(ytds-ui): design pass for ElevenLabs flow; docs`
