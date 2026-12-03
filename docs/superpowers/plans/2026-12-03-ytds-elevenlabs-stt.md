# YTDS ElevenLabs STT provider — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** an "STT model provider" setting. With ElevenLabs, Scribe transcribes the pieces in ~5 min chunks,
rotating through 3 API keys. When they are all exhausted, the local models take over.

**Architecture:**
- A self-contained client and chunking module, `ytds/pipeline/elevenlabs.py`.
- The runner calls it through an injectable `StageFns.transcribe_el` and records `stt_source` per piece.
- The later stages branch on `stt_source`.

**Tech Stack:** Python 3.12, httpx, soundfile (FLAC), sqlite, pytest. React + TypeScript + vitest.

**Spec:** `docs/superpowers/specs/2026-12-03-ytds-elevenlabs-stt-design.md`

All paths below are relative to `youtube-tts-dataset/`. Run the backend tests from `backend/` with
`.venv/Scripts/python.exe -m pytest -q`. Run the frontend tests from `frontend/` with `npx vitest run` and
`npx tsc --noEmit`.

## Global Constraints

- Endpoint: `https://api.elevenlabs.io/v1/speech-to-text`, header `xi-api-key`.
- Form fields: `model_id`, `language_code=ben`, `timestamps_granularity=word`, `tag_audio_events=false`,
  `diarize=false`, `file` (16 kHz mono FLAC).
- Default model `scribe_v3`. Chunk `max_s=300.0`. Chunk padding 0.1 s. Retry waits 1, 2 and 4 s.
- `stt_source` value: `"elevenlabs"`, or NULL for local.
- Provider values: `local` (default) and `elevenlabs`.
- Fallback log lines, exactly:
  - "ElevenLabs credits exhausted: using the local models"
  - "ElevenLabs failed for part of {video}: using the local models"
- Settings label: "STT model provider". Options "Local models" and "ElevenLabs".
- Never log or return API key values.

## Review Focus

1. **A key whose 401 is a quota error versus an invalid key.** Only quota errors count as exhausted.
   Tested in Task 2.
2. **Words that fall in a gap between pieces or outside the chunk.** They go to the nearest piece and are
   never lost. Tested in Task 3.
3. **A video where every piece is ElevenLabs.** No GPU model load, no LLM call and no `disagree` flag.
   Tested in Task 4.
4. **The provider is set to `elevenlabs` but `.env` now has no keys.** The local pipeline runs with no
   crash. Tested in Task 4.
5. **API key values leaking into logs, errors or the Settings response.** Tested in Tasks 2 and 5: assert
   that the key string is absent.

---

### Task 1: Config, store column, provider helper

**Files:**
- Modify: `backend/ytds/config.py`, `backend/ytds/store.py`, `backend/ytds/runner.py` (`_PIECE_KEYS`)
- Test: `backend/tests/test_config.py`, `backend/tests/test_store.py`

**Interfaces:**
- Produces:
  - `Settings.elevenlabs_api_keys: str = ""` (env `ELEVENLABS_API_KEYS`).
  - `Settings.elevenlabs_model: str = "scribe_v3"` (env `ELEVENLABS_MODEL`).
  - `elevenlabs_keys(settings) -> list[str]` in `config.py`.
  - `PIECE_COLS` gains `stt_source`, and pieces get the migration.
  - `stt_provider(store) -> str` in `store.py`, as a `Store` method returning `"local"` or `"elevenlabs"`.

- [ ] **Step 1: Write the failing tests.**
  - `test_elevenlabs_keys_parsed`: `load_settings({"ELEVENLABS_API_KEYS": " k1, ,k2,k3 "}, ...)` gives
    `elevenlabs_keys(s) == ["k1","k2","k3"]` and `s.elevenlabs_model == "scribe_v3"`.
  - `test_pieces_gain_stt_source`: an old DB without the column gets it on open, and `update_piece(...,
    stt_source="elevenlabs")` round-trips.
  - `test_stt_provider_default_and_unknown`: the default is `local`, `elevenlabs` is stored and returned,
    and `"bogus"` reads as `local`.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
  - In `_migrate`, add a `("pieces", _NEW_PIECE_COLS)` entry with `(("stt_source", "TEXT"),)`.
  - Add `stt_source` to `_PIECE_KEYS`.
- [ ] **Step 4: Run them and see them pass, then run the full suite.**
- [ ] **Step 5: Commit** `feat(ytds): ElevenLabs keys/model settings, pieces.stt_source, stt_provider`.

### Task 2: ElevenLabs client with key rotation

**Files:**
- Create: `backend/ytds/pipeline/elevenlabs.py`
- Test: `backend/tests/test_elevenlabs.py`

**Interfaces:**
- Produces:
  - `class ElevenLabsExhausted(RuntimeError)` and `class ElevenLabsFailed(RuntimeError)`.
  - `class ElevenLabsClient(keys: list[str], model_id: str = "scribe_v3", transport: httpx.BaseTransport | None = None, sleep=time.sleep, timeout: float = 600.0)`.
  - `.transcribe(flac: bytes) -> list[dict]`: the `type == "word"` entries.
  - `.available -> bool`.
  - `.status() -> dict` with `keys`, `exhausted`, `dead` and `model`.
  - A lock guards the key state.

- [ ] **Step 1: Write the failing tests.** Use an `httpx.MockTransport` whose handler scripts responses per
  key, and `sleep=lambda s: None`.
  - `test_rotates_on_402`: key1 gets 402 and key2 gets 200 with words. `transcribe` returns key2's words,
    `status()["exhausted"] == 1`, and a second call sends key2 only.
  - `test_401_quota_is_exhausted`: 401 with body `{"detail":{"code":"quota_exceeded","message":"..."}}`
    marks the key exhausted.
  - `test_401_invalid_is_dead`: 401 `invalid_api_key` gives `dead == 1`, then the next key is used.
  - `test_429_retried_same_key`: 429, 429, then 200 on key1. There are 3 requests, all with key1.
  - `test_5xx_persistent_fails`: four 500s give `ElevenLabsFailed`, and the key is not marked exhausted.
  - `test_all_exhausted_raises`: 402 on all three gives `ElevenLabsExhausted`, `available` is False, and
    the next call raises without a request.
  - `test_request_fields`: the handler asserts the `xi-api-key` header, the form fields from Global
    Constraints, and a `file` part.
  - `test_key_never_in_error_text`: a `ElevenLabsFailed` message from a 400 does not contain the key string.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement** with `httpx.Client(transport=..., timeout=...)`.
  - Exhausted means status 402, or 401 whose JSON `detail.code` or `detail.message` contains `"quota"`.
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** `feat(ytds): ElevenLabs Scribe client with key rotation`.

### Task 3: Chunk planning, word mapping, piece transcription

**Files:**
- Modify: `backend/ytds/pipeline/elevenlabs.py`
- Test: `backend/tests/test_elevenlabs.py`

**Interfaces:**
- Consumes: `ElevenLabsClient`, `ElevenLabsExhausted` and `ElevenLabsFailed` (Task 2).
- Produces:
  - `plan_chunks(pieces: list[dict], max_s: float = 300.0) -> list[list[dict]]`.
  - `assign_words(words: list[dict], pieces: list[dict], offset_s: float) -> list[str]`.
  - `transcribe_pieces_el(pieces, vocals_wav: Path, client, on_progress) -> list[str | None]`, in piece
    order.

- [ ] **Step 1: Write the failing tests.**
  - `test_plan_chunks_limit_and_late_gap`: forty 9 s pieces with 0.3 s gaps, except a 2 s gap after the
    piece ending near 270 s. The first chunk ends at that piece. Every chunk span is at most 300 s.
  - `test_plan_chunks_never_mixes_ranges`: two ranges give separate chunks.
  - `test_assign_words_midpoint_and_gap`:
    - Pieces 0–4 and 5–9, offset 10.
    - Words at 11–12 ("আমি"), 14.4–14.8 (in the gap, nearer piece 1, so it goes to piece 1) and 16–17 ("যাই।").
    - The result is `["আমি", "<gap word> যাই।"]`.
  - `test_transcribe_pieces_el_failed_chunk_then_continue`:
    - A fake client raises `ElevenLabsFailed` on the first call and returns words on the second.
    - Two chunks. The first chunk's pieces are `None` and the second chunk's pieces have text.
    - Use a tiny real 16 kHz WAV in `tmp_path`.
  - `test_transcribe_pieces_el_exhausted_stops_requests`: the client raises `ElevenLabsExhausted` on
    call 1. There is exactly 1 call and every piece is `None`.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
  - Chunk audio: `load_16k`, slice with the 0.1 s pad, and write FLAC to `io.BytesIO` with
    `soundfile.write(buf, audio, 16000, format="FLAC")`.
  - `offset_s` is the chunk audio's start time.
  - Progress is reported after each chunk.
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** `feat(ytds): ElevenLabs chunking and word-to-piece mapping`.

### Task 4: Runner and select use the provider

**Files:**
- Modify: `backend/ytds/runner.py`, `backend/ytds/pipeline/select.py`
- Test: `backend/tests/test_runner.py`, `backend/tests/test_select.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces:
  - `StageFns.transcribe_el: Callable[..., list]`, defaulting to `transcribe_pieces_el`.
  - `JobRunner.eleven`: an `ElevenLabsClient` built from `elevenlabs_keys(settings)` and
    `settings.elevenlabs_model`. Tests assign it.
  - `select_clip` single-provider mode, as in spec §5.

- [ ] **Step 1: Write the failing tests.**
  - `test_select.py::test_all_elevenlabs_rows_no_compare`:
    - Rows with `stt_source='elevenlabs'` give `cer is None`, `score_b is None`, `text_b == ""`,
      `text_pick == "a"` and `flag is None`.
    - When the text is route-broken, the result is `dropped`/`bad_stt`.
  - `test_runner.py`, with a fake ElevenLabs stage and `runner.eleven` a stub (`available=True`,
    `model_id="scribe_v3"`):
    - `test_elevenlabs_all_pieces`:
      - Set the store provider to `elevenlabs`. The fake returns punctuated text for every piece.
      - The gpu order has no `model_a` or `model_b` use, and `fakes.punctuate` is never called.
      - The live clips have no `disagree`, and `text_final == text_a`.
      - The video's `model_a == "elevenlabs:scribe_v3"` and its `model_b` is None.
    - `test_elevenlabs_exhausted_midway_falls_back`:
      - The fake returns text for the first half of the pieces and `None` for the rest.
      - Model A and model B run only on the `None` pieces (check what the fake transcribe receives).
      - The LLM inputs contain only local piece texts.
      - `model_a` starts with `elevenlabs:scribe_v3+`.
      - A log event with the exhausted message is published.
    - `test_elevenlabs_provider_without_keys_runs_local`: provider `elevenlabs` with `runner.eleven`
      unavailable gives today's local behaviour and no fake ElevenLabs call.
    - `test_local_provider_unchanged`: the existing tests already cover this. Add one assertion that the
      fake ElevenLabs stage is never called.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
  - **`_stage_transcribe_a`:**
    - Decide `use_el = store.stt_provider() == "elevenlabs" and self.eleven.available`.
    - Run `transcribe_el`.
    - Run model A only on the pieces left `None`. Load the GPU model only if there are any.
    - Write `text_a` and `stt_source`.
    - Publish the log line when any piece fell back during an ElevenLabs run. Use the exhausted message
      when `not self.eleven.available` after the call, otherwise the failed message.
  - **`_stage_transcribe_b`:** filter to pieces that aren't ElevenLabs. Return early, with no `gpu.use`,
    when there are none.
  - **`_stage_punctuate_pieces`:**
    - ElevenLabs pieces: `text = text_a`, `broken` per route, `no_punct = 0`.
    - Runs are formed only from local unbroken pieces. Consecutive local pieces run together; an
      ElevenLabs piece breaks the run.
  - **`select_clip`:** detect `all(p.get("stt_source") == "elevenlabs" for p in rows)` when `rows` is
    non-empty.
  - **`_stage_punctuate`:**
    - For a clip whose pieces (as in `marked_clip_text`) are all ElevenLabs, write `text_final = kept_text(c)`
      and `no_punct = 0` with no LLM call. Keep the trailing-ellipsis flag rule.
    - Factor out the clip-rows selection shared with `marked_clip_text`: `_clip_rows(clip, pieces)`.
- [ ] **Step 4: Run the full backend suite. It should have no failures.**
- [ ] **Step 5: Commit** `feat(ytds): ElevenLabs provider in the pipeline with local fallback`.

### Task 5: Settings API

**Files:**
- Modify: `backend/ytds/api/settings.py`
- Test: `backend/tests/test_api.py`

**Interfaces:**
- Consumes: `runner.eleven.status()` and `store.stt_provider()`.
- Produces:
  - The GET body gains `"stt": {"provider", "keys", "exhausted", "dead", "model"}`.
  - `SettingsUpdate.stt_provider: str | None`.

- [ ] **Step 1: Write the failing tests.**
  - `test_settings_stt_block`: GET has `stt.provider == "local"` and `stt.keys` equal to the configured
    count. The response text does not contain any key string.
  - `test_put_stt_provider_requires_keys`: PUT `{"stt_provider": "elevenlabs"}` gives 422 when there are no
    keys, and 200 with a stored `elevenlabs` when there are keys.
  - `test_put_stt_provider_rejects_unknown`: an unknown value gives 422.
  - `test_stage_models_elevenlabs_label`: with the provider `elevenlabs`, `models.model_a` starts with
    `"ElevenLabs scribe_v3 (fallback: "`.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** The `stt` block comes from `runner.eleven.status()` plus `store.stt_provider()`.
- [ ] **Step 4: Run the full suite and see it pass.**
- [ ] **Step 5: Commit** `feat(ytds): Settings API for the STT provider`.

### Task 6: Settings page dropdown

**Files:**
- Modify: `frontend/src/types.ts`, `frontend/src/pages/Settings.tsx`, `frontend/src/api.ts` (if the PUT
  body type lists fields)
- Test: `frontend/src/__tests__/Settings.test.tsx`

**Interfaces:**
- Consumes: Task 5's `stt` block and `stt_provider`.

- [ ] **Step 1: Write the failing tests.**
  - The fixture gains `stt: {provider: "local", keys: 3, exhausted: 1, dead: 0, model: "scribe_v3"}`.
  - `provider dropdown shows ElevenLabs with key status`:
    - The select is labelled "STT model provider" with the value `local`.
    - Choosing `elevenlabs` shows the hint text "Scribe scribe_v3 · 3 keys, 1 out of credits. When all are
      out, the local models take over."
    - Saving sends `stt_provider: "elevenlabs"`.
  - `ElevenLabs disabled without keys`: with `keys: 0`, the ElevenLabs option is disabled.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
  - Put the dropdown in the Transcription models section, above Model A/B.
  - It saves with the same Save button and payload as the model dropdowns.
- [ ] **Step 4: Run the checks.** `npx vitest run` and `npx tsc --noEmit` should both be clean.
- [ ] **Step 5: Commit** `feat(ytds): STT provider dropdown on the Settings page`.
