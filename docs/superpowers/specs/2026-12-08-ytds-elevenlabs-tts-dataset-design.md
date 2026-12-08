# YTDS: ElevenLabs voice TTS dataset in Studio — design

Date: 2026-12-08. Status: approved in brainstorming, awaiting written-spec review.
Sub-project: `youtube-tts-dataset/` (Windows PC, RTX 4060). Branch `feat/ytds-el-tts`, worktree `.claude/worktrees/ytds-el-tts`.

## 1. Purpose

The user cloned a voice on ElevenLabs (`Lina_ATN_news`). This design adds the ability to generate speech from conversation sheets with that voice, check each clip with Scribe v3 (Bengali), and save the clips as a TTS dataset in `/studio`. Batches can be added to the dataset later, just as YouTube videos are added today.

The data teaches the user's IndicF5 / Chatterbox models **prosody and intonation** in a shop-assistant role. It supplements the existing 3–7 h real-speech datasets. It is not a voice on its own.

### Decisions (from brainstorming)

| # | Decision |
|---|---|
| 1 | **One clip per line** (one turn), not per conversation. Each line is one speech act, and its end contour is what the model learns. |
| 2 | The neighbouring turn (the customer line before a seller line) is sent as **context and not spoken**. |
| 3 | Input is the source **`.xlsx`** (one sheet per conversation, header `ক্রেতা` / `বিক্রেতা`). `kreta.txt` / `bikreta.txt` are blocks of 3–5 lines that cross conversation boundaries, so they are not used. |
| 4 | **Seller side** (বিক্রেতা) by default. A customer side can be picked per batch. |
| 4b | **One prosody-first dataset** (`lina`) fed by two sheets, as two batches (§1.1). It is not two datasets, and not whole conversations. |
| 5 | Inputs: `TTS-elevenlabs-data/lina_prosody_from_conversations_17k.xlsx` and `TTS-elevenlabs-data/lina_prosody_written_9k.xlsx` (§1.1). The earlier `ecommerce_seller_variety_25k.xlsx` (whole conversations) is superseded. |
| 6 | Account: Starter, 30,018 credits/month (29,947 left on 2026-12-08), resets 2027-01-08. The key is `ELEVENLABS_TTS_KEY` in `youtube-tts-dataset/.env`. It was removed from `ELEVENLABS_API_KEYS`, which now holds 6 Scribe keys, so Scribe never spends TTS credits. |
| 7 | A Scribe mismatch **only flags the clip for review**. It never regenerates automatically. |
| 8 | The dataset text (`text_final`) is in **Bangla script**: Latin words are rewritten by the existing translit LLM step. ElevenLabs gets the line as written. |
| 9 | The minimum clip length is **1 s** for these datasets. Chatterbox's own 3 s filter drops the shorter clips from Chatterbox training. |
| 10 | A **new dataset kind** `elevenlabs` holds only generated batches. It is never mixed with YouTube videos. |
| 11 | **Approach 1:** a generated batch is a row in `videos` with its own stage list. Review, stats and export are reused. |
| 12 | **No ElevenLabs credits are spent on tests or checks** (TTS or Scribe, any key) unless the user explicitly asks. Free GETs (voices, subscription) are allowed. |

### 1.1 Input sheets and credit plan (decided 2026-12-08)

The dataset is **prosody-first**. Lines are chosen for the intonation pattern they teach, not for whole conversations, so each credit buys as much variety as possible.

| Sheet | Lines | Chars (≈ credits) | Content |
|---|---|---|---|
| `lina_prosody_from_conversations_17k.xlsx` | 282 | 16,984 | Real seller lines from 219 of the 500 source conversations. One sheet per pattern: questions (all 21 that exist), apology (all 24), confirming back, thanks and closing, conditionals, contrast, exclamations, lists, prices and totals, long, short replies, statements. Each row keeps its real customer line as context. Stock phrases and duplicates are excluded, and at most 3 lines come from any one conversation. |
| `lina_prosody_written_9k.xlsx` | 280 | 8,876 | Lines written for patterns the conversations lack: yes/no questions 45, wh-questions 35, confirming back 40, statement-vs-question pairs 26 (52 lines), choice questions 28, emphasis/correction 25, apology/empathy 30, polite requests 25. Each row has a short customer prompt as context. The user reviews it before generating. |
| Reserve | — | ~4,000 | Pilot (~800) plus regenerating flagged clips. |

The total planned is 25,860 against 29,947 left. Both sheets use the same `ক্রেতা` / `বিক্রেতা` header, plus a third `source` column (source file, or `written`) that the parser ignores. Each sheet becomes one batch with its own credit cap: 17,000 and 9,000.

## 2. Data model (additive migration)

The migration adds columns with `ALTER TABLE … ADD COLUMN` in the same way as `_NEW_VIDEO_COLS`. Existing rows keep working unchanged.

**datasets**
- `kind TEXT DEFAULT 'youtube'`: `youtube` | `elevenlabs`. Fixed when the dataset is created.
- `voice_id TEXT`, `voice_name TEXT`, `tts_model TEXT` (`eleven_v3` | `eleven_v4`): set only for `elevenlabs` datasets, and fixed.

**videos** (an `elevenlabs` batch)
- `origin = 'elevenlabs'`. `title` = the uploaded file name. `source` = the stored sheet path.
- New columns:
  - `side TEXT`: `seller` | `customer`.
  - `credit_cap INTEGER`.
  - `chars_used INTEGER DEFAULT 0`.
  - `stability REAL`.
  - `pilot INTEGER DEFAULT 0`.
  - `pause_reason TEXT`: `cap` | `credits` | `key`.
- `VideoStatus` gains **`paused`**.

**clips** (one per line; `idx` = order in the batch)
- New columns:
  - `text_src TEXT`: the line as written, normalized for TTS (§4 parse).
  - `context_prev TEXT`.
  - `conv TEXT`: the sheet name.
  - `turn INTEGER`: the row number.
  - `gen_state TEXT`: `pending` | `done` | `failed` | `skipped_dup` | `skipped_cut`.
  - `gen_error TEXT`.
  - `checked INTEGER`.
- Reused columns:
  - `text_a`: Scribe's transcript of the chosen take.
  - `cer`.
  - `text_final`: Bangla script.
  - `status`: `needs_review` | `flagged` | `approved` | `rejected` | `dropped`.
  - `drop_reason = 'length'`.
  - `start_s = 0`, `end_s` = the duration of the chosen take.
  - `flag`: `mismatch` | `not_checked` | `script_guard`.

**takes** (new table)
`takes(dataset_id, clip_id, take INTEGER, seed INTEGER, raw_file TEXT, wav_file TEXT, scribe_text TEXT, cer REAL, chars INTEGER, chosen INTEGER, created REAL, PRIMARY KEY(dataset_id, clip_id, take))`.
Exactly one take per clip is `chosen`.

**Files:** `var/<dataset>/<batch>/tts/<conv>_<turn>_t<take>.<pcm|mp3>` holds the original from ElevenLabs. `…/clips/<conv>_<turn>_t<take>.wav` holds the prepared version at 24 kHz mono.

## 3. ElevenLabs text-to-speech client (`pipeline/eltts.py`)

The client uses only `ELEVENLABS_TTS_KEY`. It reuses the Scribe client's `_detail` / redaction helpers. The base URL comes from `ELEVENLABS_BASE_URL` (default `https://api.elevenlabs.io`) so a fake server can be used in tests.

- `voices()`: `GET /v2/voices`, keeping categories `cloned` and `generated` (cloned first). Returns id, name, category and verified languages.
- `subscription()`: `GET /v1/user/subscription`. Returns `remaining = character_limit − character_count`, `reset_unix` and `tier`.
- `speak(text, voice_id, model_id, seed, stability, context) -> (audio_bytes, fmt, cost)`:
  - `POST /v1/text-to-speech/{voice_id}?output_format=…`.
  - Body: `model_id`, `text`, `language_code: "bn"`, `seed`, `voice_settings {stability, similarity_boost: 0.75}`, and the context field.
  - **Context:** the client sends the customer line, cut to the API's context limit. The current field name and limit must be checked against the API reference at implementation time (`previous_text` vs `future_text`/`next_text`, about 100 chars on newer models). If the model rejects the field (422 naming it), the client resends without it, remembers that for the batch, and logs it.
  - **Format:** `pcm_24000` first. If ElevenLabs refuses the format for the plan, the client falls back to `mp3_44100_128` and remembers that for the batch. No paid probe call is made.
  - **Cost:** taken from the response's character-cost header if present, else `len(text)`.
- Errors:
  - **402**, or **401 quota**: `TtsOutOfCredits`.
  - Other **401**: `TtsKeyRejected`.
  - **429 / 5xx / network**: retry the same request after 1, 2, 4, 8 s, then `TtsFailed`.
  - **422**: `TtsFailed(message)`.
- The key value never appears in exceptions, logs, API responses or the UI (`/api/settings` reports only `tts_key_set: bool`).
- Concurrency is **2** requests at a time; Starter allows 3.

## 4. Stages of an `elevenlabs` batch

`runner.py` gets a stage list per origin. `ELEVENLABS_STAGES = ("parse", "generate", "prepare", "check", "transliterate")`; YouTube's `STAGES` are unchanged. `_next_step`, `_ready` and `retry` use the video's list. `transliterate` runs on the GPU/LLM thread like the punctuation stages (`LLM_STAGES` grows by it). The other stages run in the CPU/network pool.

1. **parse** (CPU)
   - Reads every sheet of the `.xlsx` (`openpyxl`, read-only). A sheet whose header is not `ক্রেতা` / `বিক্রেতা` fails the stage with a message naming the sheet.
   - One clip row per non-empty line on the chosen side, ordered by sheet then row. `context_prev` is the other side's line just before it: for a seller line, the customer line in the same row.
   - Normalization of `text_src`:
     - Trim and collapse whitespace.
     - A sentence-final Latin `.` after Bangla or Latin text becomes `।`. Decimals like `৬.৫` and abbreviations like `R/A` are left alone.
     - If a line has no final `।?!`, `।` is added.
   - Lines containing the replacement character `�` (U+FFFD, text lost in an export) are marked `skipped_cut`. No other heuristic is applied.
   - **Duplicates:** a line whose normalized text is already in this dataset (any batch, with `gen_state = done`) is `skipped_dup`, and so is a repeat earlier in the same batch.
   - The planned characters (lines still `pending`) are saved on the batch for the preview.
2. **generate** (network)
   - For each `pending` line in order:
     - Stop before it if `chars_used + len(text_src) > credit_cap`; the batch becomes `paused` with `pause_reason = cap`.
     - Otherwise call `speak` and save take 1 (`raw_file`, seed, chars, `chosen = 1`), mark `gen_state = done` and add to `chars_used`. Each line is persisted before the next.
   - `TtsOutOfCredits` → `paused/credits`. `TtsKeyRejected` → `paused/key`. `TtsFailed` → that line is `failed` with `gen_error`, and the batch continues.
   - The stage is marked done only when no `pending` line is left.
   - Progress events report lines done/total and `chars_used / credit_cap`.
3. **prepare** (CPU, per take)
   - Decode, then convert to mono 24 kHz.
   - Trim leading silence to 50 ms before speech onset (energy/VAD threshold as in `dataprep.audio_proc`).
   - Trim trailing silence and append silence so the end pause after the last speech is exactly **0.3 s**.
   - Write `wav_file` and set `end_s`.
   - Duration < **1.0 s** → `status = dropped`, `drop_reason = length`.
4. **check** (network)
   - Scribe v3 with `language_code = "ben"` through the existing `ElevenLabsClient` (6 keys) on each chosen take.
   - `text_a` = the transcript. `cer` = character error rate between normalized `text_src` and the transcript. Normalization: strip punctuation, unify digits to Bangla, lower-case Latin.
   - `cer > 0.15` → `status = flagged`, `flag = mismatch`. Otherwise `needs_review`.
   - All keys exhausted → `checked = 0`, `flag = not_checked`, `status = needs_review`, and the stage still completes.
5. **transliterate** (LLM)
   - `text_final` = `text_src` with Latin words in Bangla script via the existing `translit` step and its guard.
   - When the guard refuses, `text_final = text_src` and `flag = script_guard` (unless already `mismatch`).

**Nothing is approved automatically.**

**Pilot:** the same stages on a batch with `pilot = 1` containing only the first conversation (sheet). A later full batch from the same file skips its lines as `skipped_dup`.

**Resume:** `POST …/videos/{id}/resume` (optionally with a new `credit_cap`) sets the status back to `queued` and reruns from `generate`. Only `pending` lines are sent.

**Failed lines:** `POST …/clips/{id}/regenerate` (§6) also serves as "retry failed line".

## 5. API

- `POST /api/datasets` accepts `kind`, plus `voice_id`, `voice_name` and `tts_model` for `elevenlabs`. A missing TTS key → 400 `tts_key_missing`.
- `GET /api/elevenlabs/voices` and `GET /api/elevenlabs/subscription` are free calls. A missing or rejected key → 400 with a message naming `ELEVENLABS_TTS_KEY`.
- `POST /api/datasets/{ds}/studio/sheets` uploads an `.xlsx` with `side` and creates the batch in `awaiting_cut`, which is reused as "awaiting start". Then `parse` runs immediately. Returns the batch id.
- `GET /api/datasets/{ds}/videos/{id}/plan` returns the preview: per conversation (sheet, lines, chars, dup, cut) and totals (lines, chars planned), plus the first conversation's chars for the pilot.
- `POST /api/datasets/{ds}/videos/{id}/start` takes `{credit_cap, stability, pilot}`.
  - `credit_cap` is clamped to the subscription's `remaining` (read at start). A start with a cap below the first line's length → 400.
  - `pilot: true` splits off a new pilot batch for the first conversation and leaves the parsed batch awaiting start.
- `POST …/videos/{id}/resume` takes `{credit_cap?}`.
- `POST …/clips/{id}/regenerate` adds a new take (new random seed). It runs speak → prepare → check → transliterate for that clip only.
  - It refuses with 402 `out_of_credits` / 400 `key` without changing the clip.
  - The new take becomes `chosen`. `status` goes back to `needs_review` / `flagged` by its check.
  - The reviewer-edited `text_final` is kept unless `reset_text: true`.
- `POST …/clips/{id}/take` takes `{take}` and chooses which take is exported. `end_s`, `text_a`, `cer` and `flag` follow the chosen take.
- The YouTube endpoints (`studio/videos`, `studio/upload`) answer 400 `wrong_dataset_kind` for `elevenlabs` datasets, and the sheet endpoint does the same for `youtube` datasets.
- `GET …/clips` for a batch includes `text_src`, `context_prev`, `conv`, `turn`, `gen_state`, `gen_error`, `checked`, `flag`, and `takes [{take, seed, chosen, cer}]`.

## 6. Studio UI

The existing night-edit-suite tokens are kept. The UI is refined at implementation with the `/frontend-design` and `/ui-ux-pro-max` skills, which the user asked for.

- **New dataset popover:** a **Source** choice: *YouTube / local video* or *ElevenLabs voice*. ElevenLabs adds:
  - **Voice:** a live dropdown, cloned first. A missing or rejected key shows "Set ELEVENLABS_TTS_KEY in youtube-tts-dataset/.env and restart" instead.
  - **Model:** `eleven_v3` / `eleven_v4`.
  
  Both are fixed after creation.
- **Steps** for `elevenlabs` datasets: **Import → Generate → Review → Export** (`steps.ts` gets a step list per kind). YouTube's six steps are unchanged.
- **Import (sheet panel):**
  - Drop/choose an `.xlsx`, with a **Side** toggle (Seller default / Customer).
  - After parse, a **preview**: a conversation table (sheet, lines, characters, duplicates, cut-off lines) and totals, e.g. "393 lines · 24,749 characters", plus **credits left** and the reset date from the subscription.
  - **Credit cap** (default = planned characters, max = remaining), with a warning when planned > cap: "Generation stops after about N lines".
  - **Stability:** Creative / Natural (default) / Robust = 0.0 / 0.5 / 1.0.
  - Buttons:
    - **Generate pilot (≈ first-conversation chars credits)**.
    - **Generate all (N credits)**, which excludes lines already generated.
- **Generate:** `PrepareProgress` with the ElevenLabs stage list (Read sheet · Generate · Prepare · Scribe check · Bangla script).
  - The Generate bar counts lines and shows credits used / cap.
  - A live clip strip lets you play clips as they arrive.
  - **Stop** works as now.
  - **Paused** shows its reason (credit cap reached / out of credits / key rejected) with **Resume** and an editable cap.
- **Rail:** batches are listed like videos, each with a sheet icon, its name and *done / total lines*. Paused batches get an amber badge.
- **Review:** see §7.
- **After a pilot:** its card offers **Generate all with these settings**, which starts the parsed batch it came from.
- **v3 vs v4:** two small datasets (e.g. `lina-v3-pilot`, `lina-v4-pilot`), one pilot each, about 1,600 credits in total. There is no in-dataset model mixing.

## 7. Review and export

**Review card for a generated clip** (in `StudioReview`)
- Audio of the chosen take, with the existing waveform and manual trim.
- Editable **dataset text** (`text_final`).
- Read-only **original line** (`text_src`), with the **customer line** above it.
- **What Scribe heard** (`text_a`), with word-level diff highlighting against `text_src`, and the CER.
- Badges: *Mismatch* / *Not checked* / *Script guard* / *Failed* (with `gen_error`).
- The Model A/B swap is hidden.
- **Filters:** All / Needs review / Mismatch / Failed / Approved / Rejected. Mismatch sorts first.
- **Regenerate (N credits):**
  - It shows the line's character count and the remaining credits, and asks for confirmation on every click.
  - A take switcher ("Take 2 of 2", ← →, **Use this take**) means a take is never lost.
- Approve / reject and the keyboard shortcuts are as now. Only approved clips export.

**Export** (the same `tts` layout)
- The chosen take's `wav_file` is rendered with `process_tts` over `[start_s or trim, end_s or trim]`, with `pad_s = 0` (the 0.3 s end pause is already in the file) and `OUT_SR = 24000`.
- `metadata.csv`: `text = text_final`, `speaker` = the dataset speaker.
- The split is the existing `assign_splits` per batch, in clip order (conversation, turn).
- The platform validator's 0.5–30 s bounds cover the 1 s minimum.
- `curation.json`:
  - dataset level: `source: "elevenlabs"`, `synthetic: true`, `tts_model`, `voice_id`, `voice_name`;
  - per clip: `stability`, `seed`, `take`, `text_src`, `scribe_cer`, `checked`, `conv`, `turn`.

## 8. Testing (no ElevenLabs credits)

All HTTP is faked with `httpx.MockTransport` in the backend and mocked fetch in the frontend.

**Backend (pytest)**
- **eltts:** each status in §3, retries, out-of-credits / key exceptions, context-field fallback, `pcm_24000` → mp3 fallback, cost header vs length, key redaction.
- **parse:** a small fixture `.xlsx` built in the test (two sheets, duplicates, `.`→`।`, `৬.৫` kept, a `�` line, a wrong header). Optional tests on the two §1.1 sheets expect 12 sheets / 282 lines / 16,984 chars and 9 sheets / 280 lines / 8,876 chars, and are skipped when the files are absent.
- **prepare:** synthetic tones with silence: leading trim, an exact 0.3 s tail, < 1 s dropped.
- **check:** CER normalization, the 0.15 flag, not_checked when Scribe is exhausted.
- **runner:** an ElevenLabs batch follows `ELEVENLABS_STAGES` and YouTube follows `STAGES`; cap pause and resume at the right line; out-of-credits pause; transliterate on the LLM thread.
- **API:** create kind and validation, wrong-kind refusals, plan totals, pilot split and dup-skip on the full batch, cap clamped to remaining, regenerate and take selection, settings never exposing the key.
- **store:** migration on an old DB (kind defaults to `youtube`, takes table created).
- **export:** chosen take rendered, curation provenance.

**Frontend (vitest)**
- The popover source choice and voice list / missing-key message.
- The per-kind step header.
- Plan preview totals and the cap warning.
- Paused/resume.
- The generated review card: diff, badges, take switcher, regenerate confirmation.

**Regression:** the existing backend (368) and frontend (175) suites stay green.

**Browser check:** a test-only **fake ElevenLabs server** (selected with `ELEVENLABS_BASE_URL`) serves a voice list, a subscription and pre-made short Bangla clips for TTS, plus Scribe. The full flow runs on port 8766 with `var-studio`, with screenshots reviewed for design.

**No live ElevenLabs call** is made by the implementer unless the user explicitly asks. The first paid call is the user's own **Generate pilot**.

## 9. Migration and rollout

- The schema changes are additive (§2). Before the live server first runs the new code, back up `var/ytds.db` to `var/ytds.db.bak-2026-12-08-before-elevenlabs-tts`.
- New dependency: `openpyxl` in `backend/pyproject.toml` (Windows-only sub-project).
- New env settings:
  - `ELEVENLABS_TTS_KEY` (already set);
  - `ELEVENLABS_BASE_URL` (optional, for tests).
- Work happens in the worktree on `feat/ytds-el-tts` (port 8766, `var-studio`). After the final review, merge to `main`. Push only when the user says so.
- The user restarts with `.\run.ps1 -Rebuild`, which also loads the 6-key `ELEVENLABS_API_KEYS`.

## 10. Out of scope

- Mixing TTS models in one dataset.
- A second voice for the customer side.
- Automatic regeneration.
- `.txt` input.
- Using the generated audio as real-speech data, e.g. mixing it into a YouTube dataset.
- Editing ElevenLabs voices from YTDS.
