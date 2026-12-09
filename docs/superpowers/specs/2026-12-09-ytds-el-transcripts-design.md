# YTDS: transcript files (.txt) for ElevenLabs batches, plus Eleven v4 Turbo — design

Date: 2026-12-09. Status: approved in brainstorming, awaiting written-spec review.
Sub-project: `youtube-tts-dataset/` (Windows PC). Branch `feat/ytds-el-txt`, worktree `.claude/worktrees/ytds-el-txt`.
Builds on [2026-12-08 ElevenLabs TTS dataset](2026-12-08-ytds-elevenlabs-tts-dataset-design.md); everything not named here stays as that spec says.

## 1. Purpose

Lina (ElevenLabs cloned voice `Lina_ATN_news`) is now trained as a **standalone voice**, not only as a prosody
supplement. She needs longer, everyday speech with wide sound coverage. The user wants to hand YTDS a plain
transcript file and get every line spoken by the voice, checked, reviewed and exported, merged with the
existing Lina clips.

### Decisions (from brainstorming)

| # | Decision |
|---|---|
| 1 | Input is a **plain UTF-8 `.txt`**: one non-empty line = one clip. No speaker labels, no splitting of paragraphs. |
| 2 | **No context** is sent or shown for transcript lines. |
| 3 | Transcript batches go into the **existing** ElevenLabs dataset (`elevenlabs-prosody-dataset`, `eleven_v3`, voice Lina_ATN_news, speaker `Lina`), so one export already holds the 451 earlier clips and the new ones. |
| 4 | The voice model stays **`eleven_v3`** for Lina. **`eleven_v4_turbo`** is added as a third model choice for new datasets. One dataset is still one model. |
| 5 | Speech check stays **`scribe_v3`**: ElevenLabs has no Scribe v4 or "turbo" STT model (checked 2026-12-09); "Eleven v4 Turbo" is a TTS model. |
| 6 | Pilot for a transcript = the **first 10 lines** still to generate (a file has no worksheets). |
| 7 | No ElevenLabs credits are spent on tests or checks. Free GETs only. |

### 1.1 First input (made 2026-12-09, outside the app)

Built from `var/import/tts-female-datset-Sonya/metadata.csv` (text column only; path, speaker and split dropped):

| File | Lines | Chars (≈ credits) | Notes |
|---|---|---|---|
| `TTS-elevenlabs-data/sonya_transcript.txt` | 899 | 227,036 | Everything; for later months (credits reset 2027-01-08). |
| `TTS-elevenlabs-data/sonya_transcript_15k.txt` | 97 | 15,472 | The batch to run now (19,617 credits left). |
| `TTS-elevenlabs-data/sonya_transcript_15k_sources.csv` | 97 | — | Which Sonya wav each line came from (reference only). |

Subset rule: lines estimated at 5–20 s at Lina's measured 13.3 chars/s (median 12 s, about 20 min in total),
no Latin letters, not already in the Lina dataset, at most 4 per source video (26 videos), picked greedily for
new Bangla character bigrams (coverage 1,117 → 1,467). 59 lines contain `?` or `!`. Because duplicates are
skipped across batches, uploading the full 899-line file later only sends the lines not yet spoken.

## 2. Data model

No schema change. A transcript batch is a `videos` row like a sheet batch:
- `id` = `text_<sha1[:11]>`, `origin = 'elevenlabs'`, `source = 'transcript'` (sheets keep `source = 'sheet'`), `title` = file name, `side` = NULL.
- File: `var/videos/<ds>/<batch>/transcript.txt` (sheets keep `sheet.xlsx`).
- Clips: `conv` = the file name, `turn` = the 1-based line number in the file, `context_prev` = NULL.

## 3. Parsing (`pipeline/transcript.py`)

`parse_transcript(path) -> list[dict]` returns rows shaped like `parse_sheet`'s (`text_src`, `context_prev`,
`conv`, `turn`, `gen_state`):
- Decoded as UTF-8 with an optional BOM. Bytes that are not UTF-8 fail the stage with
  "the transcript must be UTF-8 text".
- `\r\n` / `\r` line ends are accepted. Blank (whitespace-only) lines are ignored but still count for `turn`.
- Each line goes through the existing `normalize_line` (collapse whitespace, a word-final `.` → `।`, add `।`
  when no `।?!` ends the line) and `is_cut` (U+FFFD → `skipped_cut`).
- A file with no non-empty line fails the stage with "the transcript has no lines".
- Duplicates are handled by the existing parse stage (`dedupe_key` against this dataset and earlier lines).

`eltts_runner._stage_parse` picks `parse_transcript` when `source == 'transcript'`, else `parse_sheet`.

## 4. API

- `POST /api/datasets/{ds}/studio/sheets` accepts `.xlsx` **or** `.txt` (by the `filename` suffix). For `.txt`
  `side` is ignored, the body is saved as `transcript.txt`, the id prefix is `text_` and `source = 'transcript'`.
  Any other suffix → 400 "the file must be an .xlsx sheet or a .txt transcript". The same-bytes 409 applies.
- `GET …/plan`: unchanged shape. For a transcript there is one conversation row (the file name), and
  `pilot` = the first **10** pending lines (`{"conv": <file>, "lines": ≤10, "chars": …}`).
- `POST …/start` with `pilot: true` on a transcript batch makes the `-pilot` batch from those 10 lines.
  "Generate all" afterwards skips them as duplicates (existing behaviour).
- Settings: `TTS_MODELS = ("eleven_v3", "eleven_v4", "eleven_v4_turbo")`; `POST /api/datasets` accepts the new id.

## 5. Generate / check / export

Unchanged: `speak` with no context field when `context_prev` is NULL, 0.3 s end pause, 1 s minimum,
`scribe_v3` check (CER > 0.15 flags `mismatch`), transliterate, manual review, export.
The credit counter already uses ElevenLabs' character-cost header, so a cheaper per-character price on
`eleven_v4_turbo` shows correctly. `curation.json` per clip keeps `conv` (= file name) and `turn`, so
transcript clips can be told from prosody clips; batch entries carry `"source": "transcript"` or `"sheet"`.
Bengali support of `eleven_v4_turbo` is unverified; the user's pilot decides.

## 6. Studio UI

- **Import:** the drop zone reads "Drop an .xlsx sheet or a .txt transcript", `accept=".xlsx,.txt"`.
  The Side toggle is shown, but only applies to sheets (hint under it: "Text files: every line is spoken").
- **Plan preview:** one row for the file; the pilot button reads "Generate pilot (first 10 lines, ≈ N credits)".
- **Rail:** a transcript batch gets a text-file icon instead of the sheet icon.
- **Review card:** with no `context_prev`, the customer-line block is hidden (already the case when empty).
- **New dataset popover:** Model choices `eleven_v3` / `eleven_v4` / `eleven_v4_turbo` (label "Eleven v4 Turbo").
- Progress step 1 is labelled "Read file" (was "Read sheet").

## 7. Testing (no ElevenLabs credits)

Backend (pytest): `parse_transcript` (BOM, CRLF, blank lines keep numbering, `.`→`।`, U+FFFD skipped, non-UTF-8 and
empty file errors); upload of `.txt` (id prefix, source, side ignored, bad suffix 400, duplicate 409); runner parse
picks the right parser and dedupes against earlier batches; plan pilot = first 10 pending lines for transcripts and
first sheet for sheets; pilot start then full start skips the pilot lines; `eleven_v4_turbo` accepted on create.
An optional test on `TTS-elevenlabs-data/sonya_transcript_15k.txt` expects 97 lines and is skipped when absent.

Frontend (vitest): drop zone accepts `.txt`; pilot label for transcripts; Model dropdown lists Eleven v4 Turbo;
rail icon; "Read file" label.

Browser check on the fake ElevenLabs server (port 8766, `var-studio`): upload a small `.txt`, pilot, generate all,
review, export. Existing backend and frontend suites stay green.

## 8. Rollout

- Work in the worktree, merge to `main` after the final review; push only when the user says so.
- No migration, no new dependency. Back up `var/ytds.db` before the first real run anyway, then `.\run.ps1 -Rebuild`.
- The first paid call is the user's own **Generate pilot** on `sonya_transcript_15k.txt` in the Lina dataset.

## 9. Out of scope

- Mixing TTS models inside one dataset; per-batch model choice.
- Speaker-labelled transcripts, paragraph splitting, context for transcript lines.
- Other file types (`.csv`, `.docx`).
- Renaming the existing dataset (its name still says "prosody"; the export speaker is `Lina` either way).
