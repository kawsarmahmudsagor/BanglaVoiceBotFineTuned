# YTDS transcript (.txt) batches + Eleven v4 Turbo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An ElevenLabs Studio dataset accepts a plain `.txt` transcript (one line = one clip, no context) as a batch, and new datasets can pick `eleven_v4_turbo`.

**Architecture:** A transcript batch is a `videos` row like a sheet batch, with `source = 'transcript'` and the file saved as `transcript.txt`. A new `parse_transcript` returns rows shaped like `parse_sheet`'s, so generate/prepare/check/transliterate/review/export run unchanged. The pilot of a transcript is its first 10 pending lines. The frontend treats `source in {sheet, transcript}` as an ElevenLabs batch.

**Tech Stack:** Python 3.12, FastAPI, pytest (backend, `uv`); React + TypeScript, vitest (frontend).

**Spec:** `docs/superpowers/specs/2026-12-09-ytds-el-transcripts-design.md` (builds on `docs/superpowers/specs/2026-12-08-ytds-elevenlabs-tts-dataset-design.md`).

All paths below are relative to `youtube-tts-dataset/`. Work in the worktree `.claude/worktrees/ytds-el-txt` on `feat/ytds-el-txt`.
Backend commands run in `backend/` (`uv run pytest …`); frontend commands in `frontend/` (`npx vitest run …`).

## Global Constraints

- **No ElevenLabs credits:** no real TTS or Scribe call from tests or checks. Mocked HTTP and `ytds.devtools.fake_elevenlabs` only.
- No schema migration, no new dependency.
- Transcript batch id `text_<sha1[:11]>`; `source = "transcript"`; file `transcript.txt`; `side` = NULL; `conv` = file name; `turn` = 1-based line number in the file; `context_prev` = None.
- Transcript pilot = first **10** pending lines (`TRANSCRIPT_PILOT_LINES = 10`).
- `TTS_MODELS = ("eleven_v3", "eleven_v4", "eleven_v4_turbo")`; UI label for the new one: "Eleven v4 Turbo".
- Scribe model unchanged (`scribe_v3`).
- Error copy, verbatim: "the transcript must be UTF-8 text", "the transcript has no lines", "the file must be an .xlsx sheet or a .txt transcript".
- UI copy, verbatim: drop zone "Drop an .xlsx sheet or a .txt transcript"; side hint "Text files: every line is spoken"; stage label "Read file".
- Never touch the live `var/` or port 8765; the browser check uses `var-studio` and 8766.

## Review Focus

1. **A transcript saved by Windows Notepad as UTF-16** (BOM `FF FE`): the user expects a clear "the transcript must be UTF-8 text" failure, not garbage lines that cost credits. Test in Task 1.
2. **A pilot of a transcript batch** must keep `source = "transcript"` (today `_make_pilot` hard-codes `"sheet"`), or the UI shows sheet labels. Test in Task 2.
3. **Uploading the full 899-line file after the 97-line batch** must send only unseen lines (dedupe across batches): test in Task 2 with two transcript batches.
4. **The frontend switches on `source === "sheet"`** in `progressModel.ts` and `StudioApp.tsx`: a transcript batch would show YouTube stages. Test in Task 4.
5. **`Sonya.TXT` (upper-case suffix) with `side=both`** in the query: upload accepts the suffix case-insensitively and ignores `side` for text. Test in Task 2.

---

### Task 1: `parse_transcript`

**Files:**
- Create: `backend/ytds/pipeline/transcript.py`
- Test: `backend/tests/test_transcript.py`

**Interfaces:**
- Consumes: `normalize_line`, `is_cut`, `SheetError` from `ytds.pipeline.sheet`.
- Produces: `parse_transcript(path: Path, conv: str | None = None) -> list[dict]`; each row `{"text_src": str, "context_prev": None, "conv": conv or path.name, "turn": int, "gen_state": "pending" | "skipped_cut"}`. Raises `SheetError` (reused, so the runner's existing stage-failure path applies). The runner passes `conv` = the batch title, since the stored file is always `transcript.txt`.

- [ ] **Step 1: Write the failing tests**

```python
def _w(tmp_path, data: bytes):
    p = tmp_path / "transcript.txt"; p.write_bytes(data); return p

def test_lines_numbering_and_normalizing(tmp_path):
    p = _w(tmp_path, "\ufeffএক.\r\n\r\n  দুই   তিন?\nচার\n".encode("utf-8"))
    rows = parse_transcript(p, conv="sonya.txt")
    assert [(r["turn"], r["text_src"]) for r in rows] == [(1, "এক।"), (3, "দুই তিন?"), (4, "চার।")]
    assert all(r["conv"] == "sonya.txt" and r["context_prev"] is None and r["gen_state"] == "pending" for r in rows)

def test_conv_defaults_to_file_name(tmp_path):
    assert parse_transcript(_w(tmp_path, "এক।".encode()))[0]["conv"] == "transcript.txt"

def test_cut_line_marked(tmp_path):
    rows = parse_transcript(_w(tmp_path, "ভা\ufffdলো\nঠিক।".encode()))
    assert [r["gen_state"] for r in rows] == ["skipped_cut", "pending"]

@pytest.mark.parametrize("data", [b"\xff\xfe\x00\x09", "এক।".encode("utf-16"), b"\xc3\x28"])
def test_non_utf8_rejected(tmp_path, data):
    with pytest.raises(SheetError, match="the transcript must be UTF-8 text"):
        parse_transcript(_w(tmp_path, data))

@pytest.mark.parametrize("data", [b"", b"  \n\r\n\t\n"])
def test_empty_rejected(tmp_path, data):
    with pytest.raises(SheetError, match="the transcript has no lines"):
        parse_transcript(_w(tmp_path, data))

REAL = Path(__file__).resolve().parents[3] / "TTS-elevenlabs-data" / "sonya_transcript_15k.txt"
@pytest.mark.skipif(not REAL.exists(), reason="local data file")
def test_real_subset():
    assert len(parse_transcript(REAL)) == 97
```

A UTF-16 file must fail even where its bytes happen to decode as UTF-8: reject a leading UTF-16 BOM (`FF FE` / `FE FF`) or any NUL byte, as well as `UnicodeDecodeError`. In the worktree `TTS-elevenlabs-data/` is absent (untracked in the main checkout), so `test_real_subset` skips there.

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_transcript.py -q` → FAIL (module not found).
- [ ] **Step 3: Implement `parse_transcript`** in `backend/ytds/pipeline/transcript.py`: read bytes, reject BOM16/NUL/undecodable, decode `utf-8-sig`, `splitlines()` (handles `\r\n` and `\r`), skip whitespace-only lines while counting `turn` from 1, `normalize_line`, `is_cut` → `skipped_cut`.
- [ ] **Step 4: Run** — `uv run pytest tests/test_transcript.py tests/test_sheet.py -q` → PASS.
- [ ] **Step 5: Commit** — `feat(ytds): parse .txt transcripts into TTS lines`.

---

### Task 2: Transcript upload, runner parse and pilot

**Files:**
- Modify: `backend/ytds/api/elevenlabs.py` (`upload_sheet` ~l.131-171, `plan`/`_pilot_conv` ~l.189-213, `_make_pilot` ~l.259-272)
- Modify: `backend/ytds/eltts_runner.py` (`_stage_parse` ~l.180; module docstring file list l.6)
- Test: `backend/tests/test_el_api.py`, `backend/tests/test_runner_el.py`

**Interfaces:**
- Consumes: `parse_transcript(path, conv)` (Task 1).
- Produces: the upload route accepts `.txt`; `source == "transcript"` for such batches and their pilots; plan `pilot` for transcripts = `{"conv": <file name>, "lines": <=10, "chars": int}`; constant `TRANSCRIPT_PILOT_LINES = 10` in `api/elevenlabs.py`.

- [ ] **Step 1: Write failing API tests** in `test_el_api.py` (reuse `_upload`, `_el_ds`, `_video`, `env`):

```python
TXT = "এক।\nদুই।\n".encode()

def test_transcript_upload_creates_text_batch(env):
    client, store, runner, settings = env
    ds = _el_ds(store)
    r = _upload(client, ds, body=TXT, filename="Sonya.TXT", side="both")   # side ignored for text
    assert r.status_code == 200
    vid = r.json()["video_id"]
    assert vid.startswith("text_") and len(vid) == len("text_") + 11
    v = _video(store, ds, vid)
    assert (v["source"], v["side"], v["title"], v["status"]) == ("transcript", None, "Sonya.TXT", "queued")
    assert (video_dir(settings.data_dir, ds, vid) / "transcript.txt").read_bytes() == TXT
    assert _upload(client, ds, body=TXT, filename="again.txt").status_code == 409
    r = _upload(client, ds, filename="a.csv")
    assert r.status_code == 400 and "the file must be an .xlsx sheet or a .txt transcript" in str(r.json()["detail"])
```

  - `test_transcript_plan_pilot_is_first_ten_lines`: seed (as `test_plan_counts_and_pilot` does) a `source="transcript"` batch with 12 pending clips (`conv "s.txt"`, turns 1..12, parse done) plus one `skipped_dup` → `conversations == [{"conv": "s.txt", "lines": 12, "chars": <sum>, "dup": 1, "cut": 0}]` and `pilot == {"conv": "s.txt", "lines": 10, "chars": <sum of first 10>}`.
  - `test_transcript_pilot_keeps_source`: start with `pilot=True` (as `test_start_pilot_splits_first_conversation`) → batch `<vid>-pilot` has `source "transcript"`, 10 clips with turns 1..10. The existing sheet pilot test stays green unchanged.
- [ ] **Step 2: Write failing runner tests** in `test_runner_el.py` (reuse its fake TTS/Scribe and batch helpers):
  - `test_parse_picks_transcript_parser`: a batch with `source="transcript"`, title `"s.txt"`, `transcript.txt` = `"এক\nদুই।\n"` → after parse, `text_src == ["এক।", "দুই।"]`, `conv == "s.txt"`, turns `[1, 2]`, `context_prev is None`; generate calls `speak(..., context=None)`.
  - `test_second_transcript_skips_lines_already_generated`: batch A (`"এক।\nদুই।"`) generated to done; batch B (`"দুই।\nতিন।"`) parsed → states `["skipped_dup", "pending"]`.
- [ ] **Step 3: Run** — `uv run pytest tests/test_el_api.py tests/test_runner_el.py -q` → new tests FAIL.
- [ ] **Step 4: Implement**
  - `upload_sheet`: `suffix = Path(name).suffix.lower()`; `.xlsx` → as today (validates `side`); `.txt` → save as `transcript.txt`, id `"text_" + sha1[:11]`, `add_video(..., f"transcript:{name}", origin="elevenlabs", source="transcript", status="queued")`, `update_video(title=name, side=None)`; anything else → 400 with the Global copy (checked before reading the body). Keep the route path; update its docstring.
  - Pilot rows: `_pilot_rows(video, clips) -> tuple[str, list[dict]] | None`: for `source == "transcript"` → `(first pending clip's conv, _pending(clips)[:TRANSCRIPT_PILOT_LINES])`; else today's `_pilot_conv`. `plan` and `_make_pilot` use it; `_make_pilot` passes `source=parent["source"]`.
  - `_stage_parse`: `source == "transcript"` → `parse_transcript(dir / "transcript.txt", conv=v.get("title") or vid)`; else `parse_sheet` as today.
- [ ] **Step 5: Run** — `uv run pytest tests/test_el_api.py tests/test_runner_el.py tests/test_transcript.py -q` → PASS.
- [ ] **Step 6: Commit** — `feat(ytds): .txt transcript batches with a 10-line pilot`.

---

### Task 3: Eleven v4 Turbo and transcript provenance in export

**Files:**
- Modify: `backend/ytds/api/settings.py:18`, `backend/ytds/api/jobs.py:28` (comment)
- Modify: `backend/ytds/exporter.py` (`_synthetic_block` ~l.136-147)
- Test: `backend/tests/test_el_api.py`, `backend/tests/test_exporter.py`

**Interfaces:**
- Produces: `/api/settings` `tts.model_choices == ["eleven_v3", "eleven_v4", "eleven_v4_turbo"]`; each curation clip entry gains `"input": "transcript" | "sheet"` (its batch's `source`). The spec says "batch entries"; curation only has per-clip entries, so the field goes on each clip.

- [ ] **Step 1: Failing tests**
  - `test_create_elevenlabs_dataset_accepts_v4_turbo`: `POST /api/datasets` with `tts_model="eleven_v4_turbo"` (voice given, key set) → 200 and stored `tts_model == "eleven_v4_turbo"`; `"eleven_v5"` → 422.
  - Assert the three `model_choices` in the settings test.
  - `test_exporter.py`: an ElevenLabs export with one approved clip from a `source="transcript"` batch and one from a `source="sheet"` batch → curation clips' `input` are `"transcript"` and `"sheet"`; the transcript clip's `conv` is its file name.
- [ ] **Step 2: Run** — `uv run pytest tests/test_el_api.py tests/test_exporter.py -q` → FAIL.
- [ ] **Step 3: Implement** the tuple change and the per-clip `input` (look up each video's `source` once, as `stability` is).
- [ ] **Step 4: Run** — same command → PASS.
- [ ] **Step 5: Commit** — `feat(ytds): eleven_v4_turbo model choice; curation marks transcript clips`.

---

### Task 4: Studio frontend

**Files:**
- Modify: `frontend/src/types.ts` (`TtsModel` l.46, `source` union l.406)
- Modify: `frontend/src/studio/progressModel.ts` (l.27, l.133, l.153), `frontend/src/studio/VideoRail.tsx` (l.18, l.137), `frontend/src/studio/StudioApp.tsx` (l.330-336), `frontend/src/studio/SheetImport.tsx` (drop zone l.95-125, side toggle, pilot button/hint l.294-300), `frontend/src/studio/TopBar.tsx` (l.68), `frontend/src/components/Icon.tsx` (new `text` icon), `frontend/src/api.ts` (l.167 doc comment)
- Test: `frontend/src/__tests__/SheetImport.test.tsx`, `progressModel.test.ts`, `PrepareProgress.test.tsx`, `NewDataset.test.tsx`, `Studio.test.tsx`

**Interfaces:**
- Consumes: `video.source === "transcript"`, plan `pilot.lines` (Task 2); `model_choices` (Task 3).
- Produces: `export function isElBatch(v: { source: string }): boolean` in `progressModel.ts` (true for `sheet` and `transcript`); `TtsModel = "eleven_v3" | "eleven_v4" | "eleven_v4_turbo"`; `source: "youtube" | "local" | "sheet" | "transcript"`.

- [ ] **Step 1: Failing tests**
  - progressModel: a `source: "transcript"` video gets the ElevenLabs stage list. Update `PrepareProgress.test.tsx` l.129-132 to expect `["Read file", "Generate", "Prepare", "Scribe check", "Bangla script"]`.
  - SheetImport: the file input has `accept=".xlsx,.txt"`; text "Drop an .xlsx sheet or a .txt transcript"; hint "Text files: every line is spoken"; choosing `s.txt` calls the upload with filename `"s.txt"`.
  - SheetImport, transcript video with plan `pilot {conv: "s.txt", lines: 10, chars: 640}`: button "Generate pilot (first 10 lines, 640 credits)"; the hint does not say "sheet". Sheet videos keep today's button and hint.
  - NewDataset: the Model select has an option labelled "Eleven v4 Turbo" with value `eleven_v4_turbo`; choosing it sends `tts_model: "eleven_v4_turbo"`.
  - Studio: a transcript batch's rail row shows the `text` icon (assert the same way the existing sheet icon is found) and the header reads "Transcript" (" · Pilot" appended for a pilot).
- [ ] **Step 2: Run** — `npx vitest run` → the new tests FAIL.
- [ ] **Step 3: Implement** — replace both `source === "sheet"` checks with `isElBatch`; "Read sheet" → "Read file" (3 places); `text` icon = a page outline with three text lines in the same stroke style as `sheet`; TopBar options via an id→label map (`eleven_v3` → "Eleven v3", `eleven_v4` → "Eleven v4", `eleven_v4_turbo` → "Eleven v4 Turbo"), keeping whatever the existing NewDataset tests select by; SheetImport copy per Global Constraints.
- [ ] **Step 4: Run** — `npx vitest run` and `npx tsc --noEmit` → PASS, no type errors.
- [ ] **Step 5: Commit** — `feat(ytds-ui): .txt transcripts in Studio import; Eleven v4 Turbo option`.

---

### Task 5: Docs, full suites and browser check

**Files:**
- Modify: `docs/elevenlabs-tts.md` (Dataset: three models; new "Transcripts" section after "Sheets")

- [ ] **Step 1: Update the doc**: UTF-8 only, blank lines ignored, `turn` = line number, no context, pilot = first 10 lines, add it to an existing dataset to merge, lines already spoken in the dataset are skipped.
- [ ] **Step 2: Full suites** — backend `uv run pytest -q` → all pass (baseline 543+); frontend `npx vitest run` → all pass (baseline 266+); `npm run build` → succeeds.
- [ ] **Step 3: Browser check on the fake server** (commands in `docs/elevenlabs-tts.md` "Fake server"; `var-studio`, port 8766): create an ElevenLabs dataset with model Eleven v4 Turbo; upload a 14-line `.txt` (one line containing `FAIL`); pilot → 10 clips; Generate all → the other 4, pilot lines skipped, the FAIL line `failed`; review card shows no customer line; export → `curation.json` clips carry `"input": "transcript"`. Upload a second `.txt` overlapping 3 generated lines → the plan shows 3 duplicates. Screenshot Import, Generate and Review.
- [ ] **Step 4: Commit** — `docs(ytds): transcript batches and Eleven v4 Turbo`.
