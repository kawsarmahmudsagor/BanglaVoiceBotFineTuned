# YTDS Review Trim Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the reviewer trim a clip's start/end (audio and text together) from the review card.

**Architecture:** Three new nullable clip columns hold the pre-trim span and text; `PATCH /clips/{id}` gains
`start_s`/`end_s`/`reset`; a new `/words` endpoint serves Scribe word times inside the original span; the audio
endpoint gains `?span=orig`. The frontend gets a pure `trimModel.ts` (clamp, nudge, word snap, text cut) and a
`TrimBar` overlay on the waveform inside `ReviewCard`.

**Tech Stack:** FastAPI + sqlite (`backend/ytds`), pytest; React + TS + vitest (`frontend/src`).

**Spec:** `docs/superpowers/specs/2026-12-03-ytds-review-trim-design.md`

All paths below are under `youtube-tts-dataset/`.

## Global Constraints

- Trim only: `orig_start - 1e-6 <= start_s < end_s <= orig_end + 1e-6`; kept length `>= 1.0` s.
- `cut_from_start_s`, `cut_from_end_s`, `cut_from_text` are set on the first bounds change only; `reset` clears them.
- Arrow step 20 ms, Shift + arrow 100 ms. End snap = word end + 0.1 s (≤ next word start); start snap = word start − 0.05 s (≥ previous word end); both clamped to the original span.
- Word ↔ time match only when the final-text word count equals the timed-word count; otherwise hint text exactly: `No word times for this clip — set the handle by ear.`
- Existing keys unchanged (Space, Enter, R, J, K, Ctrl+Enter); arrows act only with a handle selected and focus outside inputs; Esc deselects.
- Backend tests: `backend/.venv/Scripts/python.exe -m pytest -q` from `backend/` (main checkout's venv; `-m` puts the worktree's `ytds` first). Frontend: `npx vitest run`, `npx tsc --noEmit` in `frontend/`.

## Review Focus

- A clip trimmed twice: the second PATCH must keep the first `cut_from_*` values (reset goes to the true original).
- `PATCH` with `text_final` + bounds + `status: approved` in one request: all three applied, approval checks the new text.
- Approved clips re-trimmed: still allowed, status unchanged.
- Browser cache: after Save cut, the tile/other players must not replay the old slice (`?s=&e=` query).
- Card player playing past the end handle (timeupdate lag): playback must pause at/after the end handle and restart from the start handle.

---

### Task 1: Store columns + PATCH bounds/reset

**Files:**
- Modify: `backend/ytds/store.py` (CLIP_COLS, schema, `_NEW_CLIP_COLS`)
- Modify: `backend/ytds/api/review.py` (`ClipPatch`, `patch_clip`)
- Test: `backend/tests/test_api.py`

**Interfaces:**
- Produces: clip dict keys `cut_from_start_s`, `cut_from_end_s`, `cut_from_text`; `ClipPatch.start_s: float|None`, `end_s: float|None`, `reset: bool|None`.

- [ ] **Step 1: Write failing tests** in `test_api.py` (use `_dataset_with_clips(store, [{"start_s": 10.0, "end_s": 20.0, "text_final": "এক দুই তিন।"}])`):
  - `test_trim_saves_bounds_and_originals_once`: PATCH `{start_s: 11, end_s: 18, text_final: "এক দুই।"}` → 200, clip `start_s==11`, `end_s==18`, `cut_from_start_s==10`, `cut_from_end_s==20`, `cut_from_text=="এক দুই তিন।"`. Second PATCH `{end_s: 15}` → `start_s==11`, `end_s==15`, `cut_from_end_s==20`.
  - `test_trim_rejects_bad_bounds`: `{start_s: 9.5}` 422; `{end_s: 20.5}` 422; `{start_s: 15, end_s: 15}` 422; `{start_s: 12, end_s: 12.9}` 422; after a trim to 11–18, `{start_s: 10.2}` → 200 (still inside the original).
  - `test_trim_reset_restores`: trim then `{reset: true}` → `start_s==10`, `end_s==20`, `text_final=="এক দুই তিন।"`, all `cut_from_*` None. `{reset: true}` again → 422. `{reset: true, end_s: 15}` → 422.
  - `test_trim_with_approve_in_one_request`: `{end_s: 15, text_final: "এক।", status: "approved"}` → status approved, end 15, text "এক।".
- [ ] **Step 2: Run** `python -m pytest -q tests/test_api.py -k trim` — Expected: FAIL (fields ignored / columns missing).
- [ ] **Step 3: Implement.** Add the three columns to the CREATE TABLE, `CLIP_COLS`, and `_NEW_CLIP_COLS` (REAL, REAL, TEXT). In `patch_clip`: pop `reset`/`start_s`/`end_s`; reset path restores and nulls; bounds path computes original span from `cut_from_*` or current values, validates (messages from the spec), fills `cut_from_*` when `cut_from_start_s is None`, then the existing text/approve logic runs on the merged fields.
- [ ] **Step 4: Run** the `-k trim` tests, then the full backend suite — Expected: PASS.
- [ ] **Step 5: Commit** `feat(ytds): trim a clip's span from review (PATCH start_s/end_s/reset)`.

### Task 2: Words endpoint + original-span audio

**Files:**
- Modify: `backend/ytds/api/review.py`
- Test: `backend/tests/test_api.py`

**Interfaces:**
- Consumes: Task 1 columns.
- Produces: `GET /api/datasets/{id}/clips/{clip_id}/words` → `{"words": [{"text","start","end"}]}`; `GET .../audio?span=orig`.

- [ ] **Step 1: Write failing tests:**
  - `test_clip_words_inside_original_span`: clip 10–20; `store.replace_pieces` (or the existing piece-insert helper) with two pieces whose `words` are `[{"text":"a","start":9.0,"end":9.5},{"text":"b","start":10.2,"end":10.6}]` and `[{"text":"c","start":19.0,"end":19.8},{"text":"d","start":20.1,"end":20.5}]` → words `["b","c"]` in order. After trimming to 11–18 the result is still `["b","c"]`. A clip with no pieces → `{"words": []}`.
  - `test_clip_audio_orig_span`: vocals 30 s zeros, clip 10–20 trimmed to 11–18 → `audio` frames `7*SR`, `audio?span=orig` frames `10*SR` (read the response bytes with `sf.read(io.BytesIO(...))`).
- [ ] **Step 2: Run** `-k "words or orig_span"` — Expected: FAIL 404 / wrong length.
- [ ] **Step 3: Implement.** Words: iterate `store.pieces(ds, clip.video_id)`, flatten `p["words"] or []`, keep `orig_start - 1e-6 <= w.start and w.end <= orig_end + 1e-6`, sort by start. Audio: `span: Literal["orig"] | None = None`; orig uses `cut_from_*` when set, cache file `{clip_id}.orig.wav`.
- [ ] **Step 4: Run** the tests, then the full suite — Expected: PASS.
- [ ] **Step 5: Commit** `feat(ytds): clip words and original-span audio for review trimming`.

### Task 3: Frontend trim model (pure)

**Files:**
- Create: `frontend/src/components/trimModel.ts`
- Test: `frontend/src/__tests__/trimModel.test.ts`

**Interfaces:**
- Produces:
  - `type Span = { start: number; end: number }` (seconds, absolute, same timeline as clips)
  - `MIN_KEEP_S = 1.0`, `STEP_S = 0.02`, `BIG_STEP_S = 0.1`, `END_PAD_S = 0.1`, `START_PAD_S = 0.05`
  - `nudge(span: Span, orig: Span, which: "start"|"end", delta: number): Span` — clamps to `orig` and the 1 s minimum
  - `type TimedWord = { text: string; start: number; end: number }`
  - `textWords(text: string): string[]` (split on whitespace)
  - `wordsMatch(text: string, words: TimedWord[]): boolean` (equal counts, counts > 0)
  - `cutText(text: string, index: number, which: "start"|"end"): string` (keeps words through/from index, joined with single spaces)
  - `snapTime(words: TimedWord[], index: number, which: "start"|"end", orig: Span): number`
  - `NO_TIMES_HINT = "No word times for this clip — set the handle by ear."`

- [ ] **Step 1: Write failing tests:** nudge by ±0.02 and ±0.1; stop at `orig` edges; start cannot pass `end - 1.0`; end cannot pass `start + 1.0`. `cutText("এক দুই তিন।", 1, "end") === "এক দুই"`, `(…, 1, "start") === "দুই তিন।"`. `snapTime` end: word end 12.0, next start 12.05 → 12.05; next start 12.5 → 12.1; last word near orig end clamps to `orig.end`. Start: word start 11.0, prev end 10.98 → 10.98; prev end 10.5 → 10.95; first word clamps to `orig.start`. `wordsMatch` true on equal counts, false on 3 vs 4 and on 0 words.
- [ ] **Step 2: Run** `npx vitest run src/__tests__/trimModel.test.ts` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the functions.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(ytds-ui): pure trim model for review cuts`.

### Task 4: Review card trimming UI

**Files:**
- Modify: `frontend/src/types.ts` (Clip: `cut_from_start_s?`, `cut_from_end_s?`, `cut_from_text?`; ClipPatch: `start_s?`, `end_s?`, `reset?`)
- Modify: `frontend/src/api.ts` (`getClipWords`, `clipAudioUrl(id, clipId, opts?: {orig?: boolean; s?: number; e?: number})`, `getClipAudio(id, clipId, orig?)`)
- Create: `frontend/src/components/TrimBar.tsx` (two handle buttons + greyed regions, absolutely positioned over the waveform)
- Modify: `frontend/src/components/Waveform.tsx` (optional `orig` prop → loads the original span)
- Modify: `frontend/src/components/ReviewCard.tsx`
- Modify: `frontend/src/components/StudioReview.tsx` (tile/other audio URLs get `s`/`e`; `onApprove` passes the cut)
- Modify: styles file holding `.rcard` / `.wave` rules
- Test: `frontend/src/__tests__/ReviewCard.test.tsx`

**Interfaces:**
- Consumes: Task 3 exports; Task 1/2 API.
- Produces: `ReviewCard` prop `onApprove(text: string, cut?: {start_s: number; end_s: number})`; `TrimBar` props `{orig: Span; span: Span; selected: "start"|"end"|null; onSelect; onChange(span)}`.

- [ ] **Step 1: Write failing tests** (mock `../api` `getClipWords` and `patchClip`; Waveform stays mocked). Clip 10–20, text `"এক দুই তিন।"`:
  - click the "End handle" button, `ArrowLeft` ×5 → Length `9.9 s`; `Shift+ArrowLeft` → `9.8 s`; `Escape`, then `ArrowLeft` → still `9.8 s`.
  - words `[{এক,10.2,10.6},{দুই,11.0,11.4},{তিন।,12.0,12.5}]`: click word `দুই`, then `End here` → textarea `"এক দুই"`, end = 11.4 + 0.1 = 11.5 → Length `1.5 s`.
  - words of a different count: click `দুই`, `End here` → textarea `"এক দুই"`, hint `NO_TIMES_HINT` visible, Length unchanged `10.0 s`.
  - `Save cut` → `patchClip("ds1", id, {start_s: 10, end_s: 11.5, text_final: "এক দুই"})`; with `cut_from_start_s: 10, cut_from_end_s: 20` on the clip, `Reset` → `patchClip(..., {reset: true})`.
  - Enter with an unsaved cut → `onApprove("এক দুই", {start_s: 10, end_s: 11.5})`.
  - existing ReviewCard tests still pass (keys unchanged).
- [ ] **Step 2: Run** `npx vitest run src/__tests__/ReviewCard.test.tsx` — Expected: new tests FAIL.
- [ ] **Step 3: Implement.** Card state: `orig` (from `cut_from_*` or start/end), `span`, `selected`, `words`, `hint`, `cutDirty`. The `<audio>` loads `clipAudioUrl(..., {orig: true})`; on play set `currentTime = span.start - orig.start` when outside the kept part; on `timeupdate` pause when past `span.end - orig.start`. Word buttons under the textarea; clicking one shows `End here` / `Start here`. Arrow keys in `keyHandler` before the switch: only when `selected` and not typing. Length metric shows `span.end - span.start`. "Trimmed" pill when `cut_from_start_s != null` or `cutDirty`. StudioReview's approve handler sends `{status: "approved", text_final, ...cut}` in one `patchClip`; on Save cut/Reset, update the clip in its list with the server response.
- [ ] **Step 4: Run** `npx vitest run` and `npx tsc --noEmit` — Expected: all PASS, no type errors.
- [ ] **Step 5: Commit** `feat(ytds-ui): trim clips in review with word clicks, handles and arrow keys`.

### Task 5: Docs

- [ ] Update `README.md` review section: trimming, keys (`←`/`→`, Shift, Esc), Reset, "pipeline re-run loses trims". Commit `docs(ytds): review trimming`.
