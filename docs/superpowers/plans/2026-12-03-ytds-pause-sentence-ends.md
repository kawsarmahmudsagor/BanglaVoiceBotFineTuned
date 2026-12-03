# YTDS pause-backed sentence ends — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A clip ends only on a sentence end that is followed by a real pause, and the LLM punctuates knowing
where the pauses are.

**Architecture:**
- One helper in `group.py` computes the pause after each piece.
- Grouping, the piece punctuation pass and the clip punctuation pass all use it.
- Pauses reach the LLM as `‖` markers. They are stripped before anything is stored.
- A new threshold `end_pause_s` controls the rule. The clip length defaults widen to 8–30 s.

**Tech Stack:** Python 3.12, pydantic, sqlite, pytest. React + TypeScript + vitest for the Settings field.

**Spec:** `docs/superpowers/specs/2026-12-03-ytds-pause-sentence-ends-design.md`

All paths below are relative to `youtube-tts-dataset/`. Run the backend tests from `backend/` with
`.venv/Scripts/python.exe -m pytest -q`. Run the frontend tests from `frontend/` with `npx vitest run`.

## Global Constraints

- `end_pause_s` default 0.3. `clip_min_s` default 8.0. `clip_max_s` default 30.0.
- Pause marker: `‖` (U+2016), written as ` ‖ ` with spaces on both sides.
- The last piece of a range always counts as paused.
- `...` and `…` never end a sentence. A single `.`, `।`, `?` or `!` does.
- A stored text (`pieces.text`, `clips.text_final`) never contains `‖`.
- Reviewer-edited or approved clips are never overwritten: keep the existing compare-and-set.
- The Settings label is "Shortest pause that ends a sentence". The hint is "A clip ends only on a full stop
  followed by at least this much silence."

## Review Focus

1. **The LLM returns `‖` glued to a word** (for example `যাই।‖`). The marker must still be stripped. The
   words guard must still pass, and the piece split must still line up. Tested in Task 3.
2. **A broken piece sits between two pieces.** Its own start still bounds the pause after the previous
   piece, since it is the next piece in the range. Tested in Task 2.
3. **A clip whose last piece is the last of its range.** It gets a trailing marker and may end with `।`.
   Tested in Task 4.
4. **A stored custom `clip_max_s` of 25.0 typed by the user before the first v2 migration.** Indistinguishable
   from the default, so it is migrated. Accepted, and noted in the spec's "once only" rule. No test.
5. **`end_pause_s` of 0.** Every `।` piece end qualifies. Tested in Task 2.

---

### Task 1: Threshold `end_pause_s`, new clip defaults, v2 migration

**Files:**
- Modify: `backend/ytds/config.py` (`Thresholds`)
- Modify: `backend/ytds/store.py:120-140` (migration block)
- Test: `backend/tests/test_store.py`, `backend/tests/test_config.py`

**Interfaces:**
- Produces: `Thresholds.end_pause_s: float = 0.3`. `Thresholds.clip_min_s = 8.0`. `Thresholds.clip_max_s = 30.0`.

- [ ] **Step 1: Write the failing tests**
  - `test_config.py::test_threshold_defaults_pause_rule`: asserts `Thresholds().end_pause_s == 0.3`,
    `clip_min_s == 8.0` and `clip_max_s == 30.0`.
  - `test_store.py::test_threshold_migration_v2_moves_old_defaults`:
    - Store a thresholds JSON with `clip_min_s` 15.0 and `clip_max_s` 25.0, and `thresholds_migrated='1'` already set.
    - Open `Store`.
    - Assert `get_thresholds()` gives 8.0 / 30.0 and `end_pause_s == 0.3`.
  - `test_store.py::test_threshold_migration_v2_keeps_user_values`: with 12.0 / 20.0 stored, the values stay
    12.0 / 20.0.
  - `test_store.py::test_threshold_migration_v2_runs_once`:
    - After the first open, save 15.0 / 25.0 with `set_thresholds`.
    - Reopen.
    - The values stay 15.0 / 25.0.
- [ ] **Step 2: Run them and see them fail.** `pytest tests/test_config.py tests/test_store.py -q` should
  give 4 failures.
- [ ] **Step 3: Implement.**
  - Add the field and the new defaults, with a comment that cites the listening test.
  - In `store.py`, add a second once-only block with marker key `thresholds_migrated_v2`. Map
    `("clip_min_s", 15.0, 8.0)` and `("clip_max_s", 25.0, 30.0)`, the same pattern as the v1 block.
  - Run v1 first, then v2: a DB still at 2/15 goes 2→15→8 and 15→25→30.
  - Update existing tests that assert 15/25 as the default after migration.
- [ ] **Step 4: Run them and see them pass.** `pytest tests/test_config.py tests/test_store.py -q` should
  give 0 failures.
- [ ] **Step 5: Commit** `feat(ytds): end_pause_s threshold, 8-30 s clip defaults, v2 migration`.

### Task 2: Grouping ends only at pause-backed sentence ends

**Files:**
- Modify: `backend/ytds/pipeline/group.py`
- Test: `backend/tests/test_group.py`

**Interfaces:**
- Consumes: `Thresholds.end_pause_s` (Task 1).
- Produces:
  - `gaps_after(pieces: list[dict]) -> dict[int, float]`: keyed by piece `idx`. The value is the next piece
    of the same `range_idx` (by `start_s`) `start_s` minus this piece's `end_s`, or `math.inf` when the
    piece is the last of its range. Broken pieces count as next pieces.
  - `ends_sentence(text: str) -> bool`: false for a trailing `...` or `…`.

- [ ] **Step 1: Write the failing tests** in `test_group.py`, using `TH = Thresholds()`.
  - `test_ellipsis_is_not_sentence_end`: `ends_sentence("আমি যাই...")` and `ends_sentence("আমি যাই…")` are
    false. `ends_sentence("আমি যাই.")` is true.
  - `test_gaps_after_same_range_and_last`: pieces at (0,0–5,r0), (1,5.2–9,r0, broken), (2,9.5–12,r0),
    (3,0–4,r1) give `{0: ≈0.2, 1: ≈0.5, 2: inf, 3: inf}`.
  - `test_sentence_end_without_pause_does_not_close`:
    - Pieces 0–8 MID, 8–16 END, 16–24 MID, 24.4–32 END, with `TH` at defaults (8–30, `end_pause_s` 0.3).
    - The gap after piece 1 is 0, so it is not an end. One clip holds pieces [0,1,2,3] with flag `None`.
  - `test_sentence_end_with_pause_closes`: the same pieces with piece 2 starting at 16.4. Clip 0 is
    `[0,1]`. The next clip starts at piece 2.
  - `test_end_pause_zero_restores_text_rule`: with `TH.model_copy(update={"end_pause_s": 0})`, the
    touching pieces close at piece 1.
- [ ] **Step 2: Fix the existing tests.** Update the tests whose touching pieces relied on a `।` end: give
  their sentence-end pieces a ≥0.3 s gap, and set clip bounds explicitly
  (`TH = Thresholds(clip_min_s=15, clip_max_s=25)`) where a test's numbers assume 15–25. Keep each test's
  intent.
- [ ] **Step 3: Run them and see them fail.** `pytest tests/test_group.py -q`.
- [ ] **Step 4: Implement.**
  - `_TERMINATORS` stays. `ends_sentence` first rejects text ending in `...` or `…`.
  - `group_pieces` computes `gaps_after(pieces)` and stores `p["gap_after"]` on copies of the pieces.
  - In `_group_segment`, a local `ends(k)` means `ends_sentence(seg[k]["text"])` and
    `seg[k]["gap_after"] >= th.end_pause_s`. It replaces all four `ends_sentence(...)` uses: the cap
    fallback list, the in-window close, the tail `keep` and the tail `ends` list.
  - The output dict keys are unchanged.
- [ ] **Step 5: Run them and see them pass.** `pytest tests/test_group.py -q`.
- [ ] **Step 6: Commit** `feat(ytds): a clip ends only on a sentence end followed by a pause`.

### Task 3: Pause markers in the punctuation pass and prompt

**Files:**
- Modify: `backend/ytds/pipeline/punct.py`, `backend/ytds/llm.py` (`PUNCT_SYSTEM`)
- Test: `backend/tests/test_punct.py`

**Interfaces:**
- Produces:
  - `PAUSE_MARK = "‖"` in `punct.py`.
  - `strip_pauses(text: str) -> str`: removes every `‖`, collapses runs of spaces, and drops a space left
    before a punctuation mark.
  - `punctuate_in_context(texts, punct, on_progress=None, size=..., edge=..., pauses: list[bool] | None = None)`.
  - `punctuate(text, llm)` is unchanged, but its returned text never contains `‖`.

- [ ] **Step 1: Write the failing tests.**
  - `test_guard_ignores_pause_mark`: `words_unchanged("আমি যাই ‖ তুমি", "আমি যাই। ‖ তুমি,")` is true.
  - `test_strip_pauses`: `strip_pauses("আমি যাই। ‖ তুমি ‖")` equals `"আমি যাই। তুমি"`, and
    `strip_pauses("যাই।‖তুমি")` equals `"যাই। তুমি"`.
  - `test_punctuate_strips_marks`: a fake LLM returning `"আমি যাই। ‖ তুমি এসো। ‖"` for that input gives
    `("আমি যাই। তুমি এসো।", False)`.
  - `test_in_context_inserts_marks_after_paused_pieces`:
    - A recording fake `punct` captures its input. Use texts `["আমি যাই", "তুমি এসো", "সে বসে"]` with
      `pauses=[True, False, True]`.
    - The captured joined text is `"আমি যাই ‖ তুমি এসো সে বসে ‖"`.
    - The returned pieces contain no `‖`.
  - `test_in_context_mark_glued_to_word`: the fake returns `"আমি যাই।‖ তুমি এসো সে বসে।‖"`. The pieces are
    `["আমি যাই।", "তুমি এসো", "সে বসে।"]`.
  - `test_in_context_without_pauses_unchanged`: with `pauses=None`, the joined text has no `‖` (today's behaviour).
- [ ] **Step 2: Run them and see them fail.** `pytest tests/test_punct.py -q`.
- [ ] **Step 3: Implement.**
  - `_PUNCT` gains `‖`.
  - `punctuate` returns `strip_pauses(out)` after the guard passes.
  - In `punctuate_in_context`, `attempt` builds the joined text from the non-empty piece texts, adding
    ` ‖ ` after piece k when `pauses and pauses[k]`.
  - Before `_split_back`, normalise glued marks to tokens: `text.replace("‖", " ‖ ")`. The split then
    treats them as lone marks.
  - Apply `strip_pauses` to each part.
  - Rewrite `PUNCT_SYSTEM` with the spec 3.4 rules. Keep the existing sentences about not fixing
    spelling, not translating and output-only, then add:
    - The text may contain `‖`, marking places where the speaker paused.
    - Put `।`, `?` or `!` only directly before a `‖`.
    - Where there is no `‖`, the speaker did not stop: use a comma or no mark.
    - Never write `...` or `…`.
    - Keep every `‖` where it is.
- [ ] **Step 4: Run them and see them pass.** `pytest tests/test_punct.py tests/test_llm.py -q`.
- [ ] **Step 5: Commit** `feat(ytds): pause markers guide LLM punctuation`.

### Task 4: Runner passes pauses to both punctuation passes and flags trailing ellipses

**Files:**
- Modify: `backend/ytds/runner.py` (`_stage_punctuate_pieces`, `_stage_punctuate`)
- Test: `backend/tests/test_runner.py`

**Interfaces:**
- Consumes: `gaps_after` (Task 2). `PAUSE_MARK`, `strip_pauses` and `punctuate_in_context(..., pauses=)`
  (Task 3). `Thresholds.end_pause_s` (Task 1).
- Produces: a module helper `marked_clip_text(clip: dict, pieces: list[dict], end_pause_s: float) -> str`
  in `runner.py`.
  - It takes the clip's pieces: same `range_idx`, midpoint inside the clip, the same rule as
    `_stage_select`.
  - It joins each piece's `text_b` when `clip["text_pick"] == "b"`, else its `text_a`, skipping empty texts.
  - It adds ` ‖ ` after each piece whose gap is at least `end_pause_s`, the last piece included.
  - Without pieces (legacy clips) it returns `kept_text(clip)`.

- [ ] **Step 1: Write the failing tests** in `test_runner.py`, reusing the `env` fixture and the patterns of
  `test_pieces_punctuated_in_context`.
  - `test_piece_punctuation_gets_pause_marks`:
    - Three pieces in one range, with gaps of 0.5 s and then 0.0 s.
    - The fake LLM records its input.
    - The input contains `"‖"` after piece 0 and after piece 2, the range end, but not after piece 1.
    - The stored `pieces.text` has no `‖`.
  - `test_clip_punctuation_marks_and_strips`:
    - A clip over those pieces.
    - The LLM input ends with `" ‖"`.
    - The stored `text_final` has no `‖`.
  - `test_clip_trailing_ellipsis_flags_incomplete`:
    - The fake LLM returns the words plus `"..."`.
    - The clip's `flag` becomes `incomplete_sentence` when it was `None`.
    - A clip already flagged `disagree` keeps `disagree`.
  - `test_marked_clip_text_legacy_without_pieces`: returns `kept_text(clip)`.
- [ ] **Step 2: Run them and see them fail.** `pytest tests/test_runner.py -q -k "pause or ellipsis or marked"`.
- [ ] **Step 3: Implement.**
  - **Piece stage:** compute `gap = gaps_after(out)` once. For each run, pass
    `pauses=[gap[p["idx"]] >= th.end_pause_s for p in run]`.
  - **Clip stage:**
    - Load `self.store.pieces(ds, vid)` once.
    - Call `self.stages.punctuate(marked_clip_text(c, pieces, th.end_pause_s), self.llm)`.
    - The update stays compare-and-set against the snapshot. Add `flag="incomplete_sentence"` to the same
      update when the result ends with `...` or `…` and `c["flag"]` is falsy.
- [ ] **Step 4: Run the full backend suite.** `pytest -q` should report 0 failures.
- [ ] **Step 5: Commit** `feat(ytds): punctuation passes see pauses; trailing ellipsis flags the clip`.

### Task 5: Settings field

**Files:**
- Modify: `frontend/src/types.ts` (`Thresholds`), `frontend/src/pages/Settings.tsx` (`FIELDS`)
- Test: `frontend/src/__tests__/Settings.test.tsx`

**Interfaces:**
- Consumes: the API returns `end_pause_s` inside the thresholds (Task 1, pydantic dump).

- [ ] **Step 1: Write the failing test.**
  - Add `end_pause_s: 0.3` to the fixture.
  - `renders the pause field`: the label "Shortest pause that ends a sentence" is shown with value 0.3.
- [ ] **Step 2: Run it and see it fail.** `npx vitest run src/__tests__/Settings.test.tsx`.
- [ ] **Step 3: Implement.**
  - Add `end_pause_s: number` to `Thresholds`.
  - Add a `FIELDS` entry after `piece_gap_s` with the Global Constraints label and hint, unit "s" and
    step "0.05".
- [ ] **Step 4: Run the checks.** `npx vitest run`, then `npx tsc --noEmit`. Both should show 0 errors.
- [ ] **Step 5: Commit** `feat(ytds): Settings field for end_pause_s`.
