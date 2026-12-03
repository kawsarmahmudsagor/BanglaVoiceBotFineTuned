# ElevenLabs sentence split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Split ElevenLabs pieces at inner sentence ends followed by a real pause, so clips can end there.

**Architecture:**
- Scribe word times are kept per piece (`pieces.words`).
- A pure `split_piece` cuts after a sentence-mark word followed by a pause of at least `end_pause_s`.
- `transcribe_a` splits and renumbers the pieces before persisting them.

**Tech Stack:** Python 3.12, FastAPI backend, sqlite store, pytest.

**Spec:** docs/superpowers/specs/2026-12-03-ytds-el-sentence-split-design.md

## Global Constraints

- Sentence marks: `।`, `?`, `!`.
- Split pause: `>= th.end_pause_s` (default 0.3 s).
- Word dict: `{"text": str, "start": float, "end": float}`, absolute seconds on the cut timeline.
- Local-model pieces never change. `words` is NULL for them.
- Never log or store API keys.

## Review Focus

1. Pieces kept from a failed earlier run: re-splitting must not change them (idempotent), and renumbering must
   keep time order.
2. Mixed videos (ElevenLabs and local pieces): renumbering interleaves them by `start_s`, and model A still gets
   only the local pieces.
3. A word with missing or `null` times from Scribe: no crash. It takes the previous word's time.
4. A split part with no words (impossible by construction): it must never be produced.
5. A regroup or retry of later stages reads `words` back as JSON, not as a string.

---

### Task 1: Word lists with absolute times

**Files:** Modify `backend/ytds/pipeline/elevenlabs.py`. Test `backend/tests/test_elevenlabs.py`.

**Interfaces:** Produces:
- `assign_words(words, pieces, offset_s) -> list[list[dict]]`
- `transcribe_pieces_el(...) -> list[dict | None]`, each dict `{"text": str, "words": list[dict]}`

- [ ] Update the tests:
  - `test_assign_words_midpoint_and_gap` expects word lists with absolute times.
  - `test_transcribe_pieces_el_*` expect `{"text", "words"}` dicts.
  - Add `test_assign_words_missing_times_take_previous`.
- [ ] Run the tests and watch them fail. Implement. Run them again and watch them pass.
- [ ] Commit `feat(ytds): ElevenLabs word lists with absolute times per piece`.

### Task 2: `split_piece`

**Files:** Create `backend/ytds/pipeline/sentsplit.py`. Test `backend/tests/test_sentsplit.py`.

**Interfaces:** Produces `split_piece(piece: dict, words: list[dict], min_pause_s: float) -> list[dict]`. Each
part is `{**piece, start_s, end_s, text, words}`, without `idx`.

- [ ] Write the tests:
  - `test_splits_at_mark_and_pause`
  - `test_short_pause_no_split`
  - `test_question_and_exclaim`
  - `test_last_word_mark_no_split`
  - `test_outer_edges_kept`
  - `test_idempotent`
  - `test_no_words_unchanged`
- [ ] Run them and watch them fail. Implement. Run them again and watch them pass.
- [ ] Commit `feat(ytds): split ElevenLabs pieces at sentence ends followed by a pause`.

### Task 3: Store the words, split in `transcribe_a`

**Files:** Modify `backend/ytds/store.py` (the `words` column and its migration) and `backend/ytds/runner.py`
(`_PIECE_KEYS`, `transcribe_a`). Test `backend/tests/test_runner.py` and `backend/tests/test_store.py`.

- [ ] Write the tests:
  - `test_pieces_gain_words` in the store tests.
  - `test_elevenlabs_pieces_split_at_inner_sentence_end`:
    - The fake ElevenLabs stage returns words with an inner `।` followed by a 0.5 s gap.
    - The pieces are split and renumbered 0..n-1.
    - `words` reads back as a list.
    - A clip ends at the inner end.
  - Update the fake `transcribe_el` to return dicts.
- [ ] Run them and watch them fail. Implement:
  - The `words` JSON is encoded on write and decoded in `store.pieces()`.
  - The split happens right after the ElevenLabs results are applied, then everything is renumbered by
    `(start_s, idx)`, then persisted.
- [ ] Run the full backend suite and watch it pass.
- [ ] Commit `feat(ytds): store Scribe word times and split pieces before grouping`.
