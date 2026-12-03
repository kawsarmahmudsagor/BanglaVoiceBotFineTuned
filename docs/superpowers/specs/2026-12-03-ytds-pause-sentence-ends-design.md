# YTDS: sentence ends need a real pause — design

Date: 2026-12-03. Sub-project: `youtube-tts-dataset/` (see the 2026-11-27 Studio spec).

## 1. Problem

Clips are meant to end on complete sentences, but many sound cut off. Listening tests on the two reviewed
videos (`8IP47aRU2BA`, `fV_hhDyr4dI`) showed why:

- The LLM places `।` by grammar. In run-on spoken Bangla, the speaker often keeps going in tone with no pause
  where the text has a `।`. A clip that ends there sounds unfinished even when no word is cut.
- Grouping (`group.py`) treats any piece whose text ends in `।?!.` as a sentence end. That includes pieces that
  were hard-split at `piece_max_s` with no pause behind them: 55 of 173 sentence-ending pieces in 8IP47aRU2BA and
  72 of 152 in fV_hhDyr4dI have under 0.1 s of silence after them.
- The next clip starts right after such a boundary, so its start sounds abrupt too.
- `...` counts as a sentence end because `"."` is in `_TERMINATORS`.
- The clip-level punctuation pass (`_stage_punctuate`) re-punctuates each clip's text alone. It often ends the
  text with `...`: 27 clips in 8IP47aRU2BA, some of them not flagged `incomplete_sentence`.

Ruled out by tests in the same session:
- **Splitting pieces at sentence ends with CTC forced alignment.** Cut ends were clean, but the result
  still sounded unfinished and the next clip's start sounded bad.
- **YouTube captions as the transcript.** Their auto-caption CER was higher than model A's.

A pause of 0.3 s or more after a `।` sounded clearly finished. Shorter pauses did not.

## 2. Goal

A clip ends only where the text has a sentence end **and** the speaker paused. Every clip boundary is then a
real pause, which fixes both the clip's end and the next clip's start. The LLM gets the pause positions, so its
punctuation follows the audio and not only the grammar.

Accepted cost: fewer complete clips per video. An offline estimate at 0.3 s with 8–30 s clips gives about
20 of 37 minutes of complete clips for 8IP47aRU2BA and very few for fV_hhDyr4dI, whose speaker rarely
pauses. Clips without a valid end stay flagged `incomplete_sentence`, as today.

## 3. Design

### 3.1 New threshold `end_pause_s`

- `Thresholds.end_pause_s: float = 0.3`: the shortest pause after a piece that lets a sentence end there.
- A **pause after piece k** means the start of the next piece in the same range minus the end of piece k.
- The last piece of a range always counts as a pause: the audio ends or a splice follows.
- Settings page: new field "Shortest pause that ends a sentence" (s, step 0.05), with the hint "A clip ends
  only on a full stop followed by at least this much silence." It is validated like the others: a number of 0
  or more.

### 3.2 Clip length defaults

- `clip_min_s` changes from 15.0 to 8.0, and `clip_max_s` from 25.0 to 30.0. Chatterbox accepts 3–30 s.
- Wider bounds give the stricter rule more places to end a clip.
- Store migration, once only, with a new marker key `thresholds_migrated_v2`: stored values still at the
  old defaults (15.0 and 25.0) move to the new ones. A value the user set is left alone. This follows the
  existing `thresholds_migrated` pattern.

### 3.3 Grouping rule (`group.py`)

- `ends_sentence(text)` is false for text ending in `...` or `…`. A single `.`, `।`, `?` or `!` is still an end.
- `group_pieces` sets `gap_after` on each piece first, as defined in 3.1, so that `_group_segment` can see it.
- A piece **ends a sentence** only when `ends_sentence(text)` holds and `gap_after >= th.end_pause_s`. This
  replaces every `ends_sentence(...)` check inside `_group_segment`: the in-window close, the cap fallback
  and the tail.
- Unpunctuated grouping (`punctuated=False`) is unchanged.

### 3.4 Pause markers for the LLM

- Marker: `‖` (U+2016), surrounded by spaces. It marks a pause of `end_pause_s` or more.
- The words guard ignores it: `_PUNCT` in `punct.py` gains `‖`.

**Prompt.** `PUNCT_SYSTEM` in `llm.py` is rewritten to say:
- Keep the same words in the same order.
- Only add or change punctuation marks (`। ? ! ,` and quotes).
- Put a sentence end (`।`, `?` or `!`) only directly before `‖`. Elsewhere the speaker did not stop: use a
  comma or no mark.
- Never write `...` or `…`.
- Keep every `‖` where it is.

**Piece pass.** `punctuate_in_context(texts, punct, ..., pauses=None)` gains `pauses: list[bool] | None`,
where `pauses[k]` means a pause follows piece k.
- When a window joins pieces, it puts ` ‖ ` after each piece k with `pauses[k]`, including the window's
  last piece.
- `_split_back` treats `‖` like any lone mark: it stays with the word before it. Then every `‖` is removed
  from the parts, with spacing tidied.
- The runner's `_stage_punctuate_pieces` passes `pauses` from the same `gap_after` rule. Range ends count as
  pauses.

**Clip pass.** `_stage_punctuate` builds the clip's machine text with markers.
- The text joins the clip's pieces, each with its picked model's text: `text_a` or `text_b`, by the clip's
  `text_pick`.
- It inserts ` ‖ ` after each piece whose `gap_after >= end_pause_s`, including the clip's last piece.
- The LLM output has every `‖` removed before it is stored.
- The compare-and-set and machine-text checks keep using `kept_text(c)`, the unmarked join. This is the
  same text as today, so `_machine_text` and reviewer edits behave as before.
- Clips whose `text_source` is `translated` keep today's handling.
- If the stored `text_final` ends in `...` or `…` and the clip's `flag` is empty, the flag becomes
  `incomplete_sentence`.

### 3.5 What does not change

- VAD pieces, ASR, A/B selection, quality filters, export and the review UI.
- Reviewed videos are never regrouped (`_reviewed`).
- Existing clips keep their boundaries. The new rule applies to videos processed after the change and to
  unreviewed videos regrouped by "Retry LLM".

## 4. Errors and edge cases

- **The LLM drops or moves `‖`.** Harmless. Markers are removed after the call, and grouping enforces the
  pause rule itself.
- **The LLM changes words.** The guard rejects the output as today: `no_punct`, and the piece never ends a
  sentence.
- **The LLM is down.** Unchanged: `no_punct`. If the whole range is down, grouping falls back to unsplit.
- **`end_pause_s` of 0.** Every `।` piece end qualifies, which is today's behaviour apart from the `...` fix.

## 5. Testing

Unit tests, no GPU, no network:

- **`test_group.py`**
  - A piece ending in `।` with a gap under `end_pause_s` does not end a clip.
  - With a gap of `end_pause_s` or more it does.
  - The last piece of a range counts as a pause.
  - `...` and `…` are not sentence ends.
  - Update existing tests whose pieces touch (gap 0) and relied on a `।` ending there.
- **`test_punct.py`**
  - Markers are inserted after paused pieces, including the window's last piece.
  - `_split_back` and the strip leave no `‖` in the output.
  - The words guard ignores `‖`.
  - `pauses=None` behaves as today.
- **`test_runner.py`**
  - The piece stage passes `pauses`.
  - The clip stage sends marked text, stores unmarked text, and flags a trailing `...`.
- **`test_store.py`**: the v2 migration moves 15/25 to 8/30 once and leaves custom values alone.
- **`test_config.py` / frontend `Settings.test.tsx`**: the new field and its defaults.

Manual check after merge (user): process one video with LLM_GPU=vm. Listen to a few clips for ends and starts.
