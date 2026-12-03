# YTDS: split ElevenLabs pieces at spoken sentence ends — design

Date: 2026-12-03. Sub-project: `youtube-tts-dataset/`. It builds on the ElevenLabs STT spec (2026-12-03) and the
pause-backed sentence ends spec (2026-12-03).

## 1. Problem

Many clips end mid-sentence: in the ElevenLabs SEO-course run, 116 of 218 kept clips had `incomplete_sentence`.

- Clips can only begin and end at piece boundaries.
- Pieces are VAD fragments of up to 10 s.
- Most sentence ends fall inside a piece. In that video, 884 sentence marks sit inside pieces, against 274 at piece
  ends.
- When a clip reaches `clip_max_s` without a usable end, it is closed mid-sentence.

## 2. Decision (user, 2026-12-03)

Option A: use ElevenLabs Scribe's word timestamps to split pieces at inner sentence ends. A split needs two
things:

- a text end: the word ends in `।`, `?` or `!`;
- a spoken end: at least `end_pause_s` (default 0.3 s) of silence before the next word.

Short pauses are never split, so a voice that carries on is never cut. That was the lesson of the rejected
forced-alignment resplit.

The local models' pieces are not changed; they have no reliable word times.

## 3. Data

- New piece column `words` (TEXT, JSON). It is a list of `{"text", "start", "end"}`, with times in seconds on the
  cut timeline (absolute, like `start_s`).
- It is set only for ElevenLabs pieces, and is NULL for local pieces and for older rows.
- It gets the same additive migration as `stt_source`.

## 4. Word mapping (`ytds/pipeline/elevenlabs.py`)

- `assign_words(words, pieces, offset_s)` returns one list of words per piece.
  - Each word is `{"text", "start", "end"}`, with absolute times (Scribe time + `offset_s`).
  - Placement is unchanged: the piece holding the word's midpoint, else the nearest piece.
  - A word without numeric times takes the time of the word before it. If there is no word before it, it takes the
    chunk start.
- `transcribe_pieces_el` returns `{"text", "words"}` or `None` per piece. The text is the words joined by spaces.

## 5. Splitting (`ytds/pipeline/sentsplit.py`)

`split_piece(piece, words, min_pause_s) -> list[dict]` splits the piece after word *k* when both hold:

- word *k* ends in a sentence mark;
- `words[k+1].start - words[k].end >= min_pause_s`.

The parts:

- The first part keeps the piece's `start_s`. The last part keeps its `end_s`.
- An inner boundary ends at word *k*'s `end` and starts at word *k+1*'s `start`. The real silence becomes the gap
  that `gaps_after` measures, so the pause rule accepts the boundary.
- Each part carries its own `words` and `text`, plus the piece's other fields (`range_idx`, `stt_source`).
- A piece with fewer than two words, no qualifying boundary, or no words is returned unchanged, as one part.
- The result is idempotent: splitting an already split piece changes nothing.

## 6. Runner (`transcribe_a`)

After the ElevenLabs pass:

- Every ElevenLabs piece is split with `end_pause_s` from the thresholds.
- All pieces, split ones and local ones, are renumbered `idx` 0..n-1 in time order.
- They are persisted before model A runs (as now).

Pieces kept from an earlier failed run keep their words, and splitting them again changes nothing. Later stages
are unchanged: grouping simply finds more pieces that end a sentence followed by a real pause.

## 7. Out of scope

- Re-transcribing old videos to get word times. That costs credits, and the user does it by re-adding the video.
- Manual trimming in review (option B).

## 8. Testing

- **`split_piece`:**
  - Splits at a mark followed by a pause of at least 0.3 s.
  - Does not split after a pause shorter than 0.3 s.
  - Does not split after the last word.
  - Handles `?` and `!`.
  - Keeps the outer edges.
  - Returns an unsplit piece unchanged.
  - Is idempotent.
- **`assign_words`:** absolute times, missing times, and the nearest-piece rule (existing cases kept).
- **Runner:**
  - An ElevenLabs piece with an inner sentence end plus pause is split and renumbered.
  - Clips end at that inner end.
  - `pieces.words` is stored.
  - A local-provider run is unchanged.
