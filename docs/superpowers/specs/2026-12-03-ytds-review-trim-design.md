# YTDS: trim clips by hand in review

Date: 2026-12-03. Status: approved in chat, awaiting written-spec review.

## Why

Many clips from the ElevenLabs pipeline still hold an incomplete sentence (a sentence that starts or ends
inside the clip). The automatic sentence split (spec 2026-12-03-ytds-el-sentence-split) helps only new
ElevenLabs pieces; the local-fallback part of a video has no word times at all. The user wants to fix such
clips while reviewing: keep the complete part, throw away the rest of the audio and its text.

## What the user said

- Trim, not split: the cut-off part is discarded. One clip stays one clip.
- Mark the cut by clicking a word in the text ("End here" / "Start here"), plus waveform handles.
- Left and right arrow keys move the selected handle.
- Must work on the videos already in review (no pipeline re-run).

## Assumptions (mine)

- Trim only: the new span is always inside the clip's original span. No extending.
- Arrow step 20 ms; Shift + arrow 100 ms.
- Minimum kept length 1.0 s.
- No LLM call after a trim; the user's text is final.

## Design

### Data

`clips` gets three new nullable columns, set the first time a clip is trimmed and never overwritten after:

| column | meaning |
|---|---|
| `cut_from_start_s` REAL | `start_s` before the first trim |
| `cut_from_end_s` REAL | `end_s` before the first trim |
| `cut_from_text` TEXT | `text_final` before the first trim |

`start_s` / `end_s` / `text_final` hold the trimmed values. Export, the clip audio endpoint and every
length check already read `start_s` / `end_s`, so a trimmed clip exports trimmed with no exporter change.

A pipeline re-run of a video (`replace_clips`) rebuilds its clips and loses the trims; that is the
existing behaviour for text edits too.

### API

`PATCH /api/datasets/{id}/clips/{clip_id}` (existing) accepts two more optional fields:

- `start_s`, `end_s` (float). Rules, checked against the original span
  (`cut_from_*` if set, else the current `start_s` / `end_s`):
  - `orig_start - 1e-6 <= start_s < end_s <= orig_end + 1e-6`, else 422 "the cut must stay inside the clip";
  - `end_s - start_s >= 1.0`, else 422 "a clip must keep at least 1 s".
  - Either may be sent alone; the other keeps its current value.
  - On the first bounds change, `cut_from_start_s`, `cut_from_end_s` and `cut_from_text` are filled.
- `reset: true` restores `start_s`, `end_s`, `text_final` from `cut_from_*` and clears the three columns.
  422 if the clip was never trimmed. `reset` with any other field: 422.

The response is the clip as today, plus the new columns.

`GET /api/datasets/{id}/clips/{clip_id}/words` (new) returns
`{"words": [{"text", "start", "end"}]}`: the Scribe words from `pieces.words` of the clip's video whose
`[start, end]` lies inside the clip's **original** span, in time order. Empty list when no piece in the
span has words (local models, legacy datasets).

`GET .../clips/{clip_id}/audio` keeps serving the current (trimmed) span; its cached slice is already
rebuilt when the frame count changes. It gains `?span=orig`, which serves the original span
(`cut_from_*`, or the current span on an untrimmed clip) from its own cache file `{clip_id}.orig.wav`.
The review card loads `?span=orig` for its waveform and player and plays only the part between the
handles. Other players (clip tiles) use the trimmed URL with `?s=<start_s>&e=<end_s>` added, so the
browser does not serve the old slice from its cache.

### Review card (frontend)

The card shows the clip's **original** span on the waveform, so trimmed-off audio can be brought back.

- **Handles.** A start and an end handle over the waveform. Drag one, or click it to select it. With a
  handle selected, `←` / `→` move it 20 ms, `Shift` + arrow 100 ms. Handles are kept inside the original
  span, at least 1.0 s apart. The parts outside the handles are greyed. Space plays only the kept part
  (playback starts at the start handle and stops at the end handle).
- **Clickable words.** Under the Final text box, the final text is shown as word buttons. Clicking a word
  opens two actions:
  - **End here**: keeps the text up to and including this word; places the end handle at the matching
    timed word's end + 0.1 s (clamped before the next word's start and inside the span).
  - **Start here**: keeps the text from this word on; places the start handle at the matching timed
    word's start − 0.05 s (clamped after the previous word's end and inside the span).
  The text box updates at once (the user can still edit it by hand).
- **Matching words to times.** Text words and timed words match by position only when their counts are
  equal (the LLM step may change the count; local clips have no times). When they don't match, a word
  click trims the text only, the handle stays, and a hint reads
  "No word times for this clip — set the handle by ear."
- **Save cut / Reset.** Moving a handle marks the cut unsaved. **Save cut** sends `start_s`, `end_s` and
  `text_final` in one PATCH. **Reset** (shown when the clip has `cut_from_start_s`) sends `reset: true`.
  **Approve** with an unsaved cut saves the cut in the same request as the approval.
- **Keys.** Existing keys stay (Space, Enter, R, J, K). The arrows act only with a handle selected and
  focus outside the text box. `Esc` deselects the handle.
- The header "Length" shows the kept length. A "Trimmed" pill shows on trimmed clips.

## Not in scope

Splitting a clip in two, extending past the original span, re-punctuating trimmed text with the LLM,
trimming on the legacy Review page (`pages/Review.tsx`) if it does not use `ReviewCard`.

## Testing

Backend (pytest):
- bounds inside the span save and fill `cut_from_*` once; a second trim keeps the first originals;
- start ≥ end, outside the span, and under 1.0 s give 422;
- `reset` restores span and text and clears the columns; `reset` on an untrimmed clip gives 422;
- the words endpoint returns only words inside the original span, in order, and `[]` with no words;
- `audio?span=orig` of a trimmed clip has the original span's length; plain `audio` has the trimmed length;
- export of a trimmed clip uses the trimmed span.

Frontend (vitest):
- arrow keys move the selected handle by 20 ms / 100 ms and stop at the span edges and the 1 s minimum;
- with matching counts, "End here" trims the text and moves the end handle to word end + 0.1 s;
- with mismatched counts, "End here" trims the text only and shows the hint;
- Save cut sends one PATCH with `start_s`, `end_s`, `text_final`; Reset sends `reset: true`;
- Approve with an unsaved cut sends the bounds with the approval.
