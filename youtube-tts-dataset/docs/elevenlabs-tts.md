# ElevenLabs TTS batches

A Studio dataset can be built from a script sheet spoken by an ElevenLabs cloned voice instead of from YouTube
videos. Each line of the sheet becomes one clip: ElevenLabs speaks it, the audio is trimmed, Scribe checks what
was said, and you review every clip by hand before it is exported. Nothing is approved automatically.

Design: [spec](../../docs/superpowers/specs/2026-12-08-ytds-elevenlabs-tts-dataset-design.md),
[plan](../../docs/superpowers/plans/2026-12-08-ytds-elevenlabs-tts-dataset.md).

## Key

| Variable | Default | Meaning |
|---|---|---|
| `ELEVENLABS_TTS_KEY` | empty | The key of the account that owns the cloned voice. TTS calls use it. Never commit it. |
| `ELEVENLABS_API_KEYS` | empty | Scribe keys (the same ones the STT provider uses), used in turn for the speech check. |
| `ELEVENLABS_BASE_URL` | `https://api.elevenlabs.io` | Point it at the fake server for credit-free checks (below). |

Put them in `youtube-tts-dataset/.env` or the repo-root `.env`; process environment variables win over both.
The key values are never shown: the Settings API only reports `tts.key_set`.

## Dataset

In the Studio choose **New dataset**, set **Source** to **ElevenLabs voice**, then pick the **Voice** (your
cloned voices) and the **Model** (Eleven v3, Eleven v4 or Eleven v4 Turbo: `eleven_v3`, `eleven_v4`,
`eleven_v4_turbo`). One dataset uses one model; to try another, make a second small dataset and run a pilot. An ElevenLabs dataset has four steps: Import,
Generate, Review, Export. Its rail lists **Batches** (one per sheet) instead of videos.

## Sheets

An `.xlsx` workbook, one worksheet per conversation. The first row of every worksheet needs the headers
`ক্রেতা` (customer) and `বিক্রেতা` (seller); each following row is one turn. Choose the **Side to generate**
(Seller or Customer) before you drop the file. For each line:

- whitespace is collapsed, a `.` at a word end becomes `।`, and a line without `।`, `?` or `!` at the end
  gets `।` (so the character totals can be a little above the raw sheet's);
- a line already generated in this dataset (or earlier in the same batch) is a **duplicate** and is skipped;
- a line with a cut-off character (U+FFFD) is **cut off** and skipped;
- the line before it on the other side is kept as context and shown on the review card.

The plan lists every worksheet with its lines, characters, duplicates and cut-off lines, the total, and the
credits left on the key. One character costs one credit.

## Transcripts

A plain-text `.txt` file works as well as a sheet: drop it on the same Import panel. Every non-empty line is one
clip, spoken with no context (the Side choice only applies to sheets).

- The file must be UTF-8 (Notepad: *Save as* → Encoding *UTF-8*). A UTF-16 ("Unicode") file is refused with *the
  transcript must be UTF-8 text*; a file with no text line is refused with *the transcript has no lines*.
- Blank lines are skipped but still counted, so a clip's line number is its line in the file.
- Each line gets the same clean-up as a sheet line: collapsed spaces, a word-final `.` becomes `।`, a missing end
  mark adds `।`, a line with U+FFFD is skipped as cut off.
- **Pilot:** the first 10 lines still to generate (a text file has no worksheets).
- **Merging:** upload a transcript into an existing ElevenLabs dataset (same voice and model) to add its clips to
  the same export. Lines already spoken anywhere in the dataset are skipped as duplicates, so a longer file that
  repeats an earlier one only pays for the new lines.
- `curation.json` marks each clip's `input` as `transcript` or `sheet`; `conv` is the file name and `turn` the
  line number.

## Generate

Set the **Credit cap** (it defaults to the smaller of the plan and the credits left; a cap below the plan shows
where generation will stop) and the **Stability**: Creative 0.0, Natural 0.5 (default), Robust 1.0.
`similarity_boost` is 0.75 and the language is `bn`. Two lines are spoken at a time; a failed request is
retried after 1, 2, 4 and 8 s. Audio comes as `pcm_24000` (`mp3_44100_128` when the account cannot have PCM).

The batch then runs: **Read sheet**, **Generate** (lines and credits used), **Prepare** (silence trimmed, a
50 ms lead-in and exactly 0.3 s of end pause; a clip under 1.0 s is dropped), **Scribe check** (`ben`; CER
above 0.15 flags the clip `mismatch`; when Scribe cannot be reached the clip is flagged `not_checked`) and **Bangla script** (the LLM writes English words in Bangla script; when the
LLM is down or its output breaks the guard, the clip keeps the sheet text and is flagged `script_guard`).

### Pilot

**Generate pilot** runs only the first worksheet that has lines to generate. Listen to its clips in
Review; **Generate all with these settings** then runs the rest of the sheet with the pilot's cap and
stability. Lines the pilot already spoke are skipped as duplicates.

### Pause and resume

A batch pauses, without failing, when it reaches the credit cap (*Credit cap reached.*), when the key has no
credits left (*Out of ElevenLabs credits.*) or when the key is rejected (*Key rejected: check
ELEVENLABS_TTS_KEY.*). The Generate step shows the reason, an editable **Credit cap** and **Resume**: it raises
the cap when you changed it and continues with the lines not spoken yet. Lines already paid for are never sent
again, also after a restart.

## Review

The filters are All, Needs review, Mismatch, Failed, Approved and Rejected. A generated clip's card shows the
audio with trim handles, the customer's line it answers, the **Dataset text** (editable, saved as you type),
the **Original line** and **What Scribe heard** with the differences marked and its CER.

- **Regenerate** speaks the line again with a new seed (it asks first and says how many credits it costs);
  **Reset text from new take** replaces the dataset text with the new take's.
- **Take N of M** steps through the takes; **Use this take** makes the shown take the clip's audio.
- **Approve** / **Reject** decide the clip. A failed line can be regenerated but not approved.

## Export

**Export dataset** writes only approved clips, as for any dataset: `wavs/<batch_id>_<idx:04d>.wav`,
`metadata.csv` with the Bangla-script text and `curation.json`, whose batch entries carry
`"synthetic": true`.

## Fake server (no credits)

Tests use mocked HTTP; browser checks use a local fake that answers the same TTS, Scribe, voices and
subscription calls without spending anything:

```powershell
cd youtube-tts-dataset/backend
uv run python -m ytds.devtools.fake_elevenlabs --port 8799
```

Then start the app against it with a separate data folder and port, never the live `var/` or 8765:

```powershell
$env:ELEVENLABS_TTS_KEY='fake'; $env:ELEVENLABS_API_KEYS='fake'
$env:ELEVENLABS_BASE_URL='http://127.0.0.1:8799'
$env:YTDS_DATA_DIR='var-studio'; $env:YTDS_PORT='8766'; $env:YTDS_EXPORT_DIR='var-studio/import'
uv run python -m ytds
```

- `FAKE_EL_CREDITS` (read on every request) caps the characters it serves; `POST /fake/credits
  {"credits": n}` changes it while it runs. Use a low value to see a batch pause, then raise it and Resume.
- A line containing `FAIL` gets HTTP 500 (a failed line).
- Each distinct text gets its own tone and the fake Scribe hears it back by tone. After 500 distinct texts the
  tones repeat and the fake hears an older text: restart the fake between large batches, or use that on
  purpose to see a mismatch.
