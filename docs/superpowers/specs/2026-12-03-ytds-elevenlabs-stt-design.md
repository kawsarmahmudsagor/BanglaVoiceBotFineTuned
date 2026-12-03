# YTDS: ElevenLabs Scribe as an STT provider — design

Date: 2026-12-03. Sub-project: `youtube-tts-dataset/`. It builds on the Studio spec (2026-11-27) and the
pause-backed sentence ends spec (2026-12-03).

## 1. Goal

Add an "STT model provider" choice: **Local** (today's model A + model B pipeline, unchanged) or
**ElevenLabs** (Scribe batch transcription).

- With ElevenLabs, each piece gets one transcript. There is no A/B comparison.
- Scribe's own punctuation is used, so the LLM punctuation steps are skipped for those pieces and clips.
- Three API keys from free accounts are used in turn. Each free account has about 4.5 h of Scribe batch
  transcription.
- When all three keys are exhausted, transcription falls back to the local models (user decision).

## 2. Decisions taken with the user

| Question | Decision |
|---|---|
| All keys exhausted mid-run | Fall back to the local A/B models for the remaining audio and videos. |
| Punctuation with ElevenLabs | Keep Scribe's punctuation and skip the LLM for ElevenLabs text. The pause rule (`end_pause_s`) still decides clip ends. |
| Request size | Chunks of about 5 min, cut at pauses between pieces. Words are mapped back to pieces by timestamp. |
| Model | The most accurate batch model: `scribe_v3`. It can be overridden with `ELEVENLABS_MODEL`. No realtime model. |

## 3. Configuration

- `ELEVENLABS_API_KEYS`: comma-separated keys in `youtube-tts-dataset/.env` (git-ignored). Whitespace and
  empty entries are ignored.
- `ELEVENLABS_MODEL`: default `scribe_v3`.
- Store setting `stt_provider`: `local` (default) or `elevenlabs`, set on the Settings page.
  - Saving `elevenlabs` with no keys configured is refused with HTTP 422.
  - An unknown value read from the store counts as `local`.

## 4. ElevenLabs client (`ytds/pipeline/elevenlabs.py`)

### 4.1 Request

`POST https://api.elevenlabs.io/v1/speech-to-text`, `multipart/form-data`, header `xi-api-key`. Fields:

- `file`: the chunk audio as 16 kHz mono FLAC
- `model_id`
- `language_code=ben`
- `timestamps_granularity=word`
- `tag_audio_events=false`
- `diarize=false`

The response's `words` list is used: entries with `type == "word"`, with `text`, `start` and `end` in
seconds from the chunk start.

### 4.2 Key rotation

The client walks the keys in order and remembers which ones it has given up on, until the app restarts.

- **Exhausted:** HTTP 402, or HTTP 401 whose `detail.code` or message contains `quota`. The key is marked
  exhausted, and the same chunk is retried with the next key.
- **Dead:** HTTP 401 for any other reason (`invalid_api_key`). The key is marked dead, a warning is logged,
  and the next key is tried.
- **Transient:** HTTP 429, 5xx or a network error. Retry with the same key after 1, 2 and 4 s. If it still
  fails, the call raises `ElevenLabsFailed`.
- **No keys left:** the call raises `ElevenLabsExhausted`.
- **Other 4xx:** raises `ElevenLabsFailed` with the error message.

The client exposes:
- `available`: true when a usable key remains.
- `status()`: `{"keys": n, "exhausted": k, "dead": d, "model": model_id}`.

### 4.3 Chunks and word mapping

- `plan_chunks(pieces, max_s=300.0)` groups consecutive pieces of the same `range_idx`, in start order,
  broken or not, into chunks.
- When adding the next piece would make the chunk span more than `max_s`, the chunk closes. It closes at
  the boundary with the largest gap among the boundaries that leave the chunk at least `max_s - 60` s long.
  If no boundary qualifies, it closes before the piece.
- A single piece is never split.
- The chunk audio runs from 0.1 s before its first piece to 0.1 s after its last piece, taken from the
  vocals.
- `assign_words(words, pieces, offset_s) -> list[str]` places each word at its midpoint plus `offset_s`.
  It goes to the piece whose `[start_s, end_s]` contains that point, or else to the nearest piece. Each
  piece's text is its words in order, joined with single spaces, with Scribe's punctuation kept.
- `transcribe_pieces_el(pieces, vocals_wav, client, on_progress) -> list[str | None]` returns one result
  per piece.
  - `None` means not transcribed by ElevenLabs.
  - A chunk that raises `ElevenLabsFailed` gives `None` for its pieces, and the next chunk is still tried.
  - After `ElevenLabsExhausted`, every remaining chunk gives `None` without a request.
  - Progress counts pieces.

## 5. Pipeline changes (`runner.py`, `select.py`)

New piece column `stt_source`: `elevenlabs`, or NULL for local. It gets the same store migration as the
other new columns.

- **`transcribe_a`**
  - When the provider is `elevenlabs` and the client is `available`, run `transcribe_pieces_el` over all
    pieces. Pieces with text get `text_a` and `stt_source='elevenlabs'`.
  - Pieces left `None`, or every piece when ElevenLabs is not usable, go through model A as today.
    Model A is not loaded when no piece needs it.
  - The first fallback in a run publishes one log line: "ElevenLabs credits exhausted: using the local
    models", or, for a failed chunk, "ElevenLabs failed for part of <video>: using the local models".
  - The video's `model_a` records `elevenlabs:<model>` when every piece came from ElevenLabs, the model A
    option id when none did, and `elevenlabs:<model>+<option id>` when mixed.
- **`transcribe_b`:** only pieces whose `stt_source` is not `elevenlabs`. When there are none, model B is
  not loaded and `videos.model_b` stays NULL.
- **`punctuate_pieces`**
  - ElevenLabs pieces get `text = text_a` and `no_punct = 0`. `broken` is `route(text_a, dur) == "broken"`.
    No A/B pick and no LLM.
  - Local pieces are handled as today, but the LLM runs only over runs of consecutive local pieces. An
    ElevenLabs piece breaks a run.
- **`group` and `quality`:** unchanged.
- **`select`:** `select_clip` checks whether every row has `stt_source == 'elevenlabs'`.
  - If so: `text_a` is the joined text, `text_b` is `""`, `score_a` is computed and `score_b` is NULL,
    `cer` is NULL, `text_pick` is `a` and the flag is `None`. It is `dropped`/`bad_stt` when `score_a` is 0.
  - A clip with any local piece is handled as today.
- **`punctuate` (clip-level LLM):** a clip whose pieces are all ElevenLabs gets no LLM call.
  - `text_final = kept_text(c)` and `no_punct = 0`, through the same compare-and-set.
  - A trailing `...` or `…` still sets `incomplete_sentence` when the flag is empty.

## 6. Settings page and API

- `GET /api/settings` adds
  `"stt": {"provider": "local"|"elevenlabs", "keys": n, "exhausted": k, "dead": d, "model": "scribe_v3"}`.
- `PUT /api/settings` accepts `stt_provider`.
- Settings page, Transcription models section: a dropdown "STT model provider" with Local and ElevenLabs.
  - ElevenLabs is disabled when `keys == 0`.
  - Hint under it, for ElevenLabs: "Scribe `<model>` · `<n>` keys, `<k>` out of credits. When all are out,
    the local models take over."
- The model A/B dropdowns stay; they are the fallback.
- The stage-model list shows model A as "ElevenLabs `<model>` (fallback: `<model A label>`)" when the
  provider is ElevenLabs.

## 7. Errors and edge cases

- **Keys missing while the stored provider is `elevenlabs`** (`.env` edited): treated as not available, so
  local is used. The Settings page shows 0 keys.
- **Scribe returns no words for a chunk** (silence or music): its pieces get `""`. That text is
  `route`-broken and dropped later, the same as an empty local transcript.
- **Partial-video fallback:** local and ElevenLabs pieces can sit in the same video. A clip spanning both
  is treated as local in `select`, so it may get `disagree` and go to review.
- **Exhaustion state** is in memory only. A restart re-tries every key; a 402 costs nothing.

## 8. Testing

- Unit tests with a fake `httpx` transport, no network:
  - key rotation on 402 and on 401 quota
  - dead key on 401 invalid
  - 429 retried, then success
  - persistent 5xx gives `ElevenLabsFailed`
  - all keys exhausted gives `ElevenLabsExhausted`
  - `status()`
- Pure tests for `plan_chunks` (300 s limit, cut at the largest late gap, ranges never mixed) and for
  `assign_words` (midpoint, gap goes to the nearest piece).
- `transcribe_pieces_el`: a failed chunk gives `None` and later chunks are still tried; after exhaustion
  there are no more requests.
- Runner tests with a fake ElevenLabs stage:
  - All ElevenLabs: no model A/B loads, no LLM calls, no `disagree`, `text_final` is the Scribe text.
  - Exhaustion midway: the rest of the pieces get model A + B, and the LLM runs only over local runs.
  - Provider `local` is unchanged.
- Store migration for `pieces.stt_source`.
- Settings API: 422 without keys, `stt` block in GET.
- Frontend Settings test: the dropdown, the disabled option, the hint.
- A live smoke test (`network` marker, about 10 s of audio) runs only when the user asks.
