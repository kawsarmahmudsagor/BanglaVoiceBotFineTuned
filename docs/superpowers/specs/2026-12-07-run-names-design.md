# Readable run names

Date: 2026-12-07. Approved in chat (the user waived the written-spec review).

## Goal

Every run shows a human-readable name, for example `Sonya · IndicF5 · from base · Dec 7`, in the platform's runs pages,
the voice agent, the TTS playground and the STT playground. The run id (`r-86c911af`) stays as the key in URLs,
folders and logs, and is still shown small next to the name.

## Decisions (user)

- Auto name plus rename. Every run gets an automatic name, and the user can rename it in the platform. Clearing the
  name brings the auto name back.
- Voice-first format.
- Shown in all four places.
- Storage approach A: the platform database holds the name, and `name.json` in the run folder mirrors it, so the voice
  agent and the playgrounds read names from disk without needing the platform running.

## Auto name

`<who> · <model> · <start or data> · <date>`, made once, when the run is created.

- **who**:
  - TTS: the speaker labels of the training data with any `(...)` dropped (`Farhan(premium)` becomes `Farhan`),
    distinct and sorted, joined with ` + ` (`Farhan + Sonya`). If there are no labels, or the only label is
    `default`, the dataset name is used. If the manifest cannot be read, the dataset name is used.
  - STT: `STT`.
- **model**: IndicF5, Chatterbox, CosyVoice, Whisper turbo, Whisper, Qwen3-ASR or FastConformer, matched on the base
  model id or the backend. Anything else uses the last part of the base model id. ` LoRA` is appended when
  `method.type` is `lora`.
- **start or data**:
  - TTS: `from base`, or `from <parent who> <parent date>` for a warm start.
  - STT: the training dataset name, then `from <parent who> <parent date>` for a warm start.
- **date**: the run's creation date in UTC, as `Dec 7`.
- A name already used by another run gets ` (2)`, ` (3)` and so on.

## Storage and API

- New nullable `run` columns `auto_name` and `name` (the user's rename), added by Alembic migration 0005.
  Display name = `name or auto_name or id`.
- `POST /api/runs` sets `auto_name` and writes `<run_dir>/name.json`, creating the folder. The executor already uses
  `mkdir(exist_ok=True)`.
- `name.json` holds `{"run_id", "name", "auto_name"}`, where `name` is the display name.
- `PATCH /api/runs/{id}` with `{"name": str | null}`:
  - the name is stripped and must be 80 characters or fewer;
  - an empty string or null clears it;
  - the call rewrites `name.json` and returns the run.
- Existing runs: `GET /api/runs` fills in a missing `auto_name`, oldest first so parents are named before children,
  and writes `name.json`. This runs once per run, because the name is stored.
- `GET /api/runs` and `GET /api/runs/{id}` gain `name` (display), `auto_name` and `custom_name`. The detail also gains
  `parent_name`.

## Display

- Platform:
  - The runs list shows the name with the id small below it.
  - The run detail header shows the name, the id and a Rename control.
  - The parent link shows the parent's name.
  - Compare shows names.
  - The model registry pages are unchanged: the user has uncommitted edits there.
- Voice agent, TTS playground and STT playground: a run label starts with the `name.json` name and ends with
  `(r-xxxx)`. The eval score is kept. A run folder without `name.json` keeps today's label.

## Out of scope

The model registry names, folder and URL ids, and the YTDS model paths.
