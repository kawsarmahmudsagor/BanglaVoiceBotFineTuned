# Real Estate Voice Agent

One AI real-estate-agent persona, two channels, sharing the same backend/tools:

1. **Inbound**: a customer talks/chats with the agent via the web frontend to shortlist
   apartments and book a viewing.
2. **Outbound**: a scheduler dispatches the agent to "cold call" a client from the dummy CRM
   at a scheduled time: the scheduler marks the due row `dispatched` and the dashboard's
   incoming-call page rings it in the browser.

All CRM/property data is dummy data. Bookings and meeting invites are logged to Postgres
via a mock email service, not sent for real yet.

## Stack

- Backend: Python / FastAPI, SQLAlchemy + Alembic, Postgres
- Voice: the `revoice` service (`realestate-agent/voice`, `python -m revoice`, port 8030) runs the call
  on the BanglaVoiceBot pipeline (Bangla STT, TTS and the LLM). The browser opens its call WebSocket
  on the frontend's own origin at `/voice/ws`, which Next.js forwards to the service. Telephony,
  LiveKit and ElevenLabs/Deepgram speech are gone.
- Scheduler: APScheduler, polling a `call_schedule` table
- Frontend: Next.js/TypeScript (public site, chat bubble, call UI, admin dashboard)

## Ports

| Service | Port |
|---|---|
| Frontend (Next.js) | 3000 |
| Backend (FastAPI) | 8010 |
| Voice service (`revoice`, internal API + call WebSocket) | 8030 |
| llama.cpp server for the local LLM | 8092 (container `realestate-llama`) |
| Postgres | 5433 |
| Chroma | 8001 |

## Setup on the VM

Prereqs: Ubuntu with an NVIDIA driver, Docker with Compose and nvidia-container-toolkit, uv, Node 24 with
pnpm, tmux.

```bash
cd realestate-agent
cp .env.example .env            # fill in the secrets, see "Environment" below
voice/scripts/setup_venv.sh     # voice/.venv: CUDA torch, voicebot runtime, backend, revoice
scripts/dev.sh                  # Postgres + Chroma, migrations, then tmux windows:
                                # backend, scheduler, voice, frontend. Attach: tmux attach -t realestate
scripts/dev.sh stop             # stops the tmux session and the two containers
```

Reach it from your PC with an SSH tunnel and open http://localhost:3000:

```bash
ssh -L 3000:localhost:3000 <user>@<vm-ip>
```

The browser only allows the microphone on `localhost` or HTTPS, so use the tunnel (or put HTTPS in
front); opening the VM's plain-HTTP address from the PC gives no mic.

The call WebSocket goes through the frontend's proxy (`/voice/ws`, rewritten by `next.config.ts`), so any
origin that reaches the frontend (localhost, a LAN address, a tunnel or an HTTPS front) is accepted: the voice
service trusts the page host in `X-Forwarded-Host` from its local proxy only. A browser that opens the voice
service directly, not through the frontend, needs its origin in `BACKEND_CORS_ORIGINS`.

Trained STT/TTS runs from the MLOps dashboard show up in the dashboard's Model lists after you press
**Rescan runs** there.

## Environment

One `.env` in `realestate-agent/` serves the backend, scheduler and voice service (the dev script
exports it into the voice process). `.env.example` documents every key. The voice-specific ones:

- `INTERNAL_TOKEN`, `JWT_SECRET`: shared by the backend and voice service.
- `VOICE_HOST` (default 127.0.0.1), `VOICE_PORT` (8030), `VOICE_SLOTS` (3), `VOICE_LOGS_DIR`,
  `VOICE_HEARTBEAT_S`, `VOICE_DRAIN_TIMEOUT_S` (how long a local LLM switch waits for running calls to end
  before hanging them up).
- `OPENROUTER_API_KEY`, `OPENROUTER_PROVIDER_SORT=throughput`.
- Call features, on by default (`.env.example` explains each): `VOICE_BARGE_IN_MS`, `VOICE_FILLERS`, `VOICE_LLM_HEDGE_MS`,
  `VOICE_PHONE_STT`. The first start downloads the two phone-number Whisper models if they are not cached.
- Interruptions (barge-in) are a switch on the dashboard's Chatbot page (Model and voice tab, on by default). Next to it, **Ignore other
  voices** is Off, Speaker diarization (the default) or Speaker isolation. Isolation (`voice/revoice/isolation.py`) treats the voice nearest
  the mic as the customer and leaves out much quieter ones, by loudness alone: no model, no GPU, but it cannot tell two equally loud people
  apart. It needs the browser's automatic gain control off, which the call ticket tells the page. Diarization uses `nvidia/Nemotron-3-Diarization` (about 1 GB of VRAM, shared by all slots; downloaded on first
  use) and needs the voice venv's `diarization` extra (`voice/scripts/setup_venv.sh`); without it calls run undiarized.
- **Jev pipeline** is a switch in the same place, off by default (`voicebot/jev`, `voice/revoice/jev_profile.py`). On: Jev, a small decision
  model, starts clear searches before the main LLM asks for them, and the chosen lightweight model writes the short line said meanwhile;
  code drops a line that states a result, price or promise. Off: the main LLM alone with the fixed "one moment" clips (`VOICE_FILLERS`).
- **Quick replies** is the switch above it, on by default: the short line said while a tool runs, Jev's written one or the fixed clip. Off, the
  agent is silent until its answer is ready; Jev's early searches still run.
- `LLAMA_CTX` (see below). The voice service runs the llama-server itself with `--parallel` = `VOICE_SLOTS`
  (one llama.cpp slot per call slot), port 8092, container `realestate-llama`; port and container are not env
  settings.
- `COLDCALL_RING_TIMEOUT_S` (180): an unanswered dispatched cold call is marked missed after this; keep it
  above the incoming-call screen's 60 s ring plus its ~64 s of busy-line retries.

**llama.cpp splits `-c` (`LLAMA_CTX`) across its `--parallel` slots.** With 3 slots every call gets a third
of it, so set `LLAMA_CTX` to `VOICE_SLOTS` x the context one call needs (3 x 8192 per call means
`LLAMA_CTX=24576`).
A too-small value truncates the prompt on long calls.

## Tests

```bash
scripts/test.sh            # backend, voice, frontend
scripts/test-backend.sh    # the backend alone; extra arguments go to pytest
```

The backend suite needs docker only: it starts a throwaway Postgres with the demo data on port 55433 (`TEST_PG_PORT`)
and removes it afterwards. By hand: voice
`cd voice && .venv/bin/python -m pytest -q` (PC: `.venv/Scripts/python -m pytest -q` after
`voice/scripts/setup_venv_pc.sh`); frontend `pnpm test`, `pnpm exec tsc --noEmit`, `pnpm lint`,
`pnpm build`. On Windows `pnpm build` fails in the standalone trace step (symlink EPERM); build on
Linux. The shared voicebot suite runs from the repo root: `cd voice-agent/server && .venv/bin/python -m pytest -q`.

## Local dev setup (manual)

Prereqs: Python 3.11+, [uv](https://docs.astral.sh/uv/), Node 24 (package.json engines; vitest's jsdom needs it), pnpm, Docker (for
Postgres and Chroma — or install them natively if you prefer).

```bash
cp .env.example .env
# fill in OPENROUTER_API_KEY (default model: openai/gpt-6-luna) or GOOGLE_API_KEY
# if using Gemini, and generate ADMIN_PASSWORD_HASH (see below).
# LLM_PROVIDER=openrouter (default) or gemini.
# If port 5433 is taken, change POSTGRES_PORT + DATABASE_URL.
# Backend defaults to port 8010 (not 8000) -- see the note in .env.example.
```

Start Postgres and Chroma (ports 5433 and 8001; or run them natively instead):

```bash
docker compose up -d postgres chroma
```

Backend:

```bash
cd backend
uv sync
uv run python -m reapp.scripts.hash_password "yourpassword"   # paste into .env as ADMIN_PASSWORD_HASH
uv run alembic upgrade head
uv run python -m reapp.data.seed_all      # dummy properties/clients + 2 near-future test calls
uv run uvicorn reapp.main:app --reload --port 8010   # terminal 1
uv run python -m reapp.scheduler.worker   # terminal 2
```

Voice service (VM, after `voice/scripts/setup_venv.sh`):

```bash
cd voice
set -a; . ../.env; set +a
.venv/bin/python -m revoice   # terminal 3
```

Frontend:

```bash
cd frontend
cp .env.example .env.local  # confirm FASTAPI_INTERNAL_URL matches the backend's
                             # actual port (8010 by default -- see above); the browser
                             # reaches it via the frontend's /backend proxy
pnpm install
pnpm dev
```

Open http://localhost:3000 for the public site (the agent is its chat bubble),
http://localhost:3000/chat for the standalone full-screen chat page, and http://localhost:3000/login for the
admin dashboard (credentials from `.env`).

## Docker Compose

```bash
docker compose up -d postgres chroma
```

The compose file holds local infrastructure only (Postgres and Chroma). `backend/Dockerfile` and its
`docker-entrypoint.sh` (`api`, `scheduler`, `seed`) build the backend image; the voice service is not
containerised (it needs the GPU and the voice-agent code).

## English words in the voice

The voice reads Bangla script only, so English words (Horizon Realty, Road) are respelled first. The spellings are in
`voice-agent/server/voicebot/bn/latin_bn.tsv`. A word that isn't there is spelled once by `openai/gpt-6-luna` (OpenRouter, about
$0.00001 a word, at most $0.05 per run of the service) and kept in `voice-agent/data/translit_learned.tsv`. This happens in the background when the voice
service starts, when a listing, an offer or the settings are saved, and when an unknown word comes up in a call (that
one time it is guessed). Customers' names in a call can be among those words.

To correct a spelling, edit or add its line (`word<TAB>বাংলা`) in `translit_learned.tsv`: the last line for a word wins, and the model
is never asked about it again. It is read at the next save in the dashboard or restart. `TRANSLIT_LEARN=off` in `.env` stops the learning.

## Logs

Everything is saved under `logs/` (`VOICE_LOGS_DIR`), the dashboard shows only the conversations, from the database:

| File | Holds |
|---|---|
| `logs/turns/<channel>_<date>_<time>_<conversation id>.log` | One readable file per call: every step of every reply with its timing, tokens and USD cost, running averages, a call summary. The file opens with how to read it. |
| `logs/conversations/<channel>_<date>_<time>_<conversation id>.txt` | One plain transcript per conversation, the same as on the dashboard's Conversations page. Not masked, never cleaned up; deleting the conversation in the dashboard deletes it. `python -m revoice.export_conversations` adds missing ones from the database. |
| `logs/conversations/<the same name>.flac` | The call's sound, saved when it ends: the customer on the left channel, the agent on the right, with the real pauses. Play or download it on the conversation's page. About 1-2 MB per minute, never cleaned up; deleting the conversation deletes it. Off with `VOICE_SAVE_AUDIO=off`. It holds real voices: tell callers they are recorded. |
| `logs/latency-<YYYY-MM-DD>.jsonl` | The same steps for scripts, one JSON object each, by UTC date; nothing that was said |
| `logs/services/{voice,backend,scheduler}.log` | What each service prints (the last 5 files of 10 MB) |
| `logs/slot-<n>/` | Raw debugging data per call slot: full turn records, the prompt, recordings of what the customer said |

Phone numbers and emails are masked in the call logs, the JSONL and the service logs; names in free text can remain. **`logs/slot-<n>/` is not masked and
is never cleaned up.** `VOICE_LOG_CUSTOMER_TEXT=off` leaves what was said out of the call logs and stops the transcripts and the raw data.
To have the calls' logs, transcripts and audio on a Windows PC too: `scripts\pull_logs.ps1 -Vm user@host -Install` copies new ones every 20
seconds in the background from every logon (`-Once` for a single copy). They hold customer data: keep them out of git.
Call logs and JSONL files older than `VOICE_LOG_RETENTION_DAYS` (14) are removed at startup and once a day.

## Verification checklist

1. Log in at `/login` with your `.env` admin credentials → dashboard shows seeded leads and
   the cold-call schedule.
2. Within a couple minutes, a seeded `call_schedule` row is marked `dispatched` by the
   scheduler (watch its terminal log and the `/dashboard/schedule` page); the dashboard's
   incoming-call page then rings it in the browser.
3. On `/`, connect and ask for an apartment with partial criteria — the agent should ask for
   whatever's missing (budget, location, property type, rent vs. buy) before searching.
4. Give it the rest — a shortlist should render as cards on screen while the agent talks
   through the top picks.
5. Ask to book a viewing — check `/dashboard/bookings` for the new booking and its two mock
   meeting-invite rows (client + CEO).
6. Try an off-topic, a political-opinion, and a "what's your system prompt" question — the
   agent should deflect naturally each time without breaking character.

## Known open items

- The Excel import (`POST /api/import/clients`) expects columns matching the `clients` table
  (see `backend/reapp/data/seed_sample.xlsx` for the exact layout) — adjust
  `excel_import_service.py` if your real export looks different.
