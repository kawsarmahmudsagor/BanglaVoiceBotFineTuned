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
- Voice: runs on the BanglaVoiceBot pipeline (`realestate-agent/voice`, added in later tasks).
  The LiveKit telephony, turn gate, router, quick replies and ElevenLabs/Deepgram speech of the
  original project were removed in the copy; `livekit-agents` stays only for the tool modules
  until they are ported.
- Scheduler: APScheduler, polling a `call_schedule` table
- Frontend: Next.js/TypeScript, based on LiveKit's `agent-starter-react`

## Local dev setup

Prereqs: Python 3.11+, [uv](https://docs.astral.sh/uv/), Node 20+, pnpm, Docker (for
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

The compose file holds local infrastructure only (Postgres and Chroma).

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
