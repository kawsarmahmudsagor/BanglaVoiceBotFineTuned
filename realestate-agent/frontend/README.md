# Horizon Realty web app

Next.js frontend of the real estate voice agent: the public site with its call bubble (`/home`,
`/properties`), the standalone call page (`/chat`) and the staff dashboard (`/dashboard`).

## How a call works

The browser asks the backend for a single-use ticket (`POST /backend/api/voice/ticket`), then opens
a WebSocket to the voice service on this app's own origin (`/voice/ws?ticket=`; `next.config.ts`
forwards `/voice/*` to `VOICE_URL`). Microphone audio goes up as 16 kHz PCM, the agent's speech
comes down as PCM and plays through the Web Audio API.

- `lib/voice-client/`: WebSocket, wire protocol, call state, audio capture and playback.
- `components/voice/voice-session-provider.tsx`: `useVoiceSession()`, one call per provider.
- `lib/voice-events.ts`: listings, booking form and end-of-call events the agent sends.
- `components/app/call/`: the call screen (avatar, controls, transcript, listings and booking form).
- `components/chat-bubble/`: the public site's launcher and chat panel.
- `app/dashboard/incoming/[id]`: answering a scheduled call in the browser.

## Development

```bash
pnpm install
cp .env.example .env.local   # point FASTAPI_INTERNAL_URL and VOICE_URL at the services
pnpm dev
```

Checks: `pnpm test`, `pnpm exec tsc --noEmit`, `pnpm lint`, `pnpm build`.
