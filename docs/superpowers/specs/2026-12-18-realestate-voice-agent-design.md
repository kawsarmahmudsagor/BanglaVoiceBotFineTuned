# Real-estate voice agent on the Bangla pipeline: design

Date: 2026-12-18. Branch `feat/realestate-agent`. Status: approved in conversation, awaiting written-spec review.

## 1. Goal

Bring RealEstateAgent (`~/Projects/RealEstateAgent`, HEAD 76ff9c3) into this repo as the sub-project
`realestate-agent/`: same Postgres schema, public site, chat bubble, dashboard, properties, leads,
bookings, offers, knowledge base, scheduler and tools, but its voice runs on this repo's pipeline
(`voice-agent/server`, package `voicebot`): our STT, our LLMs (local GGUF + OpenRouter) and our TTS
workers, with every voice-agent fix (respell, transliteration, per-reference pacing, short refs,
F5 fast, clip greeting, timing logs). LiveKit is removed. Bangla is the only language. The prompt is
RealEstateAgent's.

Success: a visitor on the site, or a client answering a scheduled cold call in the dashboard, has a
Bangla voice conversation that searches apartments, shows cards, fills the booking form and books a
viewing, with up to 3 calls at once, and the dashboard picks STT/TTS/LLM from our models and new
training runs.

## 2. Decisions (user, 2026-12-18)

| # | Decision |
|---|---|
| D1 | Twilio/SIP phone calls dropped. Scheduled cold calls stay, ringing the dashboard in the browser. |
| D2 | Turn gate (Jev), turn router/prefetch, quick replies/fillers and idle check-in are left out of v1. Turn-taking = voicebot silence end-pointing + onset barge-in. |
| D3 | Approach A: a new voice service in `realestate-agent/voice/` that depends on `voice-agent/server` (editable path dependency) and adds small seams to `voicebot`. No fork of `voicebot`. |
| D4 | OpenRouter requests send `provider: {sort: "throughput"}` (setting, default throughput). |
| D5 | Up to 3 parallel calls. |
| D6 | Live Listen page dropped; live transcript and per-turn recordings stay. |
| D7 | Greetings: inbound plays the selected voice's greeting clip (fallback: synthesize the inbound template); cold call and follow-up synthesize their template (personal). |
| D8 | Model choice is global, from the dashboard only; a visitor cannot change models. |

## 3. Layout

```
realestate-agent/                  copied from RealEstateAgent 76ff9c3, no git history
  backend/      FastAPI API, SQLAlchemy/Alembic, Postgres, scheduler (package app)
  voice/        NEW voice service (package revoice), depends on ../../voice-agent/server and ../backend
  frontend/     Next.js site + dashboard
  docker-compose.yml   postgres + chroma only
  .env.example  one file for backend, voice and frontend
  README.md
```

Removed in the copy: `livekit.yaml`, `docker-compose.telephony*.yml`, `twilio.txt`, `TWILIO_*`,
`docs/telephony-setup.md`, `scripts/judge_bench`, `scripts/router_bench`, `run-local.bat` (Windows/
LiveKit launcher; replaced by `scripts/dev.sh` for the VM), `backend/app/agent/` LiveKit modules
(entrypoint, worker, gated_agent, turn_gate, turn_judge, turn_router, prefetch, quick_reply,
quick_models, idle_checkin, voice_level, elevenlabs_keys, openrouter_audio, phone_dial,
audio_cache, sentence_tokenizer, browser_end_call's LiveKit part), `services/livekit_rooms.py`,
`services/voice_preview.py` (replaced, §6), `frontend/app/api/token`, `frontend/app/api/listen-token`,
`frontend/app/dashboard/listen`, quick-reply UI, `livekit-*` packages. Kept from `app/agent/` (LiveKit-free
or made so): `prompt_defaults.py`, `persona.py`, `session_context.py`, `client_history.py`,
`viewing_context.py`, `listing_focus.py` (card building), `booking.py` (form state/validation),
`speech_numbers.py`, `speech_words.py`, `transcript.py`, `usage_log.py`, `tools/*` logic.

## 4. Processes (VM)

| Process | Port | Job |
|---|---|---|
| backend API | 8010 | REST for dashboard and site, auth, CRUD, knowledge base, conversations, voice ticket, proxy to voice internal API |
| scheduler | - | polls `call_schedule`; marks due rows `dispatched` (no room dispatch) |
| voice | 8030 | loads speech models, 3 call slots, `/ws` per call, `/internal/*` (localhost + token) |
| llama-server | 8092 | only when the LLM is a local GGUF; `--parallel 3`; own port so the playground (8091) can stay installed |
| frontend | 3000 | Next.js; `/backend/*` -> 8010, `/voice/*` (HTTP + WebSocket) -> 8030 |
| postgres, chroma | 5433, 8001 | docker compose |

The playground (`voice-agent`) and this service are separate processes; running both at once is
allowed only if VRAM fits (the user runs one or the other in practice).

### 4.1 Voice service internals (`realestate-agent/voice/revoice/`)

- `app.py`: FastAPI, lifespan loads shared models, `/ws`, `/internal/*`, `/health`.
- `slots.py`: `SlotPool` of N slots (N = min(3, VRAM fit), §6.4). `acquire(call) -> Slot | None`,
  `release(slot)`. A slot = its own STT stream state over a shared Whisper model (per-model lock
  around decode), its own TTS worker process (F5/Chatterbox/CosyVoice/Fish/OpenRouter via
  `voicebot.bn.tts_worker` engines), one `VoiceSession`, and its current settings version.
- `tools.py`: `RealEstateTools(ToolExecutor)` with the 8 tools + `end_call` (§7.2).
- `prompt.py`: system prompt from `agent_config` + call context (§7.1).
- `speech_text.py`: TTS text pipeline step 1 (§7.3), passed to the session as `tts_text_hook`.
- `ui_events.py`: builds `shortlist`, `listing_focus`, `booking_form`, `end_call` events.
- `persist.py`: writes `conversations` / `conversation_messages` as turns happen, buffered and
  retried on DB errors; call_schedule `answered_at`, `completed_at`, `outcome`.
- `settings_apply.py`: reads `agent_config`, computes the slot plan, applies changes (§6.3).
- `auth.py`: verifies voice tickets.

### 4.2 Seams added to `voicebot` (playground behaviour unchanged, its tests stay green)

1. `ToolExecutor` protocol (`schemas() -> list[dict]`, `call(name, args) -> dict`); `ToolTurn` takes
   it instead of `shop`. The mock shop becomes `ShopToolExecutor`.
2. `on_ui_event(event: dict)` hook given to tool calls, forwarded to the WebSocket.
3. Greeting modes: `clip` (today) or `text` (synthesize given text through the session's TTS as
   turn 0, history gets it via `Conversation.set_greeting`).
4. OpenRouter `provider.sort` setting (env `OPENROUTER_PROVIDER_SORT`, default `throughput`;
   empty = field not sent) in the LLM, TTS and STT OpenRouter clients.
5. Session construction from preloaded shared parts (models, catalog) so several sessions can live
   in one process; the existing `build_session` uses the same path for one session.
6. Optional `tts_text_hook` (callable str -> str) on `VoiceSession`, applied to the spoken text before
   the existing translit streamer (session.py ~1564); স->শ stays in `bn/tts_worker.py` as today.
   None (default) = playground behaviour unchanged.

## 5. Call flow and protocol

### 5.1 Inbound (site)
1. Start in the chat bubble or `/chat`: browser gets `POST /backend/api/voice/ticket`
   ({channel: "inbound", visitor_id}) -> short-lived JWT (60 s, signed with `JWT_SECRET`, claims
   channel, visitor_id or call_schedule_id).
2. Browser opens `/voice/ws?ticket=...`. Voice verifies the ticket, acquires a slot or sends
   `{type:"error", code:"busy"}` and closes 1013; UI shows "আমাদের এজেন্ট এখন অন্য কলে আছেন, একটু পরে আবার চেষ্টা করুন।".
3. Slot creates the `conversations` row (channel, visitor_id, status active), builds the prompt,
   sends `config`, plays the greeting as turn 0 (D7).
4. Turns as in the voice agent: binary PCM frames up, 0.6 s silence end-point, Whisper final, LLM
   with tool loop (max 4 rounds, last round tool_choice none), sentence TTS PCM down, onset barge-in.
   Typed text = existing `send_text` command, spoken reply.

### 5.2 Scheduled cold call
1. Scheduler marks the row `dispatched`; `/dashboard/incoming/[id]` rings (unchanged polling).
2. Answer -> ticket {channel: "coldcall" | "followup", call_schedule_id} -> `/voice/ws`. The slot
   loads client + history into the prompt (session_context, client_history) and sets `answered_at`.
3. No free slot: the incoming page shows "connecting…" and retries every 5 s for 60 s; then the
   backend marks the row `missed`, outcome "no free voice slot".
4. Call end sets `completed_at` and `outcome` as the LiveKit entrypoint does today.

### 5.3 Events and commands added to the voicebot protocol

| LiveKit today | WebSocket |
|---|---|
| text stream apartment_shortlist | event `{type:"shortlist", items:[...]}` (same payload) |
| text stream listing_focus | event `{type:"listing_focus", card:{...}}` |
| text stream booking_form | event `{type:"booking_form", form:{...}}` |
| RPC submit booking form | command `{type:"booking_form_submit", values:{...}}` -> event `{type:"booking_form_result", ok, errors}` |
| RPC end_call (agent -> browser) | event `{type:"end_call", reason}`; server closes after the last audio's `playback` ack or 10 s |
| user turn text stream | existing `user_transcript` |
| lk.transcription | existing `assistant_segment` / `assistant_done` |
| ignored-text stream | removed (no gate) |
| - | command `{type:"ping"}` every 10 s; no message for 30 s frees the slot |

The public socket rejects `update_settings`, `select_model`, RAG commands and `clear` with
`error forbidden`.

### 5.4 Frontend
- `lib/voice-client/`: port of voice-agent `web/src/ws.ts`, `state.ts`, `exclusive.ts`, `tts.ts`
  and the AudioWorklet recorder/player (with its tsconfig.worklet build).
- `VoiceSessionProvider` replaces LiveKit's session provider and exposes what the components read
  now: connection state, agent state (listening / thinking / speaking), transcript, mic toggle,
  audio levels (AnalyserNode on mic and playback) for the `agents-ui` visualizers.
- `lib/livekit-text-streams.ts` -> `lib/voice-events.ts` (same hooks, WebSocket subscriptions).
- Booking form card sends `booking_form_submit` and awaits `booking_form_result` (15 s timeout as now).
- `useAgentEndCall` listens for `end_call`.

### 5.5 Ending
Hang up, tab close, `end_call` or heartbeat timeout: stop listening/speaking, finalize the
conversation (`ended_at`, `message_count`, status), keep the TTS worker loaded, release the slot.

## 6. Dashboard model settings

### 6.1 Chatbot > Model

| Card | Fields | Source |
|---|---|---|
| LLM | model (voice catalog llm entries: local GGUF, OpenRouter entries, llm-sft runs with GGUF), reasoning effort (only if the entry supports it), temperature, max tokens | `/internal/catalog` |
| Speech to text | final STT model (base entries + STT runs) | same |
| Voice | TTS model (base + TTS runs, run names), reference voice for that model (⚠ over 12 s), F5 fast + steps, স->শ voices, Preview (Bangla sample) | catalog, `/internal/tts/refs?model=` |
| Runs | Rescan runs | `/internal/rescan` |
| OpenRouter key | as today (Fernet in agent_config) | - |
| Status strip | slots in call / idle / loading, slot limit, pending change, draining, last error | `/internal/status` |

Removed: ElevenLabs/Deepgram provider, voice id/models, key rotation, quick-reply section, default language.

### 6.2 Storage
Alembic migration on `agent_config`: add `stt_model`, `tts_model`, `tts_ref`, `tts_fast` (bool),
`tts_nfe_step` (int), `tts_sh_voices` (string); keep `llm_model`, `reasoning_effort`, `temperature`,
`max_output_tokens`, `api_key_encrypted`; drop `llm_provider`, `stt_tts_provider`, `elevenlabs_*`,
`deepgram_*`, `quick_*` (and the `stt_tts_provider` enum). NULL = voice service `.env` default.
Backend validates slugs against `/internal/catalog` on save (unknown slug -> 422).

### 6.3 Applying a saved change
Backend saves, then `POST /internal/apply`. Each slot remembers the settings version it runs.
- Per-slot parts (TTS model/worker, ref, F5 fast/steps, sh voices, prompt, temperature, max tokens,
  reasoning, OpenRouter LLM): idle slots reload now; a slot in a call switches after the call.
- STT model: new model loaded beside the old; new calls use it; old unloaded after its last call.
- Local GGUF LLM change (restart llama-server): drain = new calls get `busy`, live calls finish or
  5 min pass (then they are ended with a spoken apology), switch, resume.
- A slot loading counts as unavailable. Load failure: slot stays on its previous settings, error in
  status, dashboard shows it.

### 6.4 Slot count from VRAM
On apply: slots = min(3, floor((GPU total - shared STT - llama-server if local - 2 GB headroom) /
TTS per-slot vram_mb)), at least 1. F5 fits 3; Fish S2 Pro fits 1. Dashboard shows
"এই মডেলে একসাথে <n>টি কল" when n < 3.

### 6.5 Preview
`POST /internal/preview {text?}` uses an idle slot's worker with the saved (or draft) model/ref;
all slots in calls -> 409 "All voice slots are busy".

### 6.6 Defaults (`.env`)
`STT_FINAL=r-5af3e11f`, `TTS_MODEL=r-30a9e238`, `TTS_REF` (a short/greeting clip), `LLM_MODEL=gpt-6-luna`,
`LLM_REASONING=off`, `OPENROUTER_PROVIDER_SORT=throughput`, `VOICE_SLOTS=3`, `VOICE_RUNS_ROOT=/srv/mlops/runs`,
`LLAMA_PORT=8092`, `INTERNAL_TOKEN`, `VOICE_PORT=8030`.

## 7. Prompt, tools, TTS text

### 7.1 Prompt
`prompt_defaults.py` kept word for word except:
- LANGUAGE block -> "Always reply in Bangla in Bengali script, whatever language the customer
  uses. If you cannot make out the speech, say exactly 'দুঃখিত, বুঝতে পারিনি। আরেকবার বলবেন?' and
  nothing else." English/Banglish examples and English number formats removed; Bangla number rules
  (Bengali digits, লাখ/কোটি, phone numbers in English digits, টাকা) kept.
- Spoken-output rules from the voice agent appended: no lists, markdown or symbols; short spoken
  sentences; কোনো/কোনটা spelling; no dashes.
- `{default_language}` placeholder removed (PLACEHOLDERS and validation updated); saved custom
  templates containing it fail validation with a clear message on next edit and render with it
  replaced by "Bangla" until then.
- Greeting templates (inbound, coldcall, followup) kept and editable.

### 7.2 Tools
`search_apartments` (also emits `shortlist`, listing focus as today), `search_knowledge_base`
(RealEstateAgent Chroma + OpenRouter embeddings; voicebot's bge-m3 RAG is off in this service),
`search_offers`, `book_appointment`, `booking_form` (emits `booking_form`, validates via
`booking_form_submit`), `reschedule_viewing`, `schedule_followup`, `confirm_interest`, `end_call`
(spoken goodbye first). Same arguments and results as today, OpenAI-format schemas. Tool exceptions
-> short Bangla error result to the LLM, logged, never spoken raw. Tool calls and results stay in
history and in `conversation_messages` (tool_name, tool_args) as today.

### 7.3 TTS text pipeline (chat and history keep the LLM text)
1. RealEstateAgent `speech_numbers.py` / `speech_words.py` rules, Bangla only (phone numbers digit
   by digit, লাখ/কোটি/হাজার amounts), where voicebot's digit expansion lacks them.
2. `voicebot.bn.latin` respelling (existing translit streamer).
3. স->শ respell for the configured voices (existing, in the TTS worker engine).
4. Pacing, short refs, F5 fast come from voicebot unchanged.

## 8. Errors

| Failure | Behaviour |
|---|---|
| TTS worker crash in a call | worker respawned; current reply lost; `error tts_failed`, UI "একটু সমস্যা হয়েছে…"; call continues |
| LLM error (OpenRouter 429/5xx, llama-server down) | one retry, then a cached apology clip per voice (synthesized at slot start); logged |
| STT empty / noise | ignored (`is_noise`) |
| DB down | tools return error result; conversation writes buffered and retried at call end |
| Voice service down | frontend "ভয়েস সার্ভিস চালু নেই"; dashboard status shows it |
| Bad ticket / expired | close 4401, UI asks to retry |

## 9. Logs
Voice agent logs per slot under `realestate-agent/voice/logs/`: `turns.log`, `turns.jsonl`,
`turns/voice_<time>_<conversation>.log` (timeline incl. each tool call), `latency-<date>.jsonl`,
`audio/`, worker logs; slot id and conversation id on every record. LLM token usage recorded as in
`usage_log`.

## 10. Testing

All without GPU on the PC first, then VM checks.
- voicebot: existing suite green; new tests for ToolExecutor, ui-event hook, greeting text mode,
  provider.sort field, multi-session construction, TTS text filter.
- voice service: slot pool (busy at 3, release on disconnect and heartbeat timeout), ticket auth,
  apply rules (idle now, live after call, drain for GGUF, STT side-by-side), VRAM slot count, tools
  against a test Postgres (existing fixtures), prompt builder, TTS text pipeline, protocol with fake
  STT/TTS/LLM incl. booking form round trip and end_call.
- backend: existing tests minus LiveKit/Twilio/gate/quick-reply ones; migration up/down; model
  settings API; internal proxy; ticket endpoint; missed cold call.
- frontend: vitest for the voice client and event mapping; tsc and lint clean.
- VM (only when the user says the GPU is free): one call end to end; 3 parallel calls with per-slot
  latency; scheduler cold call; model switch during a call; Fish S2 drops to 1 slot.

## 11. Out of scope (v1)
Twilio/SIP, live Listen, turn gate, router/prefetch, quick replies/fillers, idle check-in,
English/Banglish, ElevenLabs/Deepgram, more than 3 parallel calls, per-call model choice,
the voicebot bge-m3 RAG in this service.

## 12. Risks
- `session.py` (1866 lines) assumes one session per process in places (module state, log files,
  llama autostart); seam 5 may need more refactor than estimated. The plan starts with it.
- llama-server `--parallel 3` splits context; long tool loops on small local models may hit it.
- RealEstateAgent's prompt is long and English; small local GGUF models may follow it poorly. The
  default stays GPT-6 Luna.
- Shared Whisper decode under a lock serializes STT of simultaneous turn ends (~0.2-0.5 s each).

## 13. VM results (2026-12-21, RTX 5090 32 GB)

Branch at 78960e7, then the fixes in 4524896. Checkout: a worktree at ~/Projects/re-agent (branch moved by git bundle,
not pushed). Postgres on 5435 and the frontend on 3010, because 5433 (banglavoice-postgres) and 3000 (zaagsys-frontend)
are taken on this VM. LLM: gpt-6-luna on OpenRouter, reasoning off. STT r-5af3e11f. TTS r-a6da651b with Sonya(salam).

| Check | Result |
|---|---|
| Test suites | backend 624 passed (needs `seed_all` first, and nltk_cache hardlinks copied, see below); voice 160 passed; voicebot fish_tts 9 passed; frontend 50 passed, tsc and lint clean, `pnpm build` passes on Linux. On Node 20, voice-events.test.ts can't start (undici 8): package.json wants Node 24. |
| Inbound call | Greeting clip first audio 0.29 s. Reply to an Uttara 2-bed question: `search_apartments` called, 5 cards, first audio 5.1 s, total 20.2 s. Transcript rows in order: greeting, user, tool, assistant. |
| 3 parallel calls + a 4th | Three greetings start in 0.41-0.47 s. Reply first audio 9.1 s with 3 calls up. The 4th caller gets the Bangla busy line and close 1013. |
| Cold call | Scheduler dispatched it; personal greeting with the lead's name; reply 10.8 s; `answered_at` and `completed_at` set. The two seeded calls nobody answered were marked missed by the 180 s sweep. |
| Reference change during a call | The live call kept its voice; idle slots rebuilt (rolling); a call started during the rebuild still got an old-version slot. |
| Fish S2 Pro | 1 slot. Server takes 19.8 GB idle and 22 GB while speaking; ready in 110-140 s. Reply first audio 17.7 s, greeting template 4 s. |
| Model switch during a call | F5 -> Fish: idle slots retired, the call ended on F5, then its slot closed F5 before loading Fish; peak 25.6 GB. Fish -> F5: one F5 slot built beside the busy Fish slot, the rest after the call; peak 30.0 GB. |

Bugs found and fixed (4524896):
1. F5 -> Fish ran the GPU out of memory: a rebuild already queued loaded Fish beside two F5 slots.
2. The catalog has vram_mb 0 for F5 and Whisper, so the slot plan counted them as free. Measured figures now fill
   the gap (F5 3400, faster-whisper 2000, Fish 22000 MB), and every build checks the free memory nvidia-smi reports.
3. A Fish startup OOM left the server up but never healthy; the loader waited 900 s. It now fails at once.
4. tmux sends SIGHUP; the service died without shutting down and the Fish server kept 20 GB and port 8097.
5. Fish has no salam clip, so the inbound greeting played a long reference monologue. A clip that is not a greeting
   now gives way to the template.
6. dev.sh windows lost `uv` from PATH under a tmux server already running; .env.example's unquoted
   AGENCY_NAME broke `. ./.env`.

A review of 4524896 found and the next commit fixes the following:
- A slot no longer closes its session unless that makes room. A slot that waits keeps its old session.
- Missing, failed and stale slots are retried every 30 s, with a back-off for a slot whose build keeps failing.
- Startup without free memory and a TTS that never fits beside the local LLM both report an error.
- No slot is built between an LLM-switch apply and the llama-server restart.
- The VRAM ledger is kept under the lock.
- A transient wait message clears once the pool settles.
- The greeting check ignores leading marks and zero-width joiners.
- The Fish OOM check needs a traceback.
- test_ws's flaky test now waits for the server side.

Both switches were run again on the GPU with the final code: peaks 25.7 GB and 30.0 GB, no error.

Open:
- A browser call with a real microphone and speakers (the checks above used scripted WebSocket clients).
- The cold-call outcome was "interested" for "busy now, call later".
- The persona says Anika while the voice is Sonya (`AGENT_DISPLAY_NAME` / assistant name vs `TTS_REF`).
- Backend tests on a fresh VM: run `seed_all` first, and copy the nltk_cache stopwords hardlinks in the venv (nltk's
  pathsec refuses multiply-linked files).
