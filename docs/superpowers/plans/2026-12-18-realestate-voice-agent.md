# Real-estate voice agent on the Bangla pipeline: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Copy RealEstateAgent into `realestate-agent/` and run its voice on this repo's `voicebot` pipeline (our STT/LLM/TTS, Bangla only, up to 3 parallel calls), with the dashboard choosing models from the voice-agent catalog and training runs.

**Architecture:** Backend (FastAPI/Postgres/scheduler) and frontend (Next.js) are copied from RealEstateAgent 76ff9c3 with LiveKit, Twilio, turn gate, router, quick replies and ElevenLabs/Deepgram removed. A new voice service (`realestate-agent/voice`, package `revoice`) imports `voicebot` (editable) and the backend package `app` (editable), keeps a pool of up to 3 `VoiceSession` slots, and speaks the voicebot WebSocket protocol plus real-estate events. Small seams are added to `voicebot` without changing playground behaviour.

**Tech Stack:** Python 3.12, FastAPI, SQLAlchemy 2 + Alembic, Postgres 16, Chroma, python-jose (HS256), RealtimeSTT/faster-whisper, voicebot TTS workers, llama.cpp server / OpenRouter (openai SDK), Next.js 15 + React 19, pnpm, vitest.

**Spec:** `docs/superpowers/specs/2026-12-18-realestate-voice-agent-design.md` (approved 2026-12-18). Section refs below (§n) point into it.

## Global Constraints

- Work on branch `feat/realestate-agent` in worktree `.claude/worktrees/realestate-agent`. Never touch the main checkout's uncommitted files.
- Source of the copy: `git -C ~/Projects/RealEstateAgent archive 76ff9c3` (tracked files only; no `.venv*`, `.mypy_cache`, `.env`, `logs`).
- Python 3.12 for the voice service venv (voicebot requires `>=3.12,<3.13`); torch 2.7.1 + torchaudio 2.7.1 from the cu128 index on the VM, as `voice-agent/scripts/setup_venv.sh` does. Everything must install on the Linux VM.
- voicebot seams must keep the playground identical by default; the full voice-agent suite stays green after every voicebot task.
- Bangla only: every user-facing agent string in Bengali script; dashboard UI text stays English as today.
- OpenRouter: `provider: {"sort": "throughput"}` on every OpenRouter request (env `OPENROUTER_PROVIDER_SORT`, default `throughput`, empty = field omitted).
- Ports: backend 8010, voice 8030, llama-server (this service) 8092, frontend 3000, Postgres 5433, Chroma 8001.
- Max slots 3 (`VOICE_SLOTS=3`). Busy text: "আমাদের এজেন্ট এখন অন্য কলে আছেন, একটু পরে আবার চেষ্টা করুন।"
- Ticket: HS256 JWT signed with `JWT_SECRET`, `aud="voice"`, 60 s lifetime.
- Heartbeat: client `ping` every 10 s; 30 s without any message frees the slot.
- Drain timeout for a local GGUF switch: 300 s.
- No GPU runs on the VM until the user says the GPU is free (Task 17).
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do not push without the user's OK.

Test commands used below (PC):
- `VA_PY` = `C:/Users/BS23-DESKTOP-00038/Projects/BanglaVoiceBotFineTuned/voice-agent/server/.venv/Scripts/python.exe` (main checkout's venv), run from the worktree's `voice-agent/server`.
- Backend: `cd realestate-agent/backend && uv run --extra dev pytest -q` (needs `docker compose up -d postgres chroma` from `realestate-agent/` and `uv run alembic upgrade head`).
- Voice service: `cd realestate-agent/voice && .venv/Scripts/python -m pytest -q` (venv from Task 8).
- Frontend: `cd realestate-agent/frontend && pnpm test --run && pnpm exec tsc --noEmit && pnpm lint`.

## Review Focus

1. **A browser that vanishes mid-reply** (tab killed, network drop, no close frame): the slot must come back to idle within 30 s with its conversation finalized, and the next caller must not hear the old reply. Test: Task 9 `test_heartbeat_timeout_frees_slot_and_finalizes`.
2. **Two calls starting at the same instant when one slot is left**: exactly one gets the slot, the other gets `busy`. Test: Task 9 `test_acquire_is_atomic_under_threads`.
3. **Dashboard saves a model change while 2 calls are live**: live calls keep their models to the end; the idle slot switches; nobody hears a model swap mid-sentence. Test: Task 11 `test_apply_defers_busy_slots`.
4. **The LLM calls a tool with arguments it invents** (Bangla digits in a budget, unknown listing number, a past date): tool returns a Bangla error result, the reply continues, nothing crashes. Test: Task 6 `test_tool_errors_become_results`.
5. **The visitor submits the booking form while the agent is talking about it**: form state stays consistent and the booking is made once. Test: Task 10 `test_booking_form_submit_during_reply_books_once`.

---

## Phase A: voicebot seams (voice-agent/server)

### Task 1: ToolExecutor and UI-event hook

**Files:**
- Create: `voice-agent/server/voicebot/tools_api.py`
- Modify: `voice-agent/server/voicebot/tool_loop.py` (rename `shop` param to `executor`), `voice-agent/server/voicebot/session.py` (~1553 ToolTurn construction, `attach`/`detach`, `config()` ~259), `voice-agent/server/voicebot/shop/mock_shop.py`
- Test: `voice-agent/server/tests/test_tools_api.py`; existing `test_tool_loop.py`, `test_shop.py`, `test_session.py`

**Interfaces:**
- Produces: `class ToolExecutor(Protocol): def schemas(self) -> list[dict]; def call(self, name: str, args: dict) -> dict`; optional method `bind_emit(self, emit: Callable[[dict], None] | None) -> None` (called by `VoiceSession.attach` with the session's emit, and with `None` on `detach`). `MockShop.schemas()` returns `voicebot.shop.tools_v1.TOOLS`. `ToolTurn(backend, executor, tools, *, on_call=None, clock=...)`. `VoiceSession` keeps the keyword `shop=` (any ToolExecutor) and uses `shop.schemas()` for the tool list.

- [ ] **Step 1: Write failing tests** in `test_tools_api.py`:
  - `test_session_uses_executor_schemas`: a fake executor with `schemas()` returning `[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}]`, tools on, a fake backend that records the `tools=` it was given → recorded tools equal that list.
  - `test_bind_emit_on_attach_and_detach`: after `attach(emit, send)` the executor's bound emit is called-through (executor emits `{"type":"shortlist","items":[]}` and the attached emit receives it); after `detach()` `bind_emit(None)` was called.
  - `test_mock_shop_schemas_is_tools_v1`: `MockShop(...).schemas() is TOOLS` or equal.
- [ ] **Step 2:** Run `$VA_PY -m pytest tests/test_tools_api.py -q` → FAIL (module missing).
- [ ] **Step 3:** Implement `tools_api.py` (Protocol, `runtime_checkable`), `MockShop.schemas`, ToolTurn rename, session wiring (`bind_emit` called only if the executor has it).
- [ ] **Step 4:** Run `$VA_PY -m pytest -q` (whole suite) → PASS except the known pre-existing PyAV failure `test_real_decode_audio_reads_a_wav_path`.
- [ ] **Step 5:** Commit `feat(voicebot): ToolExecutor protocol and UI-event hook for tools`.

### Task 2: Greeting text mode and TTS text hook

**Files:**
- Modify: `voice-agent/server/voicebot/session.py` (`_start_call` ~433, new `_run_greeting_text`, `__init__`, the speak path ~1583)
- Test: `voice-agent/server/tests/test_greeting.py` (extend)

**Interfaces:**
- Produces: command `{"type":"start_call", "greeting_mode": "clip"|"text" = "clip", "greeting_text": str|None}`. `clip`: today's behaviour; if no clip and `greeting_text` is given, falls back to text. `text`: synthesizes `greeting_text` through the session's TTS as its own turn (`assistant_start` → segments → `assistant_done`), history stored with `Conversation.set_greeting`, Stop and barge-in cut it like the clip. `VoiceSession(..., tts_text_hook: Callable[[str], str] | None = None)` applied to each text chunk handed to the TTS before the translit streamer; chat text, `assistant_delta`/`assistant_segment` and history keep the original text.

- [ ] **Step 1: Write failing tests:** `test_start_call_text_mode_speaks_given_text` (fake TTS records `"আসসালামু আলাইকুম রহিম সাহেব"`; history's first assistant message equals it; events contain `assistant_start` then `assistant_done`), `test_clip_mode_falls_back_to_text_without_clip`, `test_clip_mode_default_unchanged` (no `greeting_mode` → clip played, TTS not called), `test_tts_text_hook_changes_spoken_text_only` (hook `lambda t: t.replace("০১৭", "শূন্য এক সাত")`: TTS receives replaced text, `assistant_done.text` and history keep `০১৭`).
- [ ] **Step 2:** Run `$VA_PY -m pytest tests/test_greeting.py -q` → FAIL.
- [ ] **Step 3:** Implement. Reuse the reply's TTS/play path for text mode (same function the LLM reply uses to speak an iterator of text), not a new synth path.
- [ ] **Step 4:** Whole suite → PASS (same known exception).
- [ ] **Step 5:** Commit `feat(voicebot): synthesized greeting mode and TTS text hook`.

### Task 3: OpenRouter provider sort and llama-server parallel slots

**Files:**
- Modify: `voice-agent/server/voicebot/config.py`, `voicebot/llm/llamacpp_backend.py` (cloud `body` ~148), `voicebot/bn/openrouter_tts.py`, `voicebot/bn/openrouter_stt.py`, `voicebot/llm/llama_server.py` (`command()`), `voice-agent/.env.example`, `voice-agent/README.md` settings table
- Test: `tests/test_llamacpp_backend.py`, `tests/test_openrouter_tts.py`, `tests/test_openrouter_stt.py`, `tests/test_llama_server.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `Settings.openrouter_provider_sort: str = "throughput"` (env `OPENROUTER_PROVIDER_SORT`, allowed `throughput|latency|price|""`), `Settings.llama_parallel: int = 1` (env `LLAMA_PARALLEL`). OpenRouter request bodies gain `"provider": {"sort": <value>}` when non-empty. `LlamaServer.command()` adds `--parallel N` when N > 1 (binary and docker forms).

- [ ] **Step 1: Failing tests:** `test_cloud_body_has_provider_sort` (default → `{"sort":"throughput"}`), `test_provider_sort_empty_omits_field`, the same two for TTS and STT JSON bodies, `test_command_parallel` (`llama_parallel=3` → `["--parallel","3"]` adjacent in the command; 1 → absent), `test_bad_provider_sort_rejected` (`"fastest"` → config error).
- [ ] **Step 2:** Run those files → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Whole suite → PASS.
- [ ] **Step 5:** Commit `feat(voicebot): OpenRouter provider sort (throughput) and llama-server --parallel`.

### Task 4: Shared parts and per-slot sessions

The risky refactor (spec §12). `build_session` becomes `build_shared` + `build_slot`; the playground calls both once and behaves exactly as before.

**Files:**
- Modify: `voice-agent/server/voicebot/web.py` (`build_session` 82-190, module log paths `TURNS_LOG`, `TURNS_TEXT_LOG`, `LOGS_DIR`), `voicebot/bn/record.py` (`AUDIO_DIR` default → parameter), `voicebot/llm/llamacpp_backend.py` (accept an external server)
- Create: `voice-agent/server/voicebot/slot_parts.py`
- Test: `voice-agent/server/tests/test_slot_parts.py`; existing `test_web.py`, `test_factory.py`

**Interfaces:**
- Produces (in `slot_parts.py`):
  - `@dataclass class SharedParts: settings: Settings; entries: list[Entry]; llm_entry: Entry | None; llm_server: LlamaServer | None; gpu: GpuSampler; translit: Any; def close(self) -> None`
  - `def build_shared(settings: Settings, *, start_llm_server: bool = True) -> SharedParts` — catalog, startup LLM entry, one `LlamaServer` for a local GGUF (none for OpenRouter), GPU sampler, translit.
  - `def build_slot(shared: SharedParts, *, logs_dir: Path, overrides: dict | None = None, shop=None, tts_text_hook=None, rag: bool = True) -> VoiceSession` — its own `LlamaCppBackend` client (bound to `shared.llm_server` via `server_factory=ExternalServer`, a stub whose `start`/`close` do nothing), its own `ModelManager`, recorder, TTS stream, `StreamingTranscriber`, `TurnFileLog(logs_dir)`, turns.jsonl/turns.log/audio under `logs_dir`. `overrides` = Settings field replacements (`stt_final`, `tts_model`, `tts_ref`, `llm_model`, ...). `rag=False` skips bge-m3. `session.close()` closes only slot-owned parts.
  - `class ExternalServer` with `start()`, `close()` no-ops and the `LlamaServer` constructor signature.
- `web.build_session(settings)` = `build_slot(build_shared(settings), logs_dir=LOGS_DIR)` with the slot's close also closing shared parts and with the LLM switch still restarting the server (playground keeps owning it).
- Decision recorded here (deviation from spec §4.1): each slot loads its own Whisper through RealtimeSTT, because RealtimeSTT owns its model inside the recorder; the VRAM plan in Task 11 counts STT per slot. Tell the user at handoff.

- [ ] **Step 1: Failing tests** with fake factories (the suite already fakes recorder/TTS via `session_factory` patterns):
  - `test_two_slots_have_separate_backends_and_logs`: two `build_slot` calls over one `SharedParts` → distinct `backend` objects, distinct `stream` objects, turn records land in their own `logs_dir`.
  - `test_slot_close_keeps_shared`: closing slot 1 leaves `shared.llm_server` running (fake records no close) and slot 2 usable.
  - `test_slot_backend_does_not_start_server`: slot backends use `ExternalServer` (fake LlamaServer start count stays 1 for 3 slots).
  - `test_overrides_pick_models`: `overrides={"tts_model": "r-x"}` → the slot's ModelManager starts TTS `r-x`.
  - `test_build_session_unchanged`: existing `test_web.py` cases pass unmodified.
- [ ] **Step 2:** Run `$VA_PY -m pytest tests/test_slot_parts.py tests/test_web.py -q` → FAIL.
- [ ] **Step 3:** Implement. Move code, don't rewrite it; any module-level mutable state found in `session.py` that two sessions would share (class attributes, module dicts, fixed log paths) becomes per-instance — list each one in the commit message.
- [ ] **Step 4:** Whole suite → PASS.
- [ ] **Step 5:** Commit `refactor(voicebot): shared parts + per-slot sessions; build_session unchanged`.

## Phase B: sub-project backend

### Task 5: Copy RealEstateAgent and strip telephony, gate and cloud speech

**Files:**
- Create: `realestate-agent/**` from the archive.
- Delete (spec §3 list): `livekit.yaml`, `docker-compose.telephony.yml`, `docker-compose.telephony.vm.yml`, `twilio.txt`, `TWILIO_CALLING_PLAN.md`, `TWILIO_REMOVAL_PLAN.md`, `docs/telephony-setup.md`, `scripts/judge_bench`, `scripts/router_bench`, `run-local.bat`; `backend/app/agent/{entrypoint,worker,gated_agent,turn_gate,turn_judge,turn_router,prefetch,quick_reply,quick_models,idle_checkin,voice_level,elevenlabs_keys,openrouter_audio,phone_dial,audio_cache,sentence_tokenizer,run_log}.py`, `backend/app/services/{livekit_rooms,voice_preview,phone_numbers}.py` (keep `phone_numbers` if booking validation imports it — check), `backend/app/scripts/create_sip_trunk.py` if present, and their tests (`test_gated_session`, `test_turn_*`, `test_quick_*`, `test_prefetch`, `test_idle_checkin`, `test_voice_level`, `test_elevenlabs_keys`, `test_openrouter_audio`, `test_phone_dial`, `test_schedule_phone`, `test_sentence_tokenizer`, `test_run_log`, `test_voice_preview`, `test_ungated_turns`, `test_deferred_cards`, `test_greeting_guard`, `test_build_llm`).
- Modify: `backend/app/config.py` (drop LiveKit/SIP/ElevenLabs/Deepgram/turn/router/quick settings), `backend/app/api/routes_schedule.py` + `scheduler/jobs.py` (no room dispatch: due rows → `dispatched`; no `dial_number` dialing; `dial_number` field kept in DB but ignored and hidden), `routes_conversations.py` (no LiveKit calls), `docker-compose.yml` (postgres + chroma only), `.gitignore`.
- Keep `livekit-agents` in `pyproject.toml` for now (the tools still import it until Task 6).

**Interfaces:**
- Produces: `app` package importable without LiveKit except `app.agent.tools.*`, `app.agent.booking`, `app.agent.listing_focus`, `app.agent.browser_end_call`, `app.agent.session_context`, `app.agent.userdata`, `app.agent.transcript` (ported in Task 6).

- [ ] **Step 1:** `git -C ~/Projects/RealEstateAgent archive 76ff9c3 | tar -x -C realestate-agent`; delete the list above; `grep -rn "livekit\|twilio\|sip_\|elevenlabs\|deepgram\|turn_gate\|quick_reply" realestate-agent/backend/app` and resolve every hit outside the Task-6 modules.
- [ ] **Step 2:** Add test `backend/tests/test_scheduler_dispatch.py::test_due_call_marked_dispatched_without_room`: a due `call_schedule` row → status `dispatched`, `dispatched_at` set, `livekit_room_name` stays NULL, no network call.
- [ ] **Step 3:** Run backend tests → the new one FAILS, the rest that remain PASS or fail only on imports you are fixing.
- [ ] **Step 4:** Fix until `uv run --extra dev pytest -q --ignore=tests/test_book_appointment.py --ignore=tests/test_booking_form.py --ignore=tests/test_listing_focus.py --ignore=tests/test_search_offers.py --ignore=tests/test_property_search.py --ignore=tests/test_reschedule_viewing.py --ignore=tests/test_schedule_followup.py --ignore=tests/test_browser_end_call.py --ignore=tests/test_transcript.py` PASSES (the ignored ones are Task 6's).
- [ ] **Step 5:** Commit `feat(realestate): copy RealEstateAgent 76ff9c3; drop LiveKit telephony, turn gate, quick replies, cloud speech`.

### Task 6: Tools and call state without LiveKit

**Files:**
- Modify: `backend/app/agent/userdata.py` (`room: rtc.Room` → `emit: Callable[[dict], None]` default no-op; remove `is_phone_call`, `defer_cards`, `pending_cards`, `pending_cards_clear_focus`; `Channel` gains `outbound_followup`), `agent/tools/*.py` (plain sync functions), `agent/booking.py` (no RPC class; `push_state` emits `{"type":"booking_form","form":...}`; new `submit_form(userdata, values) -> tuple[bool, dict[str,str]]`), `agent/listing_focus.py` (emit `{"type":"listing_focus","card":...}`; drop `llm.ChatContext` use: `focus_reply(userdata, reply_text: str, used_screen_tool: bool)`), `agent/browser_end_call.py` → `end_call` tool emitting `{"type":"end_call","reason":...}`, `agent/session_context.py` (`resolve_call(ticket_channel, visitor_id, call_schedule_id) -> SessionUserdata`), `agent/transcript.py` (no LiveKit event types: `TranscriptRecorder.add(role, text, tool_name=None, tool_args=None)`, `finish()`), `backend/pyproject.toml` (remove every `livekit-*`, `elevenlabs`, `deepgram`, `google`, `silero` dependency)
- Create: `backend/app/agent/tools/registry.py`
- Test: port the ignored Task-5 tests to the new signatures; add `backend/tests/test_tool_registry.py`

**Interfaces:**
- Produces:
  - `class ToolFailure(Exception)` (message in Bangla, given to the LLM).
  - `@dataclass(frozen=True) class ToolSpec: name: str; schema: dict; fn: Callable[[SessionUserdata, dict], str | dict]; channels: frozenset[Channel]` (`schema` is the OpenAI `{"type":"function","function":{name, description, parameters}}` form, descriptions and arguments copied from today's `function_tool` docstrings/annotations).
  - `def tools_for(channel: Channel, config: ResolvedAgentConfig) -> list[ToolSpec]` — inbound: `search_apartments, search_offers, update_booking_form, book_appointment, end_call` (+ `search_knowledge_base` when `config.rag_enabled`); cold call/follow-up: all of those + `confirm_interest, schedule_followup, reschedule_viewing` (reschedule only with `upcoming_viewing`, as today).
  - `def run_tool(spec: ToolSpec, userdata: SessionUserdata, args: dict) -> dict` — returns `{"result": <str|dict>}` or `{"error": <Bangla message>}` for `ToolFailure`, `ValueError` and argument `TypeError`; any other exception → logged + `{"error": "এই মুহূর্তে তথ্যটা পাওয়া যাচ্ছে না।"}`.
  - `booking.submit_form(userdata, values: dict) -> tuple[bool, dict[str, str]]` (same validation the RPC did; emits the updated form).

- [ ] **Step 1: Failing tests** (`test_tool_registry.py`): `test_inbound_tools` (exact name set above, RAG off), `test_coldcall_tools_add_lead_tools`, `test_schemas_are_openai_functions` (every schema has `function.name` == spec name and `parameters.type == "object"`), `test_tool_errors_become_results` (search with `budget_max="পঁচিশ হাজার"`, listing number 99 on `update_booking_form`, a past datetime on `update_booking_form` → each returns `{"error": <non-empty str with Bengali script>}`, no raise), `test_search_emits_shortlist` (seeded DB; `emit` receives one `{"type":"shortlist","items":[...]}` with the same item keys as `listing_card`), `test_end_call_emits`. Ported tests keep their assertions; only the call style changes.
- [ ] **Step 2:** Run backend tests → FAIL.
- [ ] **Step 3:** Implement. Convert `async def` tools to sync (their DB access is already sync `SessionLocal`); replace `room.local_participant.send_text(json, topic=...)` with `userdata.emit(dict)`.
- [ ] **Step 4:** Full backend suite → PASS; `grep -rn livekit realestate-agent/backend` → no hits; `uv lock` succeeds.
- [ ] **Step 5:** Commit `feat(realestate): LiveKit-free tools, call state, booking form and transcript`.

### Task 7: Model settings storage, Bangla-only prompt and voice ticket

**Files:**
- Create: `backend/migrations/versions/<rev>_voice_models.py`, `backend/app/services/voice_ticket.py`, `backend/app/services/voice_internal.py`, `backend/app/api/routes_voice.py`
- Modify: `backend/app/models/agent_config.py`, `services/agent_config_service.py` (`ResolvedAgentConfig` fields; drop provider/ElevenLabs/Deepgram/quick helpers), `schemas/agent_config*.py`, `api/routes_agent_config.py`, `agent/prompt_defaults.py` (§7.1), `agent/persona.py` (no `{default_language}`), `app/main.py` (router), `config.py` (`VOICE_INTERNAL_URL=http://127.0.0.1:8030`, `INTERNAL_TOKEN`)
- Test: `tests/test_voice_settings_api.py`, `tests/test_voice_ticket.py`, `tests/test_prompts.py` (update), `tests/test_agent_config.py` (update), migration up/down test in `tests/test_migrations.py`

**Interfaces:**
- Produces:
  - `agent_config` columns per spec §6.2 (`stt_model String(120)`, `tts_model String(120)`, `tts_ref String(255)`, `tts_fast Boolean NULL`, `tts_nfe_step Integer NULL`, `tts_sh_voices String(255)`); dropped columns and enum per §6.2.
  - `issue_ticket(channel: Literal["inbound","coldcall","followup"], *, visitor_id: UUID | None = None, call_schedule_id: UUID | None = None, ttl_s: int = 60) -> str`.
  - `POST /api/voice/ticket` body `{channel, visitor_id?, call_schedule_id?}` → `{ticket}`; `inbound` is public (visitor_id required); `coldcall`/`followup` require admin auth and a `call_schedule` row in `dispatched|in_progress`.
  - `class VoiceInternal` (httpx, header `X-Internal-Token`): `catalog() -> list[dict]`, `refs(model: str) -> list[dict]`, `rescan() -> list[dict]`, `apply() -> dict`, `status() -> dict`, `preview(text: str | None, draft: dict) -> bytes` (WAV). Raises `VoiceUnavailable` on connect errors.
  - Admin routes: `GET /api/voice/catalog`, `GET /api/voice/refs?model=`, `POST /api/voice/rescan`, `GET /api/voice/status`, `POST /api/voice/preview` (audio/wav) — 503 `{"detail":"Voice service is not running"}` on `VoiceUnavailable`, 409 passthrough for busy preview.
  - `PUT /api/agent-config` validates `stt_model`/`tts_model`/`llm_model` against `VoiceInternal.catalog()` (unknown slug → 422 naming the field; voice service down → save allowed, warning in response `{"warning": "...not checked..."}`), then calls `apply()` (errors ignored, logged).

- [ ] **Step 1: Failing tests:** `test_ticket_roundtrip` (decode with jose: aud voice, exp - iat == 60, channel/ids), `test_inbound_ticket_public_requires_visitor` (422 without visitor_id), `test_coldcall_ticket_needs_admin_and_live_row` (anon 401; row `scheduled` → 409), `test_save_unknown_tts_slug_422` (fake VoiceInternal), `test_save_calls_apply`, `test_catalog_503_when_voice_down`, `test_prompt_is_bangla_only` (rendered prompt contains `"দুঃখিত, বুঝতে পারিনি। আরেকবার বলবেন?"` and not `"Banglish"` nor `"reply in English"`), `test_custom_template_with_default_language_renders` (stored template containing `{default_language}` renders with `Bangla`; saving it again → 422 `TemplateError`), `test_migration_up_down`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Migration via `uv run alembic revision --autogenerate`, then hand-check the drop of the `stt_tts_provider` enum type.
- [ ] **Step 4:** Full backend suite → PASS.
- [ ] **Step 5:** Commit `feat(realestate): voice model settings, Bangla-only prompt, voice tickets, internal proxy`.

## Phase C: voice service (realestate-agent/voice)

### Task 8: Package, venv, ticket check, TTS text pipeline

**Files:**
- Create: `realestate-agent/voice/pyproject.toml` (name `revoice`, py `>=3.12,<3.13`, deps `python-jose[cryptography]`, `fastapi`, `uvicorn[standard]`; extra `dev = [pytest, httpx]`), `voice/scripts/setup_venv.sh` (VM: like voice-agent's: cu128 torch, `-e ../../voice-agent/server[runtime,dev]`, `-e ../backend`, `-e .[dev]`, NLTK punkt_tab), `voice/scripts/setup_venv_pc.sh` (no CUDA: `-e ../../voice-agent/server[dev]`, `-e ../backend[dev]`, `-e .[dev]`), `voice/revoice/{__init__,config,auth,speech_text}.py`
- Test: `voice/tests/test_auth.py`, `voice/tests/test_speech_text.py`, `voice/tests/conftest.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class VoiceConfig` from env (via `app.config.get_settings()` for DB/JWT + own keys): `port=8030, slots=3, internal_token, jwt_secret, logs_dir=Path("logs"), heartbeat_s=30, drain_timeout_s=300`; `VoiceConfig.load() -> VoiceConfig`.
  - `@dataclass(frozen=True) class Ticket: channel: str; visitor_id: UUID | None; call_schedule_id: UUID | None`; `verify_ticket(token: str, secret: str) -> Ticket`, raises `TicketError`.
  - `def to_speech(text: str) -> str` (§7.3 step 1): Bangla-only port of `speech_numbers` + `speech_words` (phone numbers digit by digit; লাখ/কোটি/হাজার amounts; respellings). Sync, no LiveKit.

- [ ] **Step 1: Failing tests:** `test_verify_valid`, `test_verify_expired`, `test_verify_wrong_aud`, `test_verify_bad_signature`; `test_phone_digits` (`"01711234567"` → output contains no ASCII digits and is the digit-by-digit Bangla reading from today's `_speak_phone` in Bangla mode), `test_lakh_amount` (`"২৫ লাখ টাকা"` → `"পঁচিশ লাখ টাকা"`), `test_crore_amount` (`"১ কোটি ৮৩ লাখ টাকা"`), `test_rent_thousands` (`"২৫,০০০ টাকা"` → `"পঁচিশ হাজার টাকা"`), `test_plain_text_unchanged`. Copy the Bangla cases of the old `test_speech_numbers.py` / `test_speech_words.py` verbatim as well.
- [ ] **Step 2:** `bash scripts/setup_venv_pc.sh`; run `.venv/Scripts/python -m pytest -q` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** Commit `feat(revoice): package, venv scripts, ticket check, Bangla TTS text pipeline`.

### Task 9: Slot pool and WebSocket endpoint

**Files:**
- Create: `voice/revoice/slots.py`, `voice/revoice/app.py`
- Test: `voice/tests/test_slots.py`, `voice/tests/test_ws.py`, `voice/tests/fakes.py` (fake session recording `handle` commands, `attach`/`detach`, `on_client_audio`)

**Interfaces:**
- Consumes: `verify_ticket` (Task 8).
- Produces:
  - `SlotState = Literal["idle", "in_call", "loading", "failed"]`; `@dataclass class Slot: id: int; session: Any; version: int; state: SlotState; call: Any = None`.
  - `class SlotPool: __init__(self, build: Callable[[int, int], Any], size: int)` (build(slot_id, version) → session); `acquire(self) -> Slot | None` (atomic; None when none idle or `draining`); `release(self, slot: Slot) -> None`; `draining: bool`; `status(self) -> dict` (`{"slots":[{"id","state","version"}], "draining": bool, "limit": int}`); `on_release: Callable[[Slot], None] | None` (used by Task 11).
  - `create_app(config: VoiceConfig, pool: SlotPool, call_factory: Callable[[Slot, Ticket, Callable], CallController]) -> FastAPI`; `/ws?ticket=`: bad ticket → close 4401; no slot → send `{"type":"error","code":"busy","message":<busy text>}` then close 1013; else attach, run the controller, forward binary to `session.on_client_audio`, JSON to `controller.on_command`; `/health` → `{"ok": true}`. Same-origin check as voicebot's `_same_origin`, allowing `BACKEND_CORS_ORIGINS`.
  - Forbidden on this socket (→ `{"type":"error","code":"forbidden"}`): `update_settings`, `select_model`, `update_rag` and every `rag_*`, `clear`, `rescan`.

- [ ] **Step 1: Failing tests:** `test_acquire_until_full_then_none` (size 3), `test_acquire_is_atomic_under_threads` (1 idle slot, 20 threads acquire → exactly one Slot), `test_draining_refuses`, `test_ws_busy_when_full` (TestClient, 3 sockets open, 4th gets busy JSON + close 1013), `test_ws_bad_ticket_4401`, `test_ws_forbidden_commands`, `test_disconnect_releases_slot`, `test_heartbeat_timeout_frees_slot_and_finalizes` (heartbeat_s=0.2, client goes silent → slot idle, controller `end("timeout")` called once, fake session got `stop_listening` and `stop_speaking`).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** Commit `feat(revoice): slot pool and call WebSocket`.

### Task 10: Call controller: context, prompt, greeting, tools, persistence

**Files:**
- Create: `voice/revoice/call.py`, `voice/revoice/tools.py`, `voice/revoice/persist.py`
- Test: `voice/tests/test_call.py`, `voice/tests/test_tools_adapter.py`, `voice/tests/test_persist.py` (test Postgres via backend fixtures)

**Interfaces:**
- Consumes: `ToolExecutor`/`bind_emit` (Task 1), greeting modes + `tts_text_hook` (Task 2), `tools_for`/`run_tool`/`submit_form`/`resolve_call`/`TranscriptRecorder` (Task 6), `build_system_prompt` + greeting templates (Task 7), `to_speech` (Task 8), `Slot` (Task 9).
- Produces:
  - `class RealEstateTools(ToolExecutor)`: `__init__(self, userdata: SessionUserdata, specs: list[ToolSpec], recorder: TranscriptRecorder)`; `schemas()`; `call(name, args) -> dict` (delegates to `run_tool`, records tool call/result in the transcript, unknown name → `{"error": ...}`); `bind_emit(emit)` sets `userdata.emit` (no-op when None).
  - `class CallController`: `__init__(self, slot: Slot, ticket: Ticket, emit: Callable[[dict], None])`; `start(self) -> None` (resolve call, set conversation system prompt on the session, install `RealEstateTools` with tools on, create the conversation row, for cold/follow-up set `answered_at` and status `in_progress`, then `session.handle({"type":"start_call", ...})`: inbound `greeting_mode="clip"` with the rendered inbound template as `greeting_text` fallback; cold/follow-up `greeting_mode="text"` with the rendered personal template); `on_command(self, cmd: dict) -> None` (`ping` → touch; `booking_form_submit` → `submit_form` → emit `{"type":"booking_form_result","ok","errors"}`; `start_listening`/`stop_listening`/`stop_speaking`/`send_text`/`playback_started`/`playback_cut` → session; others forbidden per Task 9); `end(self, reason: str) -> None` (idempotent: stop listening/speaking, transcript finish, `completed_at` + `outcome` for cold/follow-up, save last search to the client, unbind tools, clear the session conversation).
  - User and assistant turns reach the transcript from the session's `metrics_sink` records (user text, final reply text) — `persist.TurnPersister(recorder)` is chained into the slot's metrics sink by `build_slot` callers.
  - `end_call` event: controller watches emitted events; after `end_call` it waits for the reply's `assistant_done` (max 10 s) then closes the socket with 1000.
  - Persistence buffer: DB write failures are queued in memory and retried in `end()`; a failed retry is logged, never raised.

- [ ] **Step 1: Failing tests:** `test_inbound_start_uses_clip_with_text_fallback`, `test_coldcall_start_synthesizes_personal_greeting` (client `"রহিম"` → greeting_text contains `রহিম`; `answered_at` set), `test_prompt_set_on_session`, `test_tools_adapter_records_transcript`, `test_unknown_tool_is_error_result`, `test_booking_form_submit_roundtrip`, `test_booking_form_submit_during_reply_books_once` (submit while the fake session is mid-reply and the LLM also calls `book_appointment` → exactly one `bookings` row), `test_end_is_idempotent_and_finalizes` (`ended_at`, `message_count` set once), `test_db_down_buffers_and_retries` (first insert raises `OperationalError`, end() retries, row exists), `test_end_call_closes_after_done`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** Commit `feat(revoice): call controller, real-estate tools adapter, transcript persistence`.

### Task 11: Settings apply, internal API, VRAM slot plan, preview, service main

**Files:**
- Create: `voice/revoice/settings_apply.py`, `voice/revoice/internal.py`, `voice/revoice/__main__.py`
- Modify: `voice/revoice/app.py` (mount internal router, lifespan builds shared parts + pool)
- Test: `voice/tests/test_settings_apply.py`, `voice/tests/test_internal.py`

**Interfaces:**
- Consumes: `build_shared`/`build_slot` (Task 4), `SlotPool` (Task 9), `ResolvedAgentConfig` (Task 7).
- Produces:
  - `@dataclass(frozen=True) class AppliedSettings: stt_model: str; tts_model: str; tts_ref: str | None; tts_fast: bool; nfe_step: int; sh_voices: tuple[str, ...]; llm_model: str; reasoning: str; temperature: float; max_tokens: int`; `from_config(cfg: ResolvedAgentConfig, env: Settings) -> AppliedSettings` (NULL → env default).
  - `def slot_limit(entries, s: AppliedSettings, gpu_total_mb: int, max_slots: int = 3) -> int` = `max(1, min(max_slots, (gpu_total_mb - llm_mb - 2048) // (tts_mb + stt_mb)))` where `llm_mb` is the GGUF entry's `vram_mb` (0 for OpenRouter) and `tts_mb`/`stt_mb` the entries' `vram_mb` (per slot, Task 4 decision).
  - `class Applier: __init__(self, pool, shared, env, load_config: Callable[[], ResolvedAgentConfig])`; `apply(self) -> dict` (new version; idle slots rebuilt now → `loading` → `idle`/`failed`; `in_call` slots rebuilt on release; pool resized to `slot_limit`; local-GGUF LLM change → `pool.draining = True`, wait until no `in_call` or `drain_timeout_s` (then `controller.end("model_switch")` after speaking `"দুঃখিত, এখন কলটি শেষ করতে হচ্ছে। একটু পরে আবার কল করুন।"` via text greeting path), restart `shared.llm_server`, rebuild, `draining=False`); a failed rebuild keeps the old session and records `last_error`); `status(self) -> dict` (pool status + `pending_version`, `last_error`, `slot_limit`).
  - Internal routes (header `X-Internal-Token` must equal `INTERNAL_TOKEN`, else 401; bound to 127.0.0.1 by `__main__` unless `VOICE_HOST` set): `GET /internal/catalog` (catalog entries incl. `label`, `kind`, `family`, `vram_mb`, `reasoning` support), `GET /internal/tts/refs?model=`, `POST /internal/rescan`, `POST /internal/apply`, `GET /internal/status`, `POST /internal/preview` `{text?, draft?}` → WAV from an idle slot's TTS, 409 `{"detail":"All voice slots are busy"}` when none idle; default text `"আসসালামু আলাইকুম, আমি আপনাকে কীভাবে সাহায্য করতে পারি?"`.
  - `python -m revoice` runs uvicorn on `VOICE_PORT`. Slot n logs to `<logs_dir>/slot-<n>/` (passed as `build_slot(..., logs_dir=...)`).
  - Cached apology clip per slot: on slot build synthesize `"দুঃখিত, একটু সমস্যা হচ্ছে। আরেকবার বলবেন?"` once; the controller plays it (clip path) when a turn's LLM fails twice (§8).

- [ ] **Step 1: Failing tests:** `test_slot_limit_f5_is_3` (32607 MB GPU, F5 3000, STT 1500, OpenRouter LLM), `test_slot_limit_fish_is_1` (Fish 19800), `test_slot_limit_never_zero`, `test_apply_rebuilds_idle_now`, `test_apply_defers_busy_slots` (2 in_call + 1 idle → only idle rebuilt; on release each busy slot rebuilt with the new version), `test_gguf_switch_drains` (draining True during wait; new acquire → None; server restarted once after calls end), `test_drain_timeout_ends_calls`, `test_failed_rebuild_keeps_old`, `test_internal_requires_token`, `test_preview_busy_409`, `test_llm_failure_plays_apology_clip`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Whole voice suite → PASS.
- [ ] **Step 5:** Commit `feat(revoice): settings apply, VRAM slot plan, internal API, preview, entry point`.

### Task 12: Missed cold calls and backend status wiring

**Files:**
- Modify: `backend/app/api/routes_schedule.py` (endpoint the incoming page calls when it gives up), `backend/app/models/call_schedule.py` (`CallStatus.missed` if absent + migration), `backend/app/api/routes_dashboard.py` (no change unless it reads removed fields)
- Test: `backend/tests/test_schedule_missed.py`

**Interfaces:**
- Produces: `POST /api/schedule/{id}/missed` (admin) body `{reason: str}` → status `missed`, `outcome` = reason, only from `dispatched`; else 409.

- [ ] **Step 1: Failing tests:** `test_missed_from_dispatched` (outcome `"no free voice slot"`), `test_missed_from_in_progress_409`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Backend suite → PASS.
- [ ] **Step 5:** Commit `feat(realestate): mark a cold call missed when no voice slot frees up`.

## Phase D: frontend (realestate-agent/frontend)

### Task 13: Voice client and session provider

**Files:**
- Create: `frontend/lib/voice-client/{ws.ts,protocol.ts,state.ts,audio.ts,recorder-worklet.ts,player-worklet.ts}` (ported from `voice-agent/web/src/{ws,protocol,state,tts,exclusive}.ts` and its worklets), `frontend/components/voice/voice-session-provider.tsx`, `frontend/lib/voice-events.ts` (replaces `lib/livekit-text-streams.ts`), `frontend/vitest.config.ts`
- Modify: `frontend/package.json` (add `vitest`, script `"test": "vitest"`), `frontend/next.config.ts` (rewrite `/voice/:path*` → `VOICE_URL` default `http://localhost:8030`; WebSocket upgrade passes through in dev; production goes through the VM's reverse proxy — documented in Task 16)
- Test: `frontend/lib/voice-client/*.test.ts`, `frontend/lib/voice-events.test.ts`

**Interfaces:**
- Produces:
  - `type VoiceChannel = "inbound" | "coldcall" | "followup"`.
  - `useVoiceSession(): { connection: "idle"|"connecting"|"connected"|"busy"|"error"|"ended"; agentState: "listening"|"thinking"|"speaking"|"idle"; transcript: TranscriptItem[]; micOn: boolean; setMic(on: boolean): void; sendText(text: string): void; start(opts: {channel: VoiceChannel; visitorId?: string; callScheduleId?: string}): Promise<void>; hangUp(): void; levels: {mic: number; agent: number}; send(cmd: object): void; subscribe(type: string, fn: (ev: any) => void): () => void }` from `<VoiceSessionProvider>`.
  - `TranscriptItem = { id: string; role: "user"|"assistant"; text: string; final: boolean }` built from `user_transcript`, `assistant_delta`/`assistant_segment`/`assistant_done`.
  - `voice-events.ts`: `useShortlist()`, `useListingFocus()`, `useBookingForm()` (returns form + `submit(values): Promise<{ok:boolean; errors:Record<string,string>}>` with 15 s timeout), `useEndCall(onEnd)` — same return shapes as the hooks in `livekit-text-streams.ts` today.
  - `start()` gets a ticket from `POST /backend/api/voice/ticket`, opens `/voice/ws?ticket=`, sends `ping` every 10 s, sets `connection="busy"` on the busy error.

- [ ] **Step 1: Failing tests:** `ws.test.ts` (fake WebSocket: busy error → state busy; ping every 10 s with fake timers; binary frames go to the player), `state.test.ts` (event sequence → transcript items and agentState), `voice-events.test.ts` (shortlist/focus/form events update hooks; `submit` resolves on `booking_form_result` and rejects after 15 s).
- [ ] **Step 2:** `pnpm test --run` → FAIL.
- [ ] **Step 3:** Implement (port, keep voicebot's protocol names).
- [ ] **Step 4:** `pnpm test --run && pnpm exec tsc --noEmit` → PASS.
- [ ] **Step 5:** Commit `feat(realestate-web): voice WebSocket client, session provider, voice events`.

### Task 14: Rewire site, chat bubble, call UI and incoming calls; remove LiveKit

**Files:**
- Modify: `components/app/{app,view-controller,apartment-card,apartment-shortlist,booking-form-card}.tsx`, `components/app/call/*`, `components/chat-bubble/*`, `components/property/viewing-property.tsx` (viewing listing → command `{type:"viewing", property_id}`; add it to Task 10's allowed commands, setting `userdata.viewing_property_id`), `components/agents-ui/**` (levels from `useVoiceSession().levels`), `hooks/{useAgentEndCall,useMicOnConnect,useAgentErrors}.ts*`, `app/dashboard/incoming/[id]/page.tsx` (answer → `start({channel, callScheduleId})`; busy → "connecting…" retry every 5 s up to 60 s then `POST /backend/api/schedule/{id}/missed` `{reason:"no free voice slot"}`), `app/dashboard/schedule/page.tsx` (no dial number / listen link), `app/dashboard/conversations/[id]` (no listen link)
- Delete: `app/api/token`, `app/api/listen-token`, `app/dashboard/listen`, `lib/livekit-text-streams.ts`, `components/agents-ui/agent-session-provider.tsx` and other files whose only job was LiveKit plumbing; `package.json`: remove `@livekit/components-react`, `@livekit/protocol`, `livekit-client`, `livekit-server-sdk`
- Test: `components/app/call/status.test.ts` (if status mapping changes), `app/dashboard/incoming/retry.test.ts` (extract the retry loop as `lib/incoming-retry.ts: retryUntilSlot(start, {everyMs:5000, maxMs:60000}) -> Promise<"connected"|"missed">`)

- [ ] **Step 1: Failing tests:** `retryUntilSlot` (fake timers: busy ×3 then connected → "connected"; busy for 60 s → "missed" with `start` called 13 times: the first try plus one every 5 s).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement the rewiring; busy text in the call UI: "আমাদের এজেন্ট এখন অন্য কলে আছেন, একটু পরে আবার চেষ্টা করুন।"; voice down text: "ভয়েস সার্ভিস চালু নেই"; `error` events with code `tts_error`/`tts_failed`/`llm_error` show "একটু সমস্যা হয়েছে…" and the call stays connected.
- [ ] **Step 4:** `grep -rn "livekit" frontend --include=*.ts --include=*.tsx` → no hits; `pnpm install && pnpm test --run && pnpm exec tsc --noEmit && pnpm lint && pnpm build` → all PASS.
- [ ] **Step 5:** Commit `feat(realestate-web): site, chat bubble, call UI and incoming calls on the voice service; LiveKit removed`.

### Task 15: Dashboard Chatbot > Model tab

**Files:**
- Modify: `components/dashboard/chatbot/{model-tab,voice-section,config-draft,use-config-draft,chatbot-view}.tsx|ts`, `lib/api-client.ts` (types + `api.voice.{catalog,refs,rescan,status,preview}`)
- Delete: `components/dashboard/chatbot/quick-reply-section.tsx`
- Create: `components/dashboard/chatbot/{llm-section,stt-section,voice-status-strip}.tsx`
- Test: `components/dashboard/chatbot/config-draft.test.ts`

**Interfaces:**
- Consumes: admin routes (Task 7), status shape (Task 11).
- Produces: draft fields `stt_model, tts_model, tts_ref, tts_fast, tts_nfe_step, tts_sh_voices, llm_model, reasoning_effort, temperature, max_output_tokens`. Changing `tts_model` clears `tts_ref` and reloads refs. Reasoning select shown only when the LLM entry says it supports reasoning. Refs over 12 s show ⚠ and the warning text from the catalog. Slot limit < 3 shows "এই মডেলে একসাথে <n>টি কল". Status strip polls `/backend/api/voice/status` every 5 s. A "Rescan runs" button calls `api.voice.rescan()` and refreshes the model lists.

- [ ] **Step 1: Failing tests:** `changing tts_model clears tts_ref`, `draft to payload has no provider fields`, `reasoning hidden for non-reasoning llm`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `pnpm test --run && pnpm exec tsc --noEmit && pnpm lint` → PASS.
- [ ] **Step 5:** Commit `feat(realestate-web): model settings from the voice catalog and training runs`.

## Phase E: run it

### Task 16: Dev scripts, env, docs, full test run

**Files:**
- Create: `realestate-agent/scripts/dev.sh` (VM: `docker compose up -d postgres chroma`, `alembic upgrade head`, then in tmux windows: backend 8010, scheduler, voice `python -m revoice`, frontend `pnpm dev`), `realestate-agent/scripts/test.sh` (backend + voice + frontend suites)
- Modify: `realestate-agent/.env.example` (one file: backend keys kept minus removed ones; voice keys from spec §6.6; `OPENROUTER_PROVIDER_SORT=throughput`, `LLAMA_PARALLEL=3`, `LLAMA_PORT=8092`, `LLAMA_CONTAINER=realestate-llama`, `INTERNAL_TOKEN`, `VOICE_URL`), `realestate-agent/README.md` (setup on VM, ports, SSH tunnel `-L 3000:localhost:3000`, microphone needs localhost/HTTPS, how new training runs appear: Rescan runs), root `README.md` (one line pointing at the sub-project)
- Test: none new.

- [ ] **Step 1:** `bash realestate-agent/scripts/test.sh` and `cd voice-agent/server && $VA_PY -m pytest -q` → all PASS (voice-agent known PyAV exception only).
- [ ] **Step 2:** Commit `docs(realestate): dev scripts, env example, README`.

### Task 17: VM checks (only when the user says the GPU is free)

- [ ] **Step 1:** Ask the user for the OK and to stop the voice-agent playground if it is running. Then on the VM: pull the branch (check overlap with the VM's uncommitted edits first), `realestate-agent/voice/scripts/setup_venv.sh`, `cd realestate-agent/frontend && pnpm install`, copy `.env`, `scripts/dev.sh`.
- [ ] **Step 2:** One inbound call end to end through an SSH tunnel: greeting clip plays, apartment search shows cards, booking form fills and books (row in `bookings`), transcript visible live on the conversation page. Record per-turn latency from `voice/logs/slot-*/turns.jsonl`.
- [ ] **Step 3:** Three parallel calls (three browser tabs/devices): all three answered, a fourth gets busy, median first-audio per slot recorded.
- [ ] **Step 4:** A scheduled cold call from the seed data: rings, answers, personal greeting synthesized, `answered_at`/`completed_at` set.
- [ ] **Step 5:** Change TTS ref in the dashboard during a call: the live call keeps its voice, the next call uses the new one. Switch TTS to Fish S2 Pro: status shows 1 slot.
- [ ] **Step 6:** Report results to the user; write them into spec §13 (new section "VM results") and commit `docs(realestate): VM check results`.
