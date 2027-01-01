# Bangla voice agent

A local Bangla voice bot: speak into the browser, get a spoken answer. It is a port of LocalVoiceAgent (source commit in `PORTED.md`) with Bangla speech models: Whisper (streaming decode at pauses) for speech to text, Qwen3.5-9B through llama.cpp for the reply, and IndicF5, Chatterbox or CosyVoice (run as worker processes from the platform's TTS backends) for speech. It also has RAG over uploaded documents (`BAAI/bge-m3`), optional speaker diarization, barge-in, and a `/call` page. Fine-tuned STT and TTS runs from the MLOps platform appear in the model lists after a rescan.

Target: the Linux GPU VM (Ubuntu 24.04, NVIDIA driver, Docker with nvidia-container-toolkit, uv, Node). The PC is only for editing and the no-GPU tests.

## Setup on the VM

```
cd voice-agent
scripts/install_system_deps.sh   # system packages
scripts/setup_venv.sh            # .venv with torch 2.7.1 (cu128) and the server extras
npm --prefix web install
cp .env.example .env             # then edit
scripts/check_vm.sh              # GPU, Docker runtime, disk, TTS backend venvs; last line OK
```

The TTS workers need the platform's backend venvs (`backend/workers/backends/{f5,chatterbox,cosyvoice}/.venv`, built by `scripts/setup_venvs.sh` at the repo root). `VOICE_RUNS_ROOT` (default `/srv/mlops/runs`) is where finished training runs are scanned; `VOICE_CT2_CACHE` (default `~/.cache/voice-agent/ct2`) holds Whisper models converted to CTranslate2 once.

## Run

Development (API on 8020, Vite on 5180):

```
scripts/dev.sh
```

Production build: `npm --prefix web run build`, then `cd server && ../.venv/bin/python -m voicebot.web`. The first start loads the models and, with `LLAMA_AUTOSTART=true`, starts the `voice-agent-llama` container (the GGUF, 5.7 GB, downloads on first run). Run it in `tmux` so it survives a dropped SSH connection. Browsers need HTTPS (or localhost) for the microphone: through the tunnel below the page is on `localhost`, which is allowed; `scripts/make_cert.sh` makes a certificate for direct access.

## Reaching it from your PC

```
ssh -L 8020:localhost:8020 -L 5180:localhost:5180 xr23@<vm-ip>
```

Open `http://localhost:5180` (and `/call` for the call page).

**Start call** (the playground's button next to the mic, and the call page's button) starts a new conversation, turns the mic on and plays the selected voice's reference clip as the bot's greeting. It is the clip itself, not synthesized, so pick a short reference whose text is a greeting (e.g. `Lina(short)`: "জি, আমি লিনা। বলুন, কীভাবে সাহায্য করতে পারি?"). The greeting goes into the LLM's history as the first bot message, so the bot does not greet again. Voices without a clip (Chatterbox's built-in voice) and the PC-speakers mode (`AUDIO_IO=server`) start silent.

## Settings

`.env` (copied from `.env.example`, each key documented there; applied on restart). The ones that matter:

| Setting | Default | Meaning |
|---|---|---|
| `LLM_BACKEND` / `LLAMA_HF_REPO` | `llamacpp` / `unsloth/Qwen3.5-9B-GGUF:Q4_K_M` | LLM; another GGUF is only an env change |
| `LLM_MODEL` | empty | catalog slug of the LLM to start with (`qwen3-5-9b`, `gemma-4-e4b`, `bangla-llm-qwen2-5-7b` or a run id with a GGUF export; a catalog entry whose `.gguf` file is missing on this machine is not listed); empty = the llm entry whose model is `LLAMA_HF_REPO`. The UI's LLM dropdown switches it (restarts llama-server; needs `LLAMA_AUTOSTART=true`) |
| `LLAMA_PARALLEL` | 1 | llama-server `--parallel` slots (concurrent chats); 1 keeps the command unchanged; `LLAMA_CTX` is split across the slots |
| `OPENROUTER_PROVIDER_SORT` | `throughput` | provider routing sent with every OpenRouter request (LLM, TTS, STT): `throughput`, `latency`, `price`, or `off` for none. The playground now defaults to `throughput` too (the real-estate voice service shares this setting); `off` restores the old behaviour (no provider field) |
| `LLAMA_PORT`, `WEB_PORT` | 8091, 8020 | own ports so the bot runs beside LocalVoiceAgent |
| `STT_FINAL` / `STT_REALTIME` | `r-5af3e11f` / `off` | startup model slugs from `catalog.toml` or the runs. `bangla-ctc-small` is a 56 MB CPU model with punctuation (no GPU memory, more errors than the fine-tuned Whisper, CC BY-NC: testing only). `tinyasr-bn` / `tinyasr-ar` are 30-35 MB CPU models (Apache-2.0); run `scripts/build_tinyasr.sh` once to list them |
| `TTS_MODEL` | `r-238b721e` | startup TTS slug |
| `TTS_REF` | empty | reference clip to start with, by file stem (the training speaker, e.g. `Farhan(premium)`) or path; empty = the run's own clip |
| `TTS_SH_VOICES` | `Farhan,Lina` | voices whose lone স is sent to the TTS as শ (they say it "ch"); names before any bracket, comma-separated; `off` = none. Clusters (স্কুল) keep স; the chat text is unchanged |
| `TTS_SEED` | `1` | fixed voice seed for every sentence. Environment only, not `.env` |
| `F5_COMMA_PIECES` | `1` | F5 speaks each comma part separately, with a real pause; `0` = off. Environment only, not `.env` |
| `STT_SILENCE_SEC` | 0.6 | silence that ends a turn |
| `LLM_MAX_TOKENS` | 256 | set from the LLM check (see `docs/vm-checks.md`) |
| `RAG_EMBEDDER` | `hf:BAAI/bge-m3` | RAG embedder |
| `VOICE_RUNS_ROOT` | `/srv/mlops/runs` | finished runs scanned for fine-tuned models |

The UI settings panel changes models, the reference voice, F5 steps, the F5 fast switch (bf16 + torch.compile; off = the old fp32 path; `F5_FAST=0` skips building it at load), barge-in (`off` or `onset`), diarization and RAG at run time. "Rescan runs" picks up newly finished training runs without a restart. Word alignment and realtime STT are refused for Bangla (the panel shows the reason).

### Using a newly trained TTS run

1. Wait until the run has exported (its page shows the export). Note its id, for example `r-1234abcd`.
2. On the VM set `TTS_MODEL=r-1234abcd` in `voice-agent/.env` and restart the voice agent, or press "Rescan runs" and
   pick the run in the TTS dropdown.
3. Check "Reference voice": it should list the run's own clip first (`Dataset voice · <speaker> (<dataset>, 9.0 s)`).
   An F5 reference must be 6-12 s: F5 cuts a longer clip to 12 s but keeps its whole transcript, and every reply
   comes out garbled. A clip over 12 s is marked ⚠ and the panel shows a warning when it is selected; at startup F5
   prefers the run's clips of at most 12 s.
4. To pin a clip across restarts and model switches, set `TTS_REF` to its name without `.wav` (the training speaker,
   for example `TTS_REF=Farhan(premium)`), or to its full path.

## Logs

All under `voice-agent/logs/` (created on first start, not in git):

- `turns.log`: the human-readable log, one block per turn. It has the models in use, what the bot heard, the full reply, the STT chunk/window/retry counts and the turn's WAV, the RAG hits (document, part, score) and the exact retrieved text the LLM got, each sentence sent to the TTS (as spoken, after number expansion) with its synthesis time, first-audio time, audio length and any error, and every latency span in seconds and ms. The system prompt and RAG template are printed in full with the session's first turn and again whenever they change; every turn names them by `prompt_id`. Model switches, barge-in false fires and diarization events are one line each.
- `turns.jsonl`: the same, one JSON record per turn (for `latency_report` and scripts), plus GPU samples and the raw STT windows.
- `conversations/voice_<start time>_<conversation id>.txt`: one plain transcript per conversation (what you said, the tools used, what the bot said), a new one after Clear or Start call. Never cleaned up. `python -m voicebot.conversation_files` makes them once from an existing `turns.jsonl`.
- `conversations/voice_<start time>_<conversation id>.flac`: the same conversation's sound, you on the left channel and the bot on the right, with the real pauses; saved after Clear, Start call or closing the page (a reconnect in the same conversation adds `_2.flac`). Browser audio only. About 1-2 MB per minute, never cleaned up; `SAVE_CONVERSATION_AUDIO=false` turns it off.
- `turns/voice_<start time>_<conversation id>.log`: one detailed file per conversation (a new one after Clear or Start call), laid out like Sellora-Agent-Service's `logs/turns/`: for each turn what you said, the reply, the models, a timeline of every step (clock time, offset from the end of your speech, duration, part, details: silence wait, STT, RAG, LLM first token and whole reply, each tool call, TTS first audio and each sentence's synthesis, playback, barge-in) and the turn's totals, all in seconds.
- `latency-<YYYY-MM-DD>.jsonl`: one JSON line per timeline step of every turn that day (`name`, `start_ts`, `offset_ms`, `duration_ms`, `metadata`, conversation and turn ids, models), plus `response` and `whole_turn`.
- `audio/`: the turn audio saved for the records.
- `stt_windows.jsonl`: the Whisper window log (retries, token counts).
- `tts-worker-<family>.log`: each TTS worker process.
- `llama-server.log`: the LLM server.
- `llm_check.jsonl`: the LLM check.

### Compare with LocalVoiceAgent

```
cd server
../.venv/bin/python -m voicebot.latency_report                      # this bot's logs/turns.jsonl
../.venv/bin/python -m voicebot.latency_report --by stt_model       # group by any record field
```

Run the same on the reference's `logs/turns.jsonl` (copy it over, or pass its path) to compare median and p90 of each span.

## LLM check

```
cd server
../.venv/bin/python -m voicebot.bn.llm_check [--max-tokens N] [--vocab PATH] [--prompts PATH]
```

Sends 20 Bangla prompts (`bench/llm_prompts_bn.txt`) through llama-server and saves the replies to `logs/llm_check.jsonl`. Each row has `tokens_source`, `"usage"` (the real count) or `"chunks"` (a low count, used when the backend reports no usage). The llama.cpp backend reports usage and `finish_reason`. Read the replies, then set `LLM_MAX_TOKENS` from the summary (replies that hit the cap) and adjust `SYSTEM_PROMPT` if replies leave Bangla script. Needs the GPU.

## System prompt and RAG

The default prompt (`DEFAULT_SYSTEM_PROMPT_BN` in `server/voicebot/config.py`) makes the bot a customer-service voice agent: one or two short spoken sentences, "আপনি", Bangla script only (Latin letters and symbols are unspeakable for the TTS; digits are fine, the TTS expands them), no lists or markdown, and facts only from the RAG notes, saying it has no information instead of guessing. The RAG template (`DEFAULT_RAG_TEMPLATE_BN`) puts the retrieved text under "তথ্যভান্ডার" and repeats that rule. `CONDUCT_RULES_BN` in the same file is part of both the default and the Sonya prompt: always আপনি (a request for তুমি, তুই or a pet name is declined kindly), no change of role, no other customer's details, no PIN or OTP, and what to say in an emergency. The seller and Sellora prompts are the text their LLMs were trained on, so they do not have it. A `SYSTEM_PROMPT` line in `.env` replaces the default, so remove it to use the built-in one; the UI's System prompt tab changes it for the session.

Writing a knowledge file for it (see `mock_rag.txt` if present): plain sentences, one topic per paragraph, each paragraph starting with the business and topic name ("রঙধনু পোশাক ঘরের ডেলিভারি খরচ ও সময়।") and under 500 characters, everyday synonyms the callers use (ছেলেদের for পুরুষদের), summary paragraphs for questions across items (price list, cheapest, what is not sold), worked examples for rules with arithmetic, and no Latin text (an email address is written as it is spoken). In the RAG tab use chunk size 500 and overlap 0 so each paragraph is its own chunk.

## Tool calling (seller LLM + mock shop)

For the fine-tuned seller LLM (Gemma 4 E4B on `seller-ecommerce`; pick its run in the LLM dropdown). The
**Tool calling (mock shop)** switch sends the 12 tools the model was trained with (`server/voicebot/shop/tools_v1.py`,
a copy of `llm-dataset/sellerds` that a test keeps identical). When the model calls a tool, the agent answers from a
mock shop (`server/voicebot/shop/mock_shop.json`: the products, prices, delivery and policies of `mock_rag.txt`, plus
stock per colour and size and four existing orders) and asks the model again, up to 4 rounds; only the final text is
spoken. The calls and results stay in the chat history, as in training, and each reply lists them under
"Tool calls" and in `logs/turns.log`.

- System prompt tab, **Seller prompt (trained)**: sets the exact training prompt and a RAG template that lets the
  model take the shop name and general rules from RAG but every product, price, stock, delivery and order fact from
  the tools. RAG stays on.
- `TOOLS_ENABLED=true` in `.env` starts with tools on, that prompt and that template. `SHOP_DATA` points at another
  shop JSON.
- Each browser session gets a fresh copy of the shop; orders placed in a call are kept in memory only.
- Test script: `mock_conversation_tools.txt`.
- **Jev pipeline** (switch under tool calling, off by default; `JEV_ENABLED=true` starts with it on): `server/voicebot/jev`.
  Jev, a small decision model on OpenRouter, reads each message next to the LLM; a lookup it is sure of starts before the
  LLM asks for it, and Gemini 3.5 Flash Lite writes one short line ("শাড়ির কালেকশন দেখছি।") heard meanwhile. The line may not
  state a result, price or promise; code drops one that does. Needs tool calling, an OpenRouter key and, for the
  line, a TTS that runs in a worker. Off, replies are the LLM alone, as before.
  The **Quick replies** switch below it (`QUICK_REPLIES`, on by default) turns off only the spoken line; the early
  lookups stay.

## Tests (no GPU, network or models)

```
bash voice-agent/scripts/test.sh    # server pytest (extras dev, runtime, rag) + web vitest
```

GPU checks are in `docs/vm-checks.md`.

## Known open issues

- Chatterbox endings garble (base and fine-tuned). `AlignmentStreamAnalyzer` is off because the fine-tuned vocab is 2530, not the 2454 that `T3Config.is_multilingual` requires.
- The reference clip `Farhan.wav` ends tight (40 ms of silence); pick a better clip.
- IndicF5 endings are improved but not removed; the clean fix is training on v3 data.
- Qwen3.5-9B Bangla quality is unmeasured until the LLM check runs.
- Barge-in history is a length-based estimate of what was spoken.
- The word aligner cannot align Bangla script, so word reveal is proportional (and the aligner is refused).

## Layout

`server/voicebot/` FastAPI app, session, STT/TTS/LLM, RAG (`bn/` holds the Bangla additions: Whisper fixes, streaming STT, runs scanner, CT2 conversion, TTS worker engine, turn records, LLM check); `web/` React UI; `bench/` benchmark data; `scripts/` VM scripts; `PORTED.md` the source commit and every edit to copied code.
