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

## Settings

`.env` (copied from `.env.example`, each key documented there; applied on restart). The ones that matter:

| Setting | Default | Meaning |
|---|---|---|
| `LLM_BACKEND` / `LLAMA_HF_REPO` | `llamacpp` / `unsloth/Qwen3.5-9B-GGUF:Q4_K_M` | LLM; another GGUF is only an env change |
| `LLAMA_PORT`, `WEB_PORT` | 8091, 8020 | own ports so the bot runs beside LocalVoiceAgent |
| `STT_FINAL` / `STT_REALTIME` | `r-5af3e11f` / `off` | startup model slugs from `catalog.toml` or the runs |
| `TTS_MODEL` | `r-238b721e` | startup TTS slug |
| `STT_SILENCE_SEC` | 0.6 | silence that ends a turn |
| `LLM_MAX_TOKENS` | 256 | set from the LLM check (see `docs/vm-checks.md`) |
| `RAG_EMBEDDER` | `hf:BAAI/bge-m3` | RAG embedder |
| `VOICE_RUNS_ROOT` | `/srv/mlops/runs` | finished runs scanned for fine-tuned models |

The UI settings panel changes models, the reference voice, F5 steps, barge-in (`off` or `onset`), diarization and RAG at run time. "Rescan runs" picks up newly finished training runs without a restart. Word alignment and realtime STT are refused for Bangla (the panel shows the reason).

## Logs

All under `voice-agent/logs/`:

- `turns.jsonl`: one record per turn: latency spans, models and settings, streaming-STT chunk timings, TTS sentence timings, GPU samples.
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

## Tests (no GPU, network or models)

```
bash voice-agent/scripts/test.sh    # server pytest (extras dev, runtime, rag) + web vitest
```

Currently server 471 passed, web 93 passed. GPU checks are in `docs/vm-checks.md`.

## Known open issues

- Chatterbox endings garble (base and fine-tuned). `AlignmentStreamAnalyzer` is off because the fine-tuned vocab is 2530, not the 2454 that `T3Config.is_multilingual` requires.
- The reference clip `Farhan.wav` ends tight (40 ms of silence); pick a better clip.
- IndicF5 endings are improved but not removed; the clean fix is training on v3 data.
- Qwen3.5-9B Bangla quality is unmeasured until the LLM check runs.
- Barge-in history is a length-based estimate of what was spoken.
- Noto Sans Bengali loads from Google Fonts: the client needs internet, otherwise the system font is used.
- The word aligner cannot align Bangla script, so word reveal is proportional (and the aligner is refused).

## Layout

`server/voicebot/` FastAPI app, session, STT/TTS/LLM, RAG (`bn/` holds the Bangla additions: Whisper fixes, streaming STT, runs scanner, CT2 conversion, TTS worker engine, turn records, LLM check); `web/` React UI; `bench/` benchmark data; `scripts/` VM scripts; `PORTED.md` the source commit and every edit to copied code.
