# Voice agent: switchable LLM (Qwen, Gemma 4 E4B, fine-tuned runs)

Date: 2026-12-09. Branch: feat/voice-agent-llm-select. Builds on the voice agent (docs/superpowers/specs/2026-12-02-voice-agent-design.md).

## 1. Goal

The voice agent's settings panel gets an **LLM** dropdown next to Final STT and TTS. It lists:

- the base models in `catalog.toml`: Qwen3.5-9B (today's model) and Gemma 4 E4B, both Q4_K_M GGUFs from Hugging Face;
- every finished platform LLM run that exported a GGUF (`llm-sft` task, `gguf` artifact), found the way TTS runs are found today, so a new fine-tune appears after "Rescan" with no code change.

Choosing an entry restarts llama-server with that model, keeps the conversation, and the next turn uses it. Decided by the user: option B (base entries + runs, 2026-12-09).

## 2. Non-goals

- Tool calling (the seller tool set) and per-model system prompts. The fine-tuned seller model gets the voice agent's current system prompt and no tools.
- Switching the `transformers` backend, or a server the app did not start (`LLAMA_AUTOSTART=false`). There the dropdown shows the current model, disabled, with the reason as its title.
- Two LLMs loaded at once.

## 3. Catalog

`Entry.kind` gains `"llm"` (role `None`). An LLM entry has `engine = "llamacpp"`, `device = "cuda"`, `family` (`qwen`, `gemma`), `vram_mb`, `label` and `model`, which is either:

- an HF reference `<repo>:<quant>` (passed to `llama-server -hf`), or
- an absolute path to a `.gguf` file (passed to `-m`). Which one is decided by `model.endswith(".gguf")`.

Validation: an llm entry has no role and `engine == "llamacpp"`.

Base entries added to `catalog.toml`:

| slug | model | vram_mb | label |
|---|---|---|---|
| `qwen3-5-9b` | `unsloth/Qwen3.5-9B-GGUF:Q4_K_M` | 7000 | Base · Qwen3.5-9B Q4_K_M (unsloth) |
| `gemma-4-e4b` | `unsloth/gemma-4-E4B-it-GGUF:Q4_K_M` | 6500 | Base · Gemma 4 E4B-it Q4_K_M (unsloth) |

Runs (`voicebot/bn/runs.py`): a run with `config.task == "llm-sft"` and an export artifact of format `gguf` whose `path` is an existing `.gguf` file becomes an llm entry: slug = run id, `model` = the absolute file path, family from the base model name (`gemma` / `qwen` / else `llm`), `vram_mb` = file size in MB + 1200, label = run name (as for TTS runs) + " (r-…)". Runs whose train dataset name starts with `smoke-` are skipped (platform smoke tests).

## 4. Startup choice

New setting `LLM_MODEL` (a catalog slug). When unset: the llm entry whose `model` equals `LLAMA_HF_REPO`; when none matches, startup fails with "LLM_MODEL is not set and LLAMA_HF_REPO matches no llm entry in the catalog". Without `catalog.toml` (v1 mode) nothing changes: `LLAMA_HF_REPO` is used and there is no dropdown. The VM's current `.env` (LLAMA_HF_REPO = the Qwen repo) keeps working unchanged.

## 5. llama-server

`LlamaServer` takes the model to load (an `Entry`, or the v1 `LLAMA_HF_REPO`):

- HF reference: today's command (`-hf <repo:quant> --no-mmproj`).
- File, binary runtime: `-m <path>`.
- File, docker runtime: the file's folder mounted read-only (`-v <dir>:/models:ro`) and `-m /models/<name>`.

The rest of the command (`--jinja -ngl 99 -np 1 -c LLAMA_CTX`, port) is unchanged. Requests keep sending `chat_template_kwargs.enable_thinking = false` (already done for every request; Gemma 4 needs it, see memory/spec of the Gemma backbone).

`LlamaCppBackend.switch(entry)`: stop the current server, start one with the new model, wait for health (`LLAMA_START_TIMEOUT`). On failure: start the previous model again and raise an error naming the failure; when the previous model also fails to start, the backend is left without a server and every turn reports `llm_error` until a switch succeeds. `model_label` follows the loaded entry.

## 6. Session and protocol

- `select_model` accepts `role = "llm"`. It is refused while a turn runs or another switch runs (same rules as STT/TTS). The switch holds the turn lock, so a turn spoken during the load waits; the UI shows the LLM picker as loading.
- The conversation history is kept: the new model answers the next turn with the same history.
- `config` gains `llm` (current slug, absent without a catalog) and `llm_switchable` (bool). `llm_vram_mb` becomes the current entry's `vram_mb` (the `LLM_VRAM_MB` setting stays as the fallback without a catalog).
- `model_status` / `model_switch` events work for `llm` as for the other roles; the turn log records the `llm` slug per turn.

## 7. UI

- `Role` gains `"llm"`; `CatalogEntry.kind` gains `"llm"`.
- A **LLM** picker is the first row of the model pickers, built from `kind == "llm"` entries; disabled while locked or when `llm_switchable` is false (title: "LLM switching needs the llamacpp backend with LLAMA_AUTOSTART=true").
- The VRAM line counts the chosen LLM's `vram_mb`.
- The status bar's model line adds `llm=<slug>`.

## 8. Errors

| Case | Result |
|---|---|
| unknown slug / not an llm entry | `bad_model` error, nothing changes |
| new model fails to start (bad file, OOM, timeout) | previous model restarted; `model_status failed` with the llama-server log tail |
| previous model also fails | `model_status failed`; turns give `llm_error` until a switch succeeds |
| run folder deleted after it was listed | start fails as above |

## 9. Testing

PC (no GPU): catalog validation of llm entries; runs scan (gguf run listed, smoke- skipped, missing file skipped, label/vram); LLM_MODEL resolution; LlamaServer command for hf/file × binary/docker; backend switch success, failure-with-restore, double failure (fake server factory); session select_model llm (busy refusal, success emits config with new llm, failure); web picker render/disable and vram sum (vitest).

VM (needs the GPU; only when the user says it is free): switch Qwen → Gemma 4 E4B (first switch downloads ~5 GB) → a run GGUF (r-9ee46006) and back; replies are Bangla with no thinking text; time-to-first-token in turns.log per model.

## 10. Notes

- The seller check run r-8c343f89 has `export: []`; a seller model only appears here when its recipe exports `gguf`.
- Each run's `gguf` export also has an mmproj file; it is ignored (`--no-mmproj` / `-m` of the model file only).
