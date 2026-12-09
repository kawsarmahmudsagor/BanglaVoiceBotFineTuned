# Voice agent switchable LLM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** an LLM dropdown in the voice agent that restarts llama-server with a catalog model (Qwen, Gemma 4 E4B, platform GGUF runs).
**Architecture:** llm entries join the existing catalog (`Entry.kind == "llm"`); `LlamaServer` loads an entry (HF ref or .gguf file); `LlamaCppBackend.switch` restarts it with restore-on-failure; `ModelManager` gets role `llm`; the session's model switch handles it; the web picker shows it.
**Tech Stack:** Python 3.12 (pytest), React + TS (vitest).
**Spec:** docs/superpowers/specs/2026-12-09-voice-agent-llm-select-design.md

## Global Constraints
- Base slugs `qwen3-5-9b` (unsloth/Qwen3.5-9B-GGUF:Q4_K_M, 7000 MB) and `gemma-4-e4b` (unsloth/gemma-4-E4B-it-GGUF:Q4_K_M, 6500 MB).
- Run vram_mb = gguf file MB + 1200; runs with train dataset `smoke-*` skipped.
- Without catalog.toml or with LLM_BACKEND=transformers: no llm role, behaviour unchanged.
- Requests keep `enable_thinking: false`.

## Review Focus
1. VM `.env` without LLM_MODEL (LLAMA_HF_REPO = Qwen) must start as today. Test: resolve by LLAMA_HF_REPO.
2. A failed switch must leave the previous model serving. Test: backend switch failure restarts previous.
3. A switch while a turn runs is refused. Test: session busy refusal for llm.
4. Docker runtime with a file model must mount the file's folder read-only. Test: command docker+file.
5. Rescan keeps the current llm entry even if its run vanished. Covered by existing ModelManager.rescan (role-agnostic); test adds llm.

### Task 1: Catalog + runs + LLM_MODEL resolution
Files: voicebot/catalog.py, catalog.toml, voicebot/bn/runs.py, voicebot/config.py, new voicebot/llm/select.py; tests test_catalog.py, test_bn_runs.py, new test_llm_select.py.
Produces: `Entry(kind="llm", role=None, engine="llamacpp")`; `is_file_model(entry) -> bool`; `resolve_llm(entries, settings) -> Entry` (raises ConfigError); Settings.llm_model (LLM_MODEL, default "").
- [ ] tests: llm entry valid; llm with role / other engine rejected; catalog.toml has both base slugs; run scan lists llm-sft gguf run (slug, model path, family gemma, vram, label with run name), skips smoke- and missing file; resolve by LLM_MODEL, by LLAMA_HF_REPO, error otherwise / non-llm slug.
- [ ] implement, green, commit.

### Task 2: llama-server model + backend switch
Files: voicebot/llm/llama_server.py, llamacpp_backend.py, factory.py; tests test_llama_server.py, test_llamacpp_backend.py, test_factory.py.
Consumes: Task 1 Entry/is_file_model. Produces: `LlamaServer(settings, *, model: Entry|None=None, ...)`; `LlamaCppBackend(settings, entry=None, ...)`, `.switchable`, `.switch(entry)` raising LLMError; `make_backend(settings, entry=None)`.
- [ ] tests: command hf entry / file binary (-m path) / file docker (-v dir:/models:ro, -m /models/name); backend server_factory gets model=entry; switch success (close old, start new, label); switch failure restarts previous and raises; double failure raises and next stream raises LLMError; switchable False when autostart false or no entry.
- [ ] implement, green, commit.

### Task 3: ModelManager role llm + session + web wiring
Files: voicebot/models.py, session.py, web.py; tests test_models.py, test_session.py.
Produces: ROLES includes "llm"; `ModelManager(..., llm: str | None = None)`; `switch_llm(slug, backend)`; config has llm, llm_switchable, llm_vram_mb from entry; turn record llm_model.
- [ ] tests: validate llm; switch_llm success/failure (ModelError, current unchanged); session select llm busy refused, not switchable refused, success emits model_status ready + config with llm and model_label; config llm_vram_mb from entry.
- [ ] implement, green, commit.

### Task 4: Web UI picker
Files: web/src/protocol.ts, state.ts, vram.ts, components/SettingsPanel.tsx, StatusBar.tsx; tests SettingsPanel.test.tsx, vram.test.ts.
- [ ] tests: LLM picker lists llm entries, sends select_model llm; disabled with title when llm_switchable false; hidden when config.llm absent; vram counts llm entry.
- [ ] implement, green (vitest + tsc), commit. Docs: README env table LLM_MODEL, .env.example.
