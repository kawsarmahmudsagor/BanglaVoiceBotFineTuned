# Chatterbox Built-in Voices Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A fine-tuned Chatterbox run ships one voice per speaker. The voice agent offers those voices in a
**Voice** dropdown, so no reference clip is picked at runtime.

**Architecture:**
- Chatterbox chooses a voice through `Conditionals`: a voice-encoder embedding, prompt speech tokens and an S3Gen
  reference.
- At export, each speaker's reference clip in `refs/` is turned into `voices/<speaker>.pt` with
  `prepare_conditionals` and `Conditionals.save`.
- The playground worker loads a `.pt` voice with `Conditionals.load`.
- The registry marks these voices as model voices.
- The voice agent lists them first, and its UI shows them as **Voice**.

**Spec:** approved in chat on 2026-12-08 (no spec file). The user wants to move away from reference clips; built-in
voices are the closest the model allows, because neither F5 nor Chatterbox has a speaker-id table.

## Global Constraints

- The voice file is `<export>/voices/<speaker stem>.pt`, where the stem is the refs wav stem, e.g.
  `Farhan(premium)`.
- Exaggeration is 0.5 (the worker's `EXAGGERATION`).
- A model voice is offered only for the run that owns it, never for another model.
- Behaviour without a `voices/` folder is unchanged everywhere.

## Review Focus

- An export with no `refs/`, or a refs wav that `prepare_conditionals` cannot read: the export still succeeds and
  that voice is skipped with a warning.
- `TTS_REF=Sonya` when both `voices/Sonya.pt` and `refs/Sonya.wav` exist: the model voice is chosen.
- An F5 run: no model voices, so its UI is unchanged.
- The worker switches from a model voice to a clip and back: the conditionals are right each time.

---

### Task 1: Export writes voices (backend chatterbox)

**Files:** `backend/workers/backends/chatterbox/mlops_backend/voices.py` (new); `export.py`; `tests/test_voices.py`
(new). The tests run on the VM, in the chatterbox venv.

**Interfaces:**
- `write_voices(model, out: Path, exaggeration=0.5) -> list[str]`: for each `out/refs/*.wav`, sorted, it calls
  `model.prepare_conditionals(str(wav), exaggeration=…)` and then `model.conds.save(out/"voices"/f"{stem}.pt")`, and
  returns the stems. A wav that raises is skipped with a warning printed.
- `main(argv)`: `python -m mlops_backend.voices <export_dir> [--device cpu]` loads
  `import_kit().ChatterboxTTS.from_local(dir, device)`, then calls `write_voices`.
- `export._default_loader(out)` loads the model on the CPU, then calls `write_voices(model, out)`.

- [ ] Tests (fake model): a voice is written per wav with the right exaggeration; a failing wav is skipped and the
  others are still written; no `refs/` gives `[]` and no `voices/` folder. FAIL, then implement, then PASS on the
  chatterbox suite.

### Task 2: Playground registry and worker

**Files:** `tts-playground/registry.py` (`Ref.model_voice: bool = False`; `_clips(own=True)` puts
`<ckpt>/voices/*.pt` first, labelled `Model voice · <stem>`, `text=""`); `tts-playground/worker_chatterbox.py` (a
`ref_wav` ending in `.pt` loads `Conditionals.load(path, map_location=device)`, cached by path, and sets
`model.conds`); tests in `tests/test_registry.py` and `tests/test_worker_chatterbox.py`.

- [ ] Tests:
  - An own entry with `voices/Sonya.pt` lists `Model voice · Sonya` first, with `model_voice=True`.
  - A base model listing other runs never shows their `.pt` voices.
  - The worker, with a fake class that has `Conditionals.load`, uses the loaded conds for a `.pt` and does not call
    `prepare_conditionals`.
  - Switching back to a wav calls `prepare_conditionals`.
- [ ] FAIL, then implement, then PASS on the playground suite.

### Task 3: Voice agent server and UI

**Files:** `voice-agent/server/voicebot/bn/tts_worker.py` (`list_refs` adds `"kind": "model" | "clip"`);
`voice-agent/web/src/protocol.ts` (`TtsRef.kind?`); `voice-agent/web/src/components/SettingsPanel.tsx` (if any ref
has kind `model`: a **Voice** field with id `tts-voice` lists only the model voices and sends `onChange({tts_ref})`,
and the Reference voice field is hidden; the general Voice select is hidden when `config.voices` is `["default"]`);
tests in `test_bn_tts.py` and `SettingsPanel.test.tsx`.

- [ ] Tests:
  - `list_refs` gives `kind`.
  - `startup_refs` with `TTS_REF=Sonya` picks the `.pt`.
  - The panel shows Voice with the model voices and no Reference voice.
  - An F5 model with clip refs only still shows Reference voice.
- [ ] FAIL, then implement, then PASS on both suites.

### Task 4: VM check

- [ ] Merge, push and pull on the VM (stash and pop).
- [ ] Run `python -m mlops_backend.voices` on the existing Chatterbox export
  `/srv/mlops/runs/r-a06953c5/export/chatterbox-dir` (the Farhan LoRA run).
- [ ] Check that the voice agent's `/api/tts/refs` for that run lists `Model voice · …`.
