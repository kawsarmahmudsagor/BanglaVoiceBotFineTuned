# Fish Audio S2 Pro Training Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A platform training backend `fish` that LoRA-fine-tunes `fishaudio/s2-pro` (Fish Audio S2 Pro, 4.4B, dual-AR Qwen3) on a Bangla TTS dataset, with prepare (VQ tokens + protos), train (LoRA, Lightning), a minimal eval and a `fish-dir` export (merged model dir + codec.pth + refs/) that the voice agent's engine "fish" serves and lists in the TTS dropdown.

**Architecture:** Same shape as cosyvoice/chatterbox: phases.py dispatches to family module fish.py. Upstream fish-speech is cloned at a pinned commit into backend/workers/backends/fish/.upstream by scripts/setup_venvs.sh (as cosyvoice) and put on sys.path with a .pth. Prepare runs upstream tools/vqgan/extract_vq.py and tools/llama/build_dataset.py as subprocesses (cwd .upstream). Train runs in-process: patches.py applies three monkeypatches to upstream modules, runner.py composes upstream's Hydra config text2semantic_finetune with overrides, instantiates datamodule/model/L.Trainer itself and calls fit, with a platform Lightning callback (callback.py) for status, metrics, stop, NaN guard and platform checkpoints. LoRA merge (merge.py) mirrors upstream tools/llama/merge_lora.py in-process.

**Tech Stack:** Python 3.12, torch 2.8.0+cu128 (sm_120 OK), lightning + hydra-core + loralib as pinned by fish-speech 66b1128, pytest, uv.

**Background:** a manual run on the VM (2026-12-17, /srv/mlops/fish-data/run_s2pro_sonya_lina.sh, config fish_speech/configs/text2semantic_finetune_s2pro_sonya_lina.yaml in /srv/mlops/models/fish-speech) proved the pipeline: extract_vq batch 16 OOMs (4 is fine); LoRA r8/a16 at batch 4 OOMs; batch 2 x accum 2, max_length 4096 uses ~28 GB at 0.22 micro-batch/s **only** with fixes (a) and (b) below; loss 12 -> 2.8 in 135 optimizer steps.

## Decisions (2026-12-17)

- learning_rate and max_steps have defaults (1e-4, 1000); not required.
- Eval = last validation loss only. No synthesis (the user tests by ear in the voice agent).
- Merge runs on CPU in fp32 (VM has 49 GB RAM).
- The backend has its own venv (backend/workers/backends/fish/.venv), not the voice agent's /srv/mlops/models/fish-speech checkout, which stays untouched.
- Voice agent: an entry's options.refs_dir may be a string or a list of dirs; a fish-dir run lists its own export/refs first, then the fish-s2-pro catalog entry's refs_dir (/srv/mlops/refs/long).
- Voice agent: FishServerClient must not serve a different model from a server it finds on the port. It writes logs/tts-fish-server.json {pid, checkpoint, port} when it starts a server; load() reuses a healthy server only when that file names the same checkpoint and the pid is alive; a server it started earlier for another checkpoint (pid from the file) is stopped first; an unknown server on the port -> WorkerError("port N is in use by another fish server; stop it"). close() removes the file.

## Global Constraints

- Pins: BASE_REPO = "fishaudio/s2-pro", BASE_REVISION = <sha of the snapshot on the VM: the VM copy at /srv/mlops/models/fish-speech/checkpoints/s2-pro was fetched with huggingface-cli; resolve the current main sha with the HF API (huggingface_hub.HfApi().model_info("fishaudio/s2-pro").sha) and pin it>, CODE_REPO = "https://github.com/fishaudio/fish-speech", CODE_REVISION = "66b1128c286c28c6b85e902a05dceb43792dd758" (branch s2-sft; main has no training), stored on line 1 of backend/workers/backends/fish/UPSTREAM_COMMIT.
- License: Fish Audio Research License, **non-commercial**. Catalog role: benchmark, license.commercial_ok: false; recipes set base_model_meta: {license: fish-audio-research, commercial_ok: false} (runs are tagged non-commercial; nothing blocks the run).
- Model dir files: config.json (model_type fish_qwen3_omni), model-0000{1,2}-of-00002.safetensors + model.safetensors.index.json, tokenizer files (tokenizer.json, tokenizer_config.json, special_tokens_map.json, chat_template.jinja), codec.pth.
- Methods: lora only (full FT does not fit 32 GB). No epochs (upstream train dataset is an infinite iterable): max_steps decides run length; global_step = optimizer steps.
- Never edit files under .upstream/ or /srv/mlops/models/fish-speech. Upstream fixes are in-process monkeypatches (patches.py), each covered by a CPU test on a fake module.
- Text: fish_text(t) = bn_normalize(t, mode="tts") (same as the voice agent's inference path), whitespace collapsed; TEXT_FN_VERSION = 1.
- Light modules (models.py, phases.py, text.py, code.py, prepare/, overrides.py) import no torch / lightning / hydra / fish_speech at module level.
- uv.lock environments: sys_platform == 'linux' and platform_machine == 'x86_64' only (as cosyvoice); torch/torchaudio from the pytorch-cu128 index.
- Do not touch (uncommitted user edits on the VM): backend/app/routers/models.py, backend/tests/app/test_models_api.py, backend/workers/backends/f5/mlops_backend/tts.py, backend/workers/backends/f5/tests/test_tts.py, frontend/src/app/registry/*, frontend/src/lib/{api,models,models.test}.ts, model-specification/TTS/indicf5-specs.md.
- Backend test command (CPU): bash scripts/test_backend.sh fish (workspace venv, no torch: torch tests skip) and, on the VM after uv sync, PYTHONPATH=backend/workers/backends uv run --project backend/workers/backends/fish pytest backend/workers/backends/fish/tests -m "not heavy" --confcutdir backend/workers/backends/fish -q (called **BT**).
- GPU tests (@pytest.mark.heavy) run only on the VM and only after the user says the GPU is free.
- Commit messages end with Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>. Work on a feature branch; do not push.

## Review Focus

1. The two upstream fixes are really applied: after apply_patches(), fish_speech.models.text2semantic.llama.checkpoint(...) calls torch's checkpoint with use_reentrant=False even when the caller passes True; llama.setup_lora(model, cfg) leaves every requires_grad=False param in bf16 and every loralib module with merge_weights=False (Task 4).
2. Stop, then resume: LoRA checkpoints keep optimizer/scheduler state and the module has strict_loading=False, so trainer.fit(ckpt_path=checkpoints/checkpoint-N/lora.ckpt) continues at step N (Task 4, Task 5).
3. Tokenizer path: overrides set tokenizer.model_path=${pretrained_ckpt_path} (upstream default .../tokenizer.tiktoken is wrong for s2-pro) (Task 5).
4. Merged export loads in the voice agent's server: export/fish-dir/ has config.json, model.pth, tokenizer files, codec.pth, refs/, and no lora key in model.pth (Task 7, Task 10).
5. Fish-dir runs in the voice agent dropdown with engine fish, the run's refs + long refs and server_dir/port/vram_mb from the fish-s2-pro catalog entry, also when the base weights are absent; the server-reuse rule (Task 8).

---

### Task 1: Backend skeleton, pins, capabilities, workspace wiring

**Files:** Create backend/workers/backends/fish/{pyproject.toml, UPSTREAM_COMMIT, README.md, capabilities.json}, mlops_backend/{__init__.py, __main__.py, models.py, phases.py, code.py, fish.py}, tests/{conftest.py, test_capabilities.py, test_code.py}. Modify backend/pyproject.toml ([tool.uv.workspace] exclude += "workers/backends/fish"; also check chatterbox is listed there and add it if missing), scripts/setup_venvs.sh (clone/checkout block and .pth for fish, as for cosyvoice: git clone https://github.com/fishaudio/fish-speech "$up", git fetch origin s2-sft, git checkout $commit; .pth line = $up_abs), .gitignore (backend/workers/backends/fish/.upstream/ unless an existing glob covers it).

**Interfaces:**
- models.MODELS = {"fishaudio/s2-pro": ModelInfo("tts", "fish", False)}; phases._FAMILY_MODULE = {"fish": "fish"}, BACKEND = "fish".
- code.py: BASE_REPO, BASE_REVISION, CODE_REVISION (read from UPSTREAM_COMMIT line 1; a test asserts it equals the literal constant), upstream_dir() -> Path (<backend>/.upstream, env override FISH_SPEECH_DIR; raises FileNotFoundError("fish-speech not found at ...; run scripts/setup_venvs.sh") when fish_speech/ is missing), base_dir() -> Path (snapshot_download(BASE_REPO, revision=BASE_REVISION)), MODEL_FILES (config.json, tokenizer files, codec.pth: the non-weight files copied to final/).
- capabilities.json tasks.tts: methods ["lora"], export_formats ["fish-dir"], serve_formats [], schema: base_model enum ["fishaudio/s2-pro"]; method.type enum ["lora"]; method.lora (additionalProperties false) r int 1..128 default 8, alpha int 1..256 default 16, dropout 0..0.5 default 0.01; hparams properties: learning_rate 1e-6..1e-3 default 1e-4, max_steps int >=1 default 1000, batch_size 1..8 default 2, grad_accum 1..64 default 2, warmup_steps >=0 default 100, save_steps >=1 default 250, keep_checkpoints >=1 default 2, max_length 512..8192 default 4096, seed int, eval object, prepare {max_seconds 1..120 default 30, min_seconds 0..10 default 0.5, max_skip_share 0..1, vq_batch_size 1..16 default 4}; export items enum ["fish-dir"].
- pyproject: name mlops-backend-fish, requires-python >=3.12,<3.13, deps bangla-voice-backend[prepare,audio], torch==2.8.0, torchaudio==2.8.0, huggingface_hub, plus upstream pyproject.toml dependencies at CODE_REVISION copied with their pins minus gradio/server/UI-only packages; [tool.uv] environments Linux x86_64 only; cu128 index for torch/torchaudio; hatchling, packages = ["mlops_backend"]; dev group ["pytest", "jsonschema"].

- [ ] Step 1: Failing tests test_capabilities.py (as chatterbox's): schema valid; enum == registry; methods == ["lora"], export_formats == ["fish-dir"]; hparams key set and defaults above; lora block rejects r: 0 and unknown keys; "epochs" is not a known hparam; phase dispatch for an unknown model fails cleanly; unimplemented phase fails cleanly. test_code.py: CODE_REVISION equals UPSTREAM_COMMIT line 1 and is 40 hex chars; upstream_dir() honours FISH_SPEECH_DIR and raises a clear error for a dir without fish_speech/.
- [ ] Step 2: Run bash scripts/test_backend.sh fish: FAIL.
- [ ] Step 3: Implement. fish.py only re-exports phase handlers as later tasks add them.
- [ ] Step 4: uv lock in backend/workers/backends/fish (must resolve for Linux x86_64), then bash scripts/test_backend.sh fish: PASS.
- [ ] Step 5: Commit feat(fish): backend skeleton, pins, capabilities.

### Task 2: Text normalisation

**Files:** mlops_backend/text.py, tests/test_text.py. TEXT_FN_VERSION = 1; fish_text(text) = bn_normalize(text, mode="tts"), whitespace collapsed, stripped. Tests: same as bn_normalize (digits become words), whitespace collapsed, empty stays empty. Commit feat(fish): text normalisation.

### Task 3: Prepare (lab layout, VQ tokens, protos, refs)

**Files:** mlops_backend/prepare/__init__.py, mlops_backend/prepare/fish.py, tests/test_prepare_fish.py; fish.py (prepare). Follow chatterbox's prepare (ensure_prepared, PrepSpec, skips, max_skip_share, refs via pick_reference) closely.

**Interfaces:**
- fish_spec(cfg) -> PrepSpec(family="fish", version=1, params={base_model, base_revision, code_revision, bn_normalize_version, text_fn_version, min_seconds, max_seconds, codec_config: "modded_dac_vq"}) (vq_batch_size is not in the key).
- write_lab_tree(rows, out_split, probe, link) -> (kept, skipped): per row probe duration -> bounds ("duration X s < min", "> max") -> fish_text -> "empty text" -> audio/<safe speaker>/<sample_id><ext> (hard link, else copy) + .lab (UTF-8, normalised text).
- run_tools(split_dir, *, python, upstream, codec, vq_batch_size, runner=subprocess.run): (1) [python, "tools/vqgan/extract_vq.py", split_dir/"audio", "--num-workers", "1", "--batch-size", vq_batch_size, "--config-name", "modded_dac_vq", "--checkpoint-path", codec]; (2) [python, "tools/llama/build_dataset.py", "--input", split_dir/"audio", "--output", split_dir/"protos", "--text-extension", ".lab", "--num-workers", "16"]; both cwd=upstream, check, output to the run log; non-zero exit -> PrepareError("extract_vq failed (exit N); see logs/stderr.log"). After (1) every kept clip must have a .npy (missing -> skip "no VQ tokens (extract_vq skipped the file)", wav+lab removed before (2)).
- build_fish(...): the ensure_prepared builder; splits train, val; refs/<speaker>.wav|txt at 44.1 kHz via pick_reference (as chatterbox _write_refs, warning under 5 s).
- prepare_fish(rd, cfg, rep) -> int, with a cache-hit check that each split's protos/ has at least one *.protos file.

- [ ] Tests (fake probe/loader; fake runner writing a .npy per audio file and one protos file): lab tree layout, duration/empty-text skips, exact tool argv + cwd + vq batch size (default 4), tool failure -> PrepareError, missing npy -> skip, refs written, empty split raises, spec params, prepare_fish end-to-end with monkeypatched base_dir/runner. Commit feat(fish): prepare (lab tree, VQ tokens, protos, refs).

### Task 4: Upstream patches (in-process, no file edits)

**Files:** mlops_backend/patches.py, tests/test_patches.py.

apply_patches(llama_mod=None, lit_mod=None, lora_mod=None) (idempotent; defaults import fish_speech.models.text2semantic.{llama,lit_module} and loralib):
- (a) llama_mod.checkpoint = wrapper forcing kwargs["use_reentrant"] = False.
- (b) llama_mod.setup_lora = wrapper: orig(model, cfg), then every param with requires_grad False -> p.data = p.data.to(torch.bfloat16); every loralib.LoRALayer -> merge_weights = False.
- (c) lit_mod.TextToSemantic.on_save_checkpoint: keep only lora keys in state_dict (as upstream) but keep optimizer_states and lr_schedulers; TextToSemantic.strict_loading = False.
- unpatched_setup_lora() returns the original (the merge must merge).

- [ ] Tests (importorskip torch; fake modules via types.ModuleType and a tiny loralib-like class): checkpoint forced non-reentrant; setup_lora casts frozen to bf16, keeps LoRA params fp32, disables merge; on_save keeps optimizer state and drops non-lora keys; idempotent. Commit feat(fish): in-process fixes for non-reentrant checkpointing, bf16 frozen weights, resumable LoRA checkpoints.

### Task 5: Train phase (runner, overrides, platform callback)

**Files:** mlops_backend/{overrides,callback,runner,train,files}.py, tests/{test_overrides,test_callback,test_train}.py; fish.py (train).

- overrides.fish_overrides(cfg, *, pretrained, train_protos, val_protos, work) -> list[str] (pure): pretrained_ckpt_path, tokenizer.model_path=${pretrained_ckpt_path}, train_dataset.proto_files, val_dataset.proto_files (or trainer.limit_val_batches=0), max_length, data.batch_size, trainer.accumulate_grad_batches, trainer.max_steps, trainer.val_check_interval (= save_steps x grad_accum, since Lightning counts batches), trainer.devices=1, trainer.strategy=auto, model.optimizer.lr, model.lr_scheduler.lr_lambda.num_warmup_steps (confirm the key upstream), +lora@model.model.lora_config=r_8_alpha_16 then r/lora_alpha/lora_dropout overrides, paths.run_dir=<work>, project=fish, ~callbacks.model_checkpoint, no logger, seed.
- callback.make_platform_callback(rep, stop, total_steps, ckpt_writer, save_steps): lightning.Callback built lazily; on_train_batch_end when global_step advanced: rep.status(train, step, total), metrics train loss (+ base_loss_text, base_loss_vq, top_5_accuracy as text_loss, vq_loss, top5_acc), NaN guard, every save_steps ckpt_writer; on stop flag: ckpt_writer then trainer.should_stop = True; on_validation_end logs val/loss (+ parts) as split val.
- train.write_step_ckpt(rd, cfg, trainer, step): checkpoints/checkpoint-<step>/lora.ckpt via trainer.save_checkpoint, write_init_meta(format="fish-lora", method="lora"), mark_complete, prune_checkpoints(keep_checkpoints).
- train.start_weights(rd, cfg): none -> base_dir(); init format fish-merged -> rd.init_dir; fish-lora -> ValueError("init checkpoint is a LoRA checkpoint; use 'final'"); other -> ValueError.
- runner.fit(overrides, callbacks, ckpt_path, *, compose=None, instantiate=None): apply_patches(); hydra initialize_config_dir(upstream_dir()/"fish_speech"/"configs", version_base="1.3") + compose("text2semantic_finetune", overrides); instantiate data, model, trainer (callbacks, logger=False, enable_checkpointing=False); trainer.fit(model, datamodule, ckpt_path); chdir to upstream_dir() during the call; returns (trainer, model). Register any OmegaConf resolver upstream needs.
- train_fish(rd, cfg, rep) -> int: StopFlag; CUDA check; prepared dir; overrides; resume from latest checkpoint when cfg.resume; runner.fit; stopped -> 143; else merge.write_final from the last step's LoRA weights (save one at the end if needed).
- Env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True set before torch init.

- [ ] Tests: overrides (all keys, tokenizer override, r/alpha from method.lora, no val -> limit_val_batches=0, no epochs); callback status/metrics with a fake trainer; saves every save_steps and on stop; NaN guard; step ckpt layout + prune; start_weights formats; resume passes latest ckpt (fake runner). Heavy (VM only): 20-step run (max_length 1024, save_steps 10) exits 0 with final/.complete and finite val loss; stop after checkpoint-10 then resume to 20. Commit feat(fish): LoRA train phase (Lightning runner, platform callback, step checkpoints).

### Task 6: LoRA merge and final/

**Files:** mlops_backend/merge.py, tests/test_merge.py.
- merged_state(base, lora_ckpt, lora, *, load=None) -> dict: mirrors upstream tools/llama/merge_lora.py: BaseTransformer.from_pretrained(base, load_weights=True, lora_config=LoraConfig(r, lora_alpha, lora_dropout)) with the **unpatched** setup_lora, fp32 on CPU; load lora_ckpt state_dict (unwrap state_dict, strip model. prefix), load_state_dict(strict=False) checking every lora key was consumed; model.eval() (loralib merges); return state dict without lora keys.
- write_final(rd, cfg, base, state, step, lora_ckpt): final/model.pth (torch.save, tmp + replace; bf16 to halve size), MODEL_FILES linked from base, final/lora.ckpt linked, write_init_meta(format="fish-merged"), .complete last.
- [ ] Tests: drops lora keys and requires all consumed (fake load); final layout with .complete last. Commit feat(fish): LoRA merge into a fish-speech checkpoint dir.

### Task 7: Eval (minimal), export fish-dir, unstartable LoRA checkpoints, run names

**Files:** mlops_backend/{eval,export}.py, tests/{test_eval,test_export}.py; fish.py; backend/app/runs_init.py (UNSTARTABLE_FORMATS["fish-lora"] = "is a LoRA checkpoint; use 'final'") + backend/tests/app/test_runs_init.py; backend/app/run_names.py ("Fish S2 Pro") + backend/tests/app/test_run_names.py.
- eval_fish: requires final/.complete; merge_results(rd, {"eval_loss": last val loss from metrics}) (empty if none); no synthesis.
- export fish-dir: export/fish-dir/ = links of final/{config.json, model.pth, tokenizer files, codec.pth} + train refs/; check: config.json and codec.pth exist, model.pth non-empty with no lora keys; dir_artifact(rd, "fish-dir", out, "fish").
- [ ] Tests: eval writes last val loss / handles none; export layout + manifest, refs copied, lora.ckpt not exported, fails on lora keys; runs_init hides and refuses fish-lora; model_part("fishaudio/s2-pro","fish","lora") == "Fish S2 Pro LoRA". Commit feat(fish): minimal eval, fish-dir export; LoRA checkpoints are not init sources.

### Task 8: Voice agent: fish-dir runs in the TTS dropdown; safe server reuse

**Files:** voice-agent/server/voicebot/bn/runs.py, voicebot/bn/tts_worker.py (_dir_refs accepts a list), voicebot/bn/fish_tts.py, tests test_bn_runs.py, test_fish_tts.py (and the tts_worker ref tests).
- runs.py: FISH_FORMAT = "fish-dir"; _run_entry maps a tts run with a fish-dir export to Entry(engine="fish", family="fish", device="cuda", model=<export dir>, label like other runs, options {dataset, run, run_name, refs_dir: [<export>/refs]}).
- load_entries: read the raw catalog once; fish_base = first engine == "fish" entry (before the missing-weights filter); each fish run entry gets server_dir/port/compile from fish_base.options, vram_mb = fish_base.vram_mb, and refs_dir = run refs + fish_base refs_dir.
- tts_worker: refs_dir may be str or list; dirs listed in order, missing dirs skipped.
- fish_tts: the server-reuse rule from Decisions (state file logs/tts-fish-server.json).
- [ ] Tests: scan lists fish-dir runs; run inherits server options and long refs even without base weights; make_fish_stream uses the export dir for --llama-checkpoint-path and export/codec.pth; refs list order; reuse only when the state file matches; stale own server for another checkpoint is stopped; unknown server on the port -> WorkerError; close removes the state file. Run the whole voice-agent server suite. Commit feat(voice-agent): platform fish-dir runs as Fish S2 Pro TTS entries; safe fish server reuse.

### Task 9: Catalog, check, smoke script, docs

**Files:** catalog/tts/fish-s2-pro.yaml, mlops_backend/check.py, model-specification/TTS/fish-s2-specs.md, recipes/training-28-fish-s2-tts-sonya-lina-lora.yaml (example: Sonya + Lina dataset as the user uses), backend/tests/core/test_repo_catalog.py (IN_SCOPE), scripts/smoke_backends.sh (fish runnable by name, not in the default list), docs/superpowers/specs/2026-11-23-training-backends-design.md (short pointer section), backend/workers/backends/fish/README.md.
- Catalog: id fish-s2-pro, task tts, name Fish Audio S2 Pro, hf_repo fishaudio/s2-pro, params 4.4B, role benchmark, license fish-audio-research commercial_ok false (non-commercial research license: benchmark only), runtime fish-speech streaming, finetune methods [lora], pitfalls (RL-trained model may degrade; LoRA learns style more than timbre, keep a reference clip; ~28 GB at batch 2 x accum 2, max_length 4096; extract_vq batch > 4 can OOM), recipe_template {backend: fish, method: {type: lora}, hparams: {learning_rate: 1.0e-4, max_steps: 1000}, export: [fish-dir]}, verified 2026-12-17. Follow the schema the catalog tests enforce.
- check.py: torch/CUDA/capability; upstream commit matches CODE_REVISION; imports lightning hydra omegaconf loralib transformers and the fish modules; apply_patches() succeeds.
- README: what it does, install, tests, license (benchmark only), Fish's warnings, memory numbers, the three in-process fixes and why.
- [ ] Run catalog tests and the whole backend suite. Commit docs(fish): catalog entry (benchmark), install check, smoke script, specs.

### Task 10: VM verification (GPU, only when the user says it is free)

- [ ] git pull; bash scripts/setup_venvs.sh; uv run python -m mlops_backend.check in the fish backend.
- [ ] BT plus heavy tests (20-step train, stop/resume).
- [ ] bash scripts/smoke_backends.sh fish.
- [ ] Real run from the recipe; record VRAM peak, step rate, prepare time in fish-s2-specs.md.
- [ ] Restart the voice agent; the run appears in the TTS dropdown; it starts the server with the export dir and speaks with the run's reference clip.
