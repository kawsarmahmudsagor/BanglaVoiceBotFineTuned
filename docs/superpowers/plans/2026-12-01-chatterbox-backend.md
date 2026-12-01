# Chatterbox Bangla Training Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn `backend/workers/backends/chatterbox/` into a platform training backend that fine-tunes `BosonLab/chatterbox-bangla`'s T3 (methods `full` and `lora`), with prepare, train, eval (with baseline) and a `chatterbox-dir` export the TTS playground plays.

**Architecture:** Same shape as the `cosyvoice` backend: `phases.py` dispatches to a family module whose `prepare` builds cached per-clip `.pt` tensors with the pinned BosonLab model code; `train.py` trains only T3 with HF `Trainer` + the platform's `MetaContractCallback`; `eval.py` uses `run_tts_eval` / `baseline_metrics`; `export.py` uses `export_all`. LoRA (peft) lives in `lora.py`.

**Tech Stack:** Python 3.12, torch 2.7.1+cu128, transformers 4.46.3, peft, BosonLab Space code `c684caa`, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-01-chatterbox-backend-design.md` (model facts: `model-specification/TTS/chatterbox-specs.md`)

## Global Constraints

- Pins: `BASE_REPO = "BosonLab/chatterbox-bangla"`, `BASE_REVISION = "025a56f71bef7fddc9ee878c9e9557d2ca559499"`, `CODE_SPACE = "BosonLab/chatterbox-bangla"` (repo_type space), `CODE_REVISION = "c684caa312ca154ecbfdf8262e97b1a8ae21e2d9"`.
- Model files: `t3_cfg.safetensors`, `s3gen.safetensors`, `ve.safetensors`, `tokenizer.json` (`conds.pt` never exported).
- T3 is built with `T3Config.english_only()` (2,530 text tokens). SOT 255, EOT 0, speech stop 6562. A saved T3 state dict never has a `t3.` key prefix.
- `uv.lock` must resolve for `sys_platform == 'linux' and platform_machine == 'x86_64'` and `sys_platform == 'win32'` (keep both `environments`). No Windows-only paths or commands in backend code.
- Light modules (`models.py`, `phases.py`, `text.py`, `prepare/`, `code.py` top level) import no torch / transformers / peft / kit code at module level.
- Prepare: 16 kHz mono, clips 1–30 s, prompt = first 3 s, `max_text_tokens` default 254 (max 2046).
- Training: bf16, gradient checkpointing with `gradient_checkpointing_kwargs={"use_reentrant": False}` (needed for LoRA with frozen inputs), `report_to=[]`, `emotion_adv` 0.5, `cond_dropout` default 0.2.
- LoRA defaults: `r 32`, `alpha 64`, `dropout 0.05`, `target_modules [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, spkr_enc]`, `modules_to_save []`.
- Generation (eval + playground): `exaggeration 0.5`, `cfg_weight 0.5`, `temperature 0.8`, seed 0 per sentence.
- Init formats: `chatterbox-t3` (startable), `chatterbox-lora-adapter` (unstartable: "is a LoRA adapter checkpoint; use 'final'").
- **Backend test command (CPU, PC or VM):** `PYTHONPATH=backend/workers/backends uv run --project backend/workers/backends/chatterbox pytest backend/workers/backends/chatterbox/tests -m "not heavy" --confcutdir backend/workers/backends/chatterbox -q` (called **BT** below). It runs in the chatterbox venv, which has torch, so tests guarded by `pytest.importorskip("torch")` really run; `scripts/test_backend.sh chatterbox` (backend workspace venv, no torch) must also pass, with those tests skipped.
- GPU tests (`@pytest.mark.heavy`) run only on the VM and only after the user says the GPU is free.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do not commit `.env` files.

## Review Focus

1. **Long clips vs the 254-token text cap**: a 20 s YouTube clip (~350 Bangla code points) must be skipped with reason `text is N tokens > max_text_tokens 254`, and `hparams.prepare.max_text_tokens: 600` must keep it — Task 3 test `test_long_text_skipped_unless_cap_raised`.
2. **Mixed Bangla + English text** (the card's own examples: "… অত্যন্ত fast."): Latin letters are in the vocab and must not be flagged OOV — Task 2 test `test_latin_words_are_in_vocab`.
3. **Stop, then resume a LoRA run**: the peft wrapper must exist before `trainer.train(resume_from_checkpoint=…)` loads the checkpoint — Task 5 test `test_lora_wrapper_built_before_resume`.
4. **Warm start from a LoRA run**: `init_from: {run: r-x, checkpoint: final}` works (merged plain T3); an intermediate LoRA checkpoint is refused — Task 7 tests `test_lora_checkpoint_unstartable` and Task 5 `test_init_from_final_of_lora_run_loads_plain_t3`.
5. **Short reference clip**: when the speaker's picked reference is shorter than 5 s (kit says references must be over 5 s), prepare logs a warning naming the clip — Task 3 test `test_short_reference_warns`.

---

### Task 1: Backend skeleton, pins and capabilities

**Files:**
- Create: `backend/workers/backends/chatterbox/capabilities.json`, `mlops_backend/__init__.py`, `mlops_backend/__main__.py` (as cosyvoice), `mlops_backend/models.py`, `mlops_backend/phases.py` (copy of cosyvoice's with `BACKEND = "chatterbox"`, `_FAMILY_MODULE = {"chatterbox": "chatterbox"}`), `mlops_backend/code.py`, `mlops_backend/chatterbox.py` (family module; this task only re-exports, see Interfaces), `tests/conftest.py` (`pytest_plugins = ["conftest_shared"]`), `tests/test_capabilities.py`
- Modify: `backend/workers/backends/chatterbox/pyproject.toml`, `uv.lock`, `README.md`

**Interfaces:**
- Produces: `models.MODELS: dict[str, ModelInfo(task, family, gated)]` = `{"BosonLab/chatterbox-bangla": ModelInfo("tts", "chatterbox", False)}`.
- Produces: `code.py`: constants above; `code_dir() -> Path` (snapshot_download of `chatterbox-finetuning/src/**/*.py` at `CODE_REVISION`, returns `<snapshot>/chatterbox-finetuning`); `import_kit() -> types.SimpleNamespace(ChatterboxTTS, T3, T3Config, T3Cond, punc_norm, S3_SR)` (adds `code_dir()` to `sys.path` once); `base_dir() -> Path` (snapshot_download of `BASE_REPO` at `BASE_REVISION`, model files only).

- [ ] **Step 1: Write failing tests** in `tests/test_capabilities.py`, modelled on cosyvoice's:
  - `test_capabilities_schema_valid` (Draft 2020-12).
  - `test_base_model_enum_matches_registry`: enum == `["BosonLab/chatterbox-bangla"]`, family `chatterbox`, not gated.
  - `test_methods_exports_and_hparams`: `methods == ["full", "lora"]`, `export_formats == ["chatterbox-dir"]`; hparams keys == `{learning_rate, epochs, max_steps, batch_size, grad_accum, warmup_steps, cond_dropout, save_steps, keep_checkpoints, seed, eval, prepare}`; defaults `batch_size 16`, `grad_accum 2`, `warmup_steps 0`, `cond_dropout 0.2`, `save_steps 500`, `keep_checkpoints 2`; bounds `learning_rate 1e-6..1e-3`, `batch_size 1..32`, `grad_accum 1..64`, `cond_dropout 0..0.5`.
  - `test_lora_block_schema`: a `method` of `{"type": "lora", "lora": {"r": 32, "alpha": 64, "dropout": 0.05, "target_modules": ["q_proj"], "modules_to_save": []}}` validates; `r: 0`, `dropout: 0.9`, `target_modules: []` and an unknown key `{"rank": 8}` each fail (`additionalProperties: false`, `r` 1..256, `alpha` 1..512, `dropout` 0..0.5, `target_modules` minItems 1).
  - `test_prepare_block_schema`: `hparams.prepare.max_text_tokens` integer 1..2046, `max_skip_share` 0..1.
  - `test_phase_dispatch_unknown_model_fails` and `test_phase_not_implemented_is_clean` as cosyvoice's.
  - `test_pins_match_playground_worker`: parse `tts-playground/worker_chatterbox.py` text with a regex and assert its `BASE_REPO`, `BASE_REVISION`, `CODE_SPACE`, `CODE_REVISION` equal `code.py`'s.
- [ ] **Step 2: Run** `bash scripts/test_backend.sh chatterbox` — Expected: FAIL (no capabilities.json / modules).
- [ ] **Step 3: Implement** the files listed. `pyproject.toml`: rename project `mlops-backend-chatterbox`, add `"bangla-voice-backend[prepare,audio]"` (editable path source `../../..`, as f5) and `"peft"` pinned to the newest release whose metadata accepts `transformers==4.46.3` (check with `uv lock`), add hatchling build + `packages = ["mlops_backend"]`, dev group `["pytest", "jsonschema"]`, keep all existing pins and both `environments`. Remove `package = false`. Update README: it is now a training backend (install: `cd backend/workers/backends/chatterbox && uv sync` on the VM; playground still uses the same venv).
- [ ] **Step 4: Run** `cd backend/workers/backends/chatterbox && uv lock` then `bash scripts/test_backend.sh chatterbox` — Expected: PASS. Check `uv.lock` still has linux x86_64 wheels for torch (`rg "manylinux" uv.lock | head`).
- [ ] **Step 5: Commit** `feat(chatterbox): training backend skeleton, pins and capabilities`.

### Task 2: Text normalisation and vocab check

**Files:**
- Create: `mlops_backend/text.py`, `tests/test_text.py`

**Interfaces:**
- Produces: `TEXT_FN_VERSION: int = 1`; `chatterbox_text(text: str) -> str` = `bn_normalize(text, mode="tts")` with `৳` → ` টাকা` (spaces collapsed, stripped); `vocab_chars(tokenizer_json: Path) -> frozenset[str]` (keys of `model.vocab`); `oov_chars(text: str, vocab: frozenset[str]) -> list[str]` (sorted unique characters of `text` that are not vocab keys; space is never OOV because the kit encodes it as `[SPACE]`).

- [ ] **Step 1: Write failing tests** (tests use a small vocab fixture: the real `tokenizer.json` keys are not needed; build a `frozenset` of the characters each test needs):
  - `test_taka_sign_written_out`: `chatterbox_text("৫০ ৳")` contains `"টাকা"` and no `"৳"`.
  - `test_same_as_bn_normalize_otherwise`: for `"আমি  ভাত খাই।"` equals `bn_normalize(..., mode="tts")`.
  - `test_oov_reports_sorted_unique`: vocab `{"আ","ম","ি"}`, text `"আমি ৳৳ x"` → `["x", "৳"]` (sorted, space ignored).
  - `test_latin_words_are_in_vocab` (Review Focus 2): with the vocab loaded from a 30-line excerpt fixture of the real tokenizer (`tests/data/tokenizer_excerpt.json`, keys: Latin a–z A–Z, digits, `. , ? ! -`, `।`, the Bangla letters of the sample sentence), `oov_chars(chatterbox_text("রান করার গতি ছিল অত্যন্ত fast."), vocab) == []`.
- [ ] **Step 2: Run** BT — FAIL.
- [ ] **Step 3: Implement** `text.py`.
- [ ] **Step 4: Run** BT and `bash scripts/test_backend.sh chatterbox` — PASS.
- [ ] **Step 5: Commit** `feat(chatterbox): text normalisation and vocab check`.

### Task 3: Prepare converter (family `chatterbox`)

**Files:**
- Create: `mlops_backend/prepare/__init__.py`, `mlops_backend/prepare/chatterbox.py`, `tests/test_prepare_chatterbox.py`
- Modify: `mlops_backend/chatterbox.py` (add `prepare_chatterbox`, `prepare = prepare_chatterbox`)

**Interfaces:**
- Consumes: Task 2 `chatterbox_text`, `oov_chars`, `vocab_chars`, `TEXT_FN_VERSION`; Task 1 `code.base_dir`, `code.import_kit`; platform `ensure_prepared`, `BuildResult`, `Skip`, `PrepSpec`, `empty_split_error`, `probed_rows`, `progress_ticker`, `pick_reference`, `write_prepared_refs`, `max_skip_share`.
- Produces: `SAMPLE_RATE = 16000`, `MIN_SECONDS = 1.0`, `MAX_SECONDS = 30`, `PROMPT_SECONDS = 3.0`, `DEFAULT_MAX_TEXT_TOKENS = 254`, `REF_MIN_SECONDS = 5.0`; `chatterbox_spec(max_text_tokens: int) -> PrepSpec` (family `"chatterbox"`, version 1, params `{base_model, base_revision, code_revision, bn_normalize_version, text_fn_version, sample_rate, max_seconds, prompt_seconds, max_text_tokens}`); `Extractor = Callable[[np.ndarray, str], dict]` taking 16 kHz audio and normalized text, returning `{"speech_tokens", "speaker_emb", "prompt_tokens", "text_tokens"}` tensors; `make_extractor(model_dir: Path) -> Extractor` (real one: kit VE + `s3gen.tokenizer` + `punc_norm` + `tokenizer.text_to_tokens`, exactly as the kit's `preprocess_ljspeech`: stop token appended, prompt zero-padded to 3 s); `build_chatterbox(vocab, max_text_tokens, model_dir=None, rep=None, probe=None, extractor=None, loader=None) -> Callable[[dict[str, list[dict]], Path], BuildResult]`. Output layout: `<out>/<split>/<sample_id>.pt`, `<out>/<split>/index.json` (list of `{sample_id, speaker, text, duration}`), `<out>/refs/<speaker>.wav` (24 kHz) + `.txt`.

- [ ] **Step 1: Write failing tests** with `tiny_tts_ds`, a fake probe/loader and a fake extractor returning small tensors (`torch` via `pytest.importorskip("torch")` only in tests that save `.pt`):
  - `test_writes_pt_index_and_refs`: 4 rows → `train/*.pt` with the four keys, `index.json`, `refs/a.wav|txt`, `refs/b.wav|txt`; `BuildResult.counts`.
  - `test_duration_bounds_skip`: 0.5 s → reason `"duration 0.5 s < 1.0 s"`; 31 s → `"duration 31.0 s > 30 s"`.
  - `test_oov_text_skipped`: text with a character outside the vocab → reason `"characters not in the Chatterbox vocab: <chars>"`.
  - `test_long_text_skipped_unless_cap_raised` (Review Focus 1): extractor returns 350 text tokens → skipped with `"text is 350 tokens > max_text_tokens 254"` at cap 254; kept at cap 600.
  - `test_empty_text_and_undecodable_audio_skipped` (reasons `"empty text"`, `"undecodable audio: <Exc>"`).
  - `test_empty_split_raises` (`PrepareError` via `empty_split_error`).
  - `test_short_reference_warns` (Review Focus 5): all clips 2 s → `rep`-or-stderr message `"reference clip for speaker a is 2.0 s (< 5 s)"`.
  - `test_spec_params`: spec family/version and every param key, `max_text_tokens` from `hparams.prepare.max_text_tokens` (default 254).
  - `test_prepare_chatterbox_writes_prepared_refs` with `run_dir("tts", "BosonLab/chatterbox-bangla")` and monkeypatched `base_dir`/`make_extractor`/`vocab_chars`.
- [ ] **Step 2: Run** BT — FAIL.
- [ ] **Step 3: Implement.** Order per clip: probe duration → bounds → `chatterbox_text` → empty → OOV → load 16 kHz → extractor → text-token cap → `torch.save`. Text-token cap is checked on the extractor's `text_tokens` length (the real token count after `punc_norm`). `prepare_chatterbox` mirrors `prepare_f5` (roles train with splits `["train", "val"]`, eval with all), plus a cache-hit check that the first and last `index.json` entries' `.pt` files exist.
- [ ] **Step 4: Run** BT and `bash scripts/test_backend.sh chatterbox` — PASS.
- [ ] **Step 5: Commit** `feat(chatterbox): prepare converter (per-clip tensors, refs)`.

### Task 4: LoRA helpers

**Files:**
- Create: `mlops_backend/lora.py`, `tests/test_lora.py` (`pytest.importorskip("torch")`, `pytest.importorskip("peft")`; run in the chatterbox venv, see Step 2)

**Interfaces:**
- Produces: `LORA_DEFAULTS: dict` (Global Constraints values); `lora_settings(method: dict) -> dict` (defaults overlaid with `method.get("lora")`); `module_names(model: nn.Module) -> list[str]` (sorted names of `nn.Linear` / `nn.Embedding` submodules); `check_names(model, settings) -> None` (raises `ValueError("LoRA <field> <name> matches no T3 module; valid names: ...")` when a name matches no module by peft's suffix rule: exact name or `name.endswith("." + x)`); `apply_lora(t3, settings) -> nn.Module` (`check_names`, then `peft.get_peft_model(t3, LoraConfig(r, lora_alpha=alpha, lora_dropout=dropout, target_modules, modules_to_save or None))`); `merged_state(peft_t3, base_keys: set[str]) -> dict[str, Tensor]` (`merge_and_unload().state_dict()`, raises `ValueError` naming up to 5 extra/missing keys when keys differ).

- [ ] **Step 1: Write failing tests** on a tiny stand-in module (`Tiny`: `tfmr.layers[0].self_attn.q_proj` Linear, `cond_enc.spkr_enc` Linear, `text_emb` Embedding):
  - `test_defaults_and_override`: `lora_settings({"type": "lora", "lora": {"r": 8}})["r"] == 8`, other keys default.
  - `test_typo_rejected_with_valid_names`: `target_modules: ["q_prj"]` → `ValueError` whose message contains `"q_prj"` and `"q_proj"`.
  - `test_suffix_match_like_peft`: `"spkr_enc"` accepted.
  - `test_only_adapters_train`: after `apply_lora`, trainable params are only `lora_` ones.
  - `test_merge_returns_base_keys`: merged keys == `Tiny().state_dict().keys()`, no key starts with `"t3."` or contains `"lora_"`.
- [ ] **Step 2: Run** BT — FAIL.
- [ ] **Step 3: Implement** `lora.py` (peft/torch imported inside functions).
- [ ] **Step 4: Run** BT — PASS.
- [ ] **Step 5: Commit** `feat(chatterbox): LoRA config, name check and merge`.

### Task 5: Train phase

**Files:**
- Create: `mlops_backend/train.py`, `mlops_backend/files.py` (`link_or_copy(src, dst)`: hard link, else copy; follows symlinks), `tests/test_train.py`
- Modify: `mlops_backend/chatterbox.py` (`from .train import train_chatterbox as train`)

**Interfaces:**
- Consumes: Task 1 `import_kit`, `base_dir`; Task 3 output layout; Task 4 `lora_settings`, `apply_lora`, `merged_state`; platform `MetaContractCallback`, `StopFlag`, `NanGuard`, `Reporter`, `trainer_args`, `total_steps`, `stopped_early`, `cap_val`, `latest_checkpoint`, `init_source`, `write_init_meta`, `mark_complete`, `prepared_dir` (own helper as cosyvoice's).
- Produces: `BACKEND = "chatterbox"`, `CKPT_FORMAT = "chatterbox-t3"`, `LORA_FORMAT = "chatterbox-lora-adapter"`, `MODEL_FILES = ("s3gen.safetensors", "ve.safetensors", "tokenizer.json")`; `PtDataset(split_dir: Path, cond_dropout: float, seed: int)` (`__len__`, `__getitem__` → dict of tensors with SOT/EOT added, dropout zeroing `speaker_emb` and setting `prompt_tokens = zeros(1)`); `collate(batch) -> dict` (the kit's `data_collator_standart` keys: `text_tokens, text_token_lens, speech_tokens, speech_token_lens, speaker_emb, prompt_tokens`); `T3Loss(nn.Module)` wrapping T3 with `forward(**batch) -> (loss, None)` = the kit's `ChatterboxTrainerWrapper.forward` math (emotion 0.5, prompt-length mask, padding mask, text CE + speech CE), `gradient_checkpointing_enable(gradient_checkpointing_kwargs=None)` delegating to `t3.tfmr`; `load_t3(path: Path) -> T3` (state dict without `t3.` prefix, strict); `start_weights(rd, cfg) -> Path` (init dir's `t3_cfg.safetensors` when `init_from`, else base's; raises `ValueError` for a format other than `chatterbox-t3`); `write_final(rd, cfg, t3_state: dict, step: int, adapter_dir: Path | None) -> Path`; `train_chatterbox(rd, cfg, rep) -> int`; `prepared_dir(rd, role: str = "train") -> Path` (the `prepared_refs.json` entry's path, as cosyvoice's; also used by Tasks 6 and 7).

- [ ] **Step 1: Write failing tests** (`importorskip("torch")`; a `FakeT3` whose `forward(t3_cond, text_tokens, text_token_lens, speech_tokens, speech_token_lens, training)` returns an object with given `text_logits` / `speech_logits`):
  - `test_loss_masks_prompt_and_padding`: batch of 2, prompt length 2, speech lens (5, 3): logits that are perfect on unmasked positions and wrong on masked ones give loss ≈ 0; flipping one unmasked position raises it.
  - `test_text_and_speech_losses_add`.
  - `test_cond_dropout_zero_and_one`: dropout 1.0 → every item has zero `speaker_emb` and `prompt_tokens == tensor([0])`; 0.0 → untouched.
  - `test_collate_pads_and_lengths`.
  - `test_trainer_args_overrides`: `save_steps` from hparams (not `total//10`), `eval_steps == save_steps`, `gradient_checkpointing=True`, `gradient_checkpointing_kwargs == {"use_reentrant": False}`, `optim == "adamw_torch"`, `warmup_steps` default 0, `batch_size`/`grad_accum` defaults 16/2.
  - `test_write_final_layout`: `final/` holds `t3_cfg.safetensors` (keys without `t3.`), the three `MODEL_FILES` (linked from a fake base dir), `init_meta.json` format `chatterbox-t3`, `.complete` written last; with `adapter_dir` also `final/adapter/`.
  - `test_checkpoint_meta_format_by_method`: the `write_meta` callback writes `chatterbox-t3` for full and `chatterbox-lora-adapter` for LoRA.
  - `test_init_from_final_of_lora_run_loads_plain_t3` (Review Focus 4): an init dir whose `init_meta` format is `chatterbox-t3` → `start_weights` returns its `t3_cfg.safetensors`; format `chatterbox-lora-adapter` → `ValueError`.
  - `test_lora_wrapper_built_before_resume` (Review Focus 3): with `cfg.resume=True` and a fake Trainer recording call order, `apply_lora` runs before `train(resume_from_checkpoint=<latest>)`.
  - `@pytest.mark.heavy test_train_20_steps_full_and_lora`: `run_dir` tts dataset prepared for real, `max_steps 20`, `save_steps 10`, both methods: exit 0, `final/.complete`, val loss metric logged.
- [ ] **Step 2: Run** BT — FAIL.
- [ ] **Step 3: Implement.** `train_chatterbox`: StopFlag().install(); load T3 from `start_weights` on CUDA; `use_cache=False`; full → all params trainable; lora → `apply_lora`; datasets from `prepared_dir(rd,"train")/"train"` and `cap_val` of `/"val"` (dropout 0 for val); `Trainer(model=T3Loss(t3), args=TrainingArguments(**args), train_dataset, eval_dataset, data_collator=collate, callbacks=[MetaContractCallback(rep, stop, NanGuard(), total, write_meta)])`; `trainer.train(resume_from_checkpoint=latest if cfg.resume else None)`; `stopped_early` → 143; final state: full → `t3.state_dict()`, lora → `merged_state(peft_t3, base_keys)` + save adapter (`peft_t3.save_pretrained(tmp)`); `write_final`. Save with `safetensors.torch.save_file`.
- [ ] **Step 4: Run** BT — PASS.
- [ ] **Step 5: Commit** `feat(chatterbox): train phase (full and LoRA, val loss, final T3)`.

### Task 6: Eval phase

**Files:**
- Create: `mlops_backend/eval.py`, `tests/test_eval.py`
- Modify: `mlops_backend/chatterbox.py` (`from .eval import eval_chatterbox as eval`)

**Interfaces:**
- Consumes: Task 5 `PtDataset`, `collate`, `T3Loss`, `load_t3`; Task 2 `chatterbox_text`; Task 1 `import_kit`, `base_dir`; platform `run_tts_eval`, `baseline_metrics`, `merge_results`, `eval_rows`, `eval_ds`, `eval_opts`, `free_gpu`.
- Produces: `EVAL_CAP = 20`; `GEN = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8}`; `split_sentences(text: str) -> list[str]` (on `।`, `?`, `!`, keeping the mark); `eval_loss(model_dir: Path, split_dirs: list[Path]) -> float`; `make_synthesizer(tts, refs: Path) -> Callable[[str, dict], tuple[np.ndarray, int]]` (picks `refs/<speaker>.wav`, else the first ref; `prepare_conditionals` once per ref; per sentence seed 0 + `generate(chatterbox_text(s), **GEN)`; joins sentences with 0.2 s silence; returns `(audio, tts.sr)`); `chatterbox_baseline_key(cfg, max_samples) -> dict` (`{"backend": "chatterbox", "base_revision", "code_revision", "gen": GEN, "max_samples"}`); `eval_chatterbox(rd, cfg, rep) -> int`.

- [ ] **Step 1: Write failing tests** (fake TTS class recording calls):
  - `test_split_sentences_on_danda`.
  - `test_synthesizer_uses_speaker_ref_once_and_gen_settings`: two sentences of speaker `a` → one `prepare_conditionals(refs/a.wav, exaggeration=0.5)`, two `generate` calls with `GEN`, text passed through `chatterbox_text`.
  - `test_unknown_speaker_falls_back_to_first_ref`.
  - `test_baseline_key_fields`.
  - `@pytest.mark.heavy test_eval_writes_audio_and_base_metrics` (after the Task 5 heavy run).
- [ ] **Step 2: Run** BT — FAIL.
- [ ] **Step 3: Implement.** `eval_chatterbox` follows `eval_cosyvoice`: tuned = `{"eval_loss": eval_loss(final, ...)}` + `run_tts_eval(..., max_samples=cap)` with `ChatterboxTTS.from_local(final)`; baseline via `baseline_metrics` computing the same on `base_dir()`; `merge_results`. Free the GPU between models.
- [ ] **Step 4: Run** BT — PASS.
- [ ] **Step 5: Commit** `feat(chatterbox): eval phase with cached baseline`.

### Task 7: Export phase and unstartable LoRA checkpoints

**Files:**
- Create: `mlops_backend/export.py`, `tests/test_export.py`
- Modify: `mlops_backend/chatterbox.py` (`from .export import export_chatterbox as export`), `backend/app/runs_init.py:19` (`UNSTARTABLE_FORMATS`), `backend/tests/app/test_runs_init.py`, `tts-playground/tests/test_registry.py`

**Interfaces:**
- Consumes: Task 5 `write_final` layout, `CKPT_FORMAT`; platform `export_all`, `dir_artifact`.
- Produces: `SERVE_WITH = "chatterbox"`; `check_keys(t3_path: Path, base_t3_path: Path) -> None` (raises naming extra/missing keys); `chatterbox_exporters(rd, cfg, loader=None) -> dict` with `"chatterbox-dir"` writing `export/chatterbox/` = model files of `final/` + train `refs/`, then `loader(out)` (default `import_kit().ChatterboxTTS.from_local(out, device="cpu")`); `export_chatterbox(rd, cfg, rep) -> int`.

- [ ] **Step 1: Write failing tests:**
  - `test_export_layout_and_manifest`: fake `final/` + refs → `export/chatterbox/{t3_cfg.safetensors, s3gen.safetensors, ve.safetensors, tokenizer.json, refs/a.wav, refs/a.txt}`, no `conds.pt`, manifest artifact `{format: "chatterbox-dir", path: "chatterbox", serve_with: "chatterbox"}`, loader called once.
  - `test_key_mismatch_fails_export`: extra key `t3.text_emb.weight` → export exits non-zero, manifest lists nothing.
  - `test_lora_checkpoint_unstartable` (Review Focus 4) in `backend/tests/app/test_runs_init.py`: a checkpoint dir with `init_meta` format `chatterbox-lora-adapter` is rejected with `"is a LoRA adapter checkpoint; use 'final'"` and not listed as an init source; `chatterbox-t3` is listed.
  - `test_chatterbox_run_export_listed` in `tts-playground/tests/test_registry.py`: a run dir with `config.json` (`task: tts`, `backend: chatterbox`), the manifest above and `export/chatterbox/refs/a.wav|txt` → `_run_entry` returns family `chatterbox`, ckpt = the export dir, one dataset voice.
- [ ] **Step 2: Run** BT, `cd backend && uv run pytest tests/app/test_runs_init.py -q`, `cd tts-playground && uv run pytest tests/test_registry.py -q` — FAIL.
- [ ] **Step 3: Implement** `export.py` (as `export_cosyvoice`) and the `UNSTARTABLE_FORMATS` entry.
- [ ] **Step 4: Run** the three commands — PASS.
- [ ] **Step 5: Commit** `feat(chatterbox): chatterbox-dir export; LoRA checkpoints are not init sources`.

### Task 8: Playground worker text normalisation

**Files:**
- Modify: `tts-playground/worker_chatterbox.py`, `tts-playground/tests/test_worker_chatterbox.py`

**Interfaces:**
- Consumes: Task 2 `mlops_backend.text.chatterbox_text` (lazy import).
- Produces: `ChatterboxHandler(tts_class=None, text_fn=None)`; `synth` calls `generate(text_fn(text), ...)`; default `text_fn` is imported on first `synth`.

- [ ] **Step 1: Write failing test** `test_synth_normalizes_text`: handler with fake TTS and `text_fn=lambda t: "N:" + t` → fake `generate` receives `"N:<text>"`. Existing tests pass `text_fn=lambda t: t` where they assert on the text.
- [ ] **Step 2: Run** `cd tts-playground && uv run pytest tests/test_worker_chatterbox.py -q` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the Step 2 command — PASS.
- [ ] **Step 5: Commit** `feat(tts-playground): chatterbox worker uses the training text normalisation`.

### Task 9: Catalog, scripts and docs

**Files:**
- Create: `catalog/tts/chatterbox-bangla.yaml`
- Modify: `scripts/smoke_backends.sh` (add `chatterbox` to the default list and the case line `'BosonLab/chatterbox-bangla|tts|lora|mit|true|["chatterbox-dir"]|{"batch_size":4}'`), `mlops_backend/check.py` (create, as cosyvoice's: torch/CUDA, imports `transformers peft librosa s3tokenizer perth`, `import_kit()` succeeds), `model-specification/TTS/chatterbox-specs.md` (add a "Platform settings" section: 30 s cap, `max_text_tokens` default 254 and why YouTube clips need more, `chatterbox_text`, LoRA defaults, export layout), `docs/superpowers/specs/2026-11-23-training-backends-design.md` (append `## 18. Chatterbox Bangla backend` with a two-line pointer to the new spec)

**Interfaces:**
- Consumes: Task 1 capabilities schema (the `recipe_template` must validate).

- [ ] **Step 1: Write the catalog entry** with fields as `indicf5.yaml`: `id: chatterbox-bangla`, `hf_repo: BosonLab/chatterbox-bangla`, `params: 520M (T3)`, license MIT / commercial_ok true, Bangla evidence "fine-tuned by BosonLab on ~99 h (Shrutilipi, Rasa, IndicTTS bn)", dataset recommended clips "3-15", `finetune.methods: [full, lora]`, `recipe_template: {backend: chatterbox, method: {type: lora}, hparams: {learning_rate: 1.0e-4, epochs: 10}, export: [chatterbox-dir]}`.
- [ ] **Step 2: Run** `cd backend && uv run pytest tests/core/test_repo_catalog.py -q` — PASS (`test_recipe_templates_validate_against_backend_schemas` covers it; FAIL first if the template is wrong).
- [ ] **Step 3: Update docs and scripts** listed above.
- [ ] **Step 4: Run** BT, `bash scripts/test_backend.sh chatterbox` and `cd backend && uv run pytest -q` — PASS.
- [ ] **Step 5: Commit** `docs(chatterbox): catalog entry, smoke script, specs`.

### Task 10: VM verification (user-run, GPU)

Only when the user says the VM GPU is free.

- [ ] **Step 1:** On the VM: `git pull`, `cd backend/workers/backends/chatterbox && uv sync`, `uv run python -m mlops_backend.check` — Expected: CUDA true, all imports OK.
- [ ] **Step 2:** `bash scripts/test_backend.sh chatterbox --heavy` — Expected: all pass, including the two heavy tests.
- [ ] **Step 3:** `bash scripts/smoke_backends.sh chatterbox` — Expected: run reaches export; the run appears in the TTS playground and speaks with its dataset voice.
- [ ] **Step 4:** Record VRAM peak and step time per method in `chatterbox-specs.md` and commit.
