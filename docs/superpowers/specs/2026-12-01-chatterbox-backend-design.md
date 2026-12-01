# Chatterbox Bangla training backend — design

Date: 2026-12-01. Status: approved in conversation (parts 1–3); this file awaits the user's review.

Model facts, sources, licenses and recipe starting points: `model-specification/TTS/chatterbox-specs.md`. This spec
does not repeat them; it decides how the platform trains the model.

## 1. Goal

Fine-tune `BosonLab/chatterbox-bangla` on the platform for **one target voice** (a single speaker, a few hours of
curated audio, e.g. `tts-farhan-dataset` or a YouTube TTS dataset export), the same way IndicF5 is fine-tuned today:
a recipe YAML, a run on the RTX 5090 VM, eval samples against the base model, an export the TTS playground plays.

Success: a recipe with `method.type: full` or `lora` runs prepare → train → eval → export on the VM; the export loads in
`tts-playground` and speaks with the speaker's reference clip; the run shows a validation loss per save.

## 2. Scope

In scope:
- Backend `chatterbox` (`backend/workers/backends/chatterbox/`, today a playground-only venv) with
  `capabilities.json`, task `tts`, methods `full` and `lora`, export `chatterbox-dir`.
- Prepare family `chatterbox`, train, eval (with baseline), export, warm start.
- Catalog entry `catalog/tts/chatterbox-bangla.yaml` with a `recipe_template`.
- `tts-playground/worker_chatterbox.py`: text normalized with `chatterbox_text()`.

Out of scope:
- Training S3Gen or the voice encoder (frozen, as in the kit and in BosonLab's run). Timbre therefore still comes
  largely from the reference clip (see the specs file, "What a T3 fine-tune can change").
- A built-in voice (`conds.pt`) in the export: inference passes a reference clip every call, like IndicF5.
- Vocabulary changes: the 2,530-token tokenizer is used as is.
- ASR-based scoring of synthesized audio (no TTS backend has it; would be added for all at once later).
- Multi-GPU, Turbo/Nano variants, the upstream kit's newer code.
- Writing recipes: done on request later, from `chatterbox-specs.md`.

## 3. Architecture

```
recipe YAML ─► platform (run dir, splits, prepare cache) ─► backend chatterbox (own venv, Linux VM)
                                                             ├─ prepare: dataset rows ─► per-clip .pt + refs/
                                                             ├─ train:   T3 (full | LoRA) ─► checkpoints/, final/
                                                             ├─ eval:    val loss + 20 sentences (+ cached baseline)
                                                             └─ export:  export/chatterbox-dir/ (model dir + refs/)
tts-playground ◄─ reads export/manifest.json + refs/*.wav|txt (unchanged registry)
```

Modules in `backend/workers/backends/chatterbox/mlops_backend/` (same shape as the `cosyvoice` backend):

| Module | Purpose |
|---|---|
| `code.py` | Pins (`BASE_REPO`, `BASE_REVISION 025a56f…`, `CODE_SPACE`, `CODE_REVISION c684caa…`), downloads the Space's `chatterbox-finetuning/src/**/*.py` and the model files, imports `ChatterboxTTS` / `T3`. `tts-playground/worker_chatterbox.py` keeps its own copy of the pins (it must import in the UI venv, where `mlops_backend` is absent); a backend test asserts both copies are equal. |
| `text.py` | `chatterbox_text()`, vocab check (`oov_chars(text, vocab)`). |
| `models.py` | `MODELS`: `BosonLab/chatterbox-bangla` → family `chatterbox`. |
| `phases.py` | Phase dispatch, as in `f5`/`cosyvoice`. |
| `prepare/chatterbox.py` | Converter (§5). |
| `train.py` | Trainer (§6). |
| `lora.py` | Building, validating, saving and merging the LoRA wrapper (§6.3). |
| `eval.py`, `export.py` | §7, §8. |
| `check.py` | Install check (imports, pinned code download), as other backends. |

`pyproject.toml` keeps the current inference pins (torch 2.7.1 cu128, transformers 4.46.3, diffusers 0.29.0, …,
`setuptools<81`) and adds `bangla-voice-backend[prepare,audio]` (editable path dependency, as `f5`) and `peft`
(pinned to a version compatible with transformers 4.46.3, chosen at install; no tensorboard, the Trainer runs with
`report_to=[]`). `uv.lock` must resolve for
`sys_platform == 'linux' and platform_machine == 'x86_64'` (the VM) and keep `win32`.

## 4. Text

`chatterbox_text(t) = bn_normalize(t, mode="tts")` with `৳` → `টাকা` (the only Bangla-block character found missing
from the vocab). The kit's `punc_norm` and tokenizer then run unchanged, in prepare and in `generate()`. The same
function is used by prepare, eval and the playground worker. Its version is part of the prepare cache key.

Vocab check: after `chatterbox_text` and `punc_norm`, every character must encode to a non-`[UNK]` id; otherwise the
clip is skipped with reason `characters not in the Chatterbox vocab: <chars>`.

## 5. Prepare (family `chatterbox`)

Input: the platform `tts` dataset rows (`file`, `text`, `speaker`) per split, with the run's split assignment.

Per clip, skipped with a logged reason when any check fails (the platform's skip-share limit applies):
1. Duration over 3 s up to `hparams.prepare.max_seconds` (default 40 s, max 60; header probe; our trainer never
   truncates, so every target keeps its stop token, and T3 holds 4096 speech positions). Clips of 3 s or less are skipped ("duration X s <= 3.0 s prompt:
   no speech target"): the training loss masks the batch's prompt width (3 s of tokens), so such a clip has no speech
   target. Clips under 1 s keep their own reason.
2. Text: `chatterbox_text`, non-empty, vocab check, at most `hparams.prepare.max_text_tokens` text tokens (default
   1024, raised from the kit's 254 on 2026-12-01; max 2046, the model's learned text positions are 2050) so training
   never truncates text. Bangla is one token per code point, so a 15 s clip already carries up to ~350 tokens;
   the platform's skip-share limit (`hparams.prepare.max_skip_share`, default 0.05) fails prepare loudly otherwise.
3. Audio loaded as 16 kHz mono (no trim, no loudness change: datasets are curated upstream).
4. On the GPU, with the pinned model's voice encoder and S3 tokenizer, write `<split>/<sample_id>.pt`:
   `speech_tokens` (+ stop 6562), `speaker_emb` (VE of the clip), `prompt_tokens` (S3 tokens of the clip's first
   3 s, zero-padded when shorter), `text_tokens` (`punc_norm` + tokenizer).
5. `refs/<speaker>.wav|txt`: one reference clip per speaker via `app.core.tts_refs.pick_reference` (as `f5`).

`PrepSpec(family="chatterbox", version=1, params={base_model, base_revision, code_revision, bn_normalize_version,
text_fn_version, max_seconds: 30, prompt_seconds: 3})`. Prepared data does not depend on the method, so full and LoRA
runs share it.

## 6. Train

### 6.1 Model

- Only T3 is loaded (VE and S3Gen did their part in prepare): built from `T3Config.english_only()` (2,530 tokens),
  weights from BosonLab's `t3_cfg.safetensors` or, with `init_from`, from the init run's `final/t3_cfg.safetensors`.
- `use_cache = False`, gradient checkpointing on, bf16 autocast, AdamW, linear decay after optional warmup.

### 6.2 Loss and batches (the kit's logic, reimplemented in `train.py`)

- Text tokens: SOT 255 + tokens (≤ `max_text_tokens`, filtered in prepare) + EOT 0. Speech tokens from the `.pt` (≤ 850 by prepare's filter).
- Conditioning dropout: with probability `cond_dropout` (default 0.2) a sample's `speaker_emb` and `prompt_tokens`
  are zeroed (the kit's 20 %). Off for validation.
- `emotion_adv` 0.5. Loss = text CE + speech CE; padding ignored; speech positions inside the prompt length masked
  (the kit's standard collator: the batch's longest prompt).
- Unit tests pin this behaviour against the kit's `ChatterboxTrainerWrapper` on a tiny T3.

### 6.3 Methods

`method.type: full`: every T3 parameter trains.

`method.type: lora` with optional `method.lora` block (defaults shown; schema-validated):

```yaml
method:
  type: lora
  lora:
    r: 32
    alpha: 64
    dropout: 0.05
    target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, spkr_enc]
    modules_to_save: []
```

- `peft.LoraConfig` + `get_peft_model` on T3. Defaults are the upstream kit's Llama set (verified in its code
  2026-12-01) minus `text_emb`/`text_head` in `modules_to_save` (upstream trains those only because it extends the
  vocab).
- Before training, every `target_modules` / `modules_to_save` name must match at least one T3 module (peft suffix
  match); otherwise the run fails at start with the list of valid Linear/Embedding module names.
- Merge: `merge_and_unload()`; the merged state dict's keys must equal the base T3 keys exactly (as upstream's
  `merge_lora.py` checks).

### 6.4 Hparams (capabilities schema; bounds fit a 32 GB RTX 5090)

| Key | Default | Notes |
|---|---|---|
| `learning_rate` | — (required) | schema 1e-6 … 1e-3 |
| `epochs` or `max_steps` | — | one of them |
| `batch_size` | 16 | 1 … 32 |
| `grad_accum` | 2 | 1 … 64 |
| `warmup_steps` | 0 | as the kit |
| `cond_dropout` | 0.2 | 0 … 0.5 |
| `save_steps` | 500 | |
| `keep_checkpoints` | 2 | |
| `seed` | 42 | |
| `eval` | `{baseline: true, max_samples: 20}` | |

### 6.5 Runtime

- HF `Trainer` with a callback into `backend_kit`: `Reporter` progress lines (step, total, loss, lr, epoch, val
  loss), `NanGuard`, `StopFlag` (Stop button), `report_to=[]`.
- Validation loss on the val split (dropout off, at most `hparams.eval.max_val_samples`, default 2000) at every save
  and at the end; logged next to the training loss.
- Checkpoints `checkpoints/checkpoint-N/`: the Trainer's default save of the training wrapper (plain T3 weights for
  full; the peft-wrapped T3 for LoRA, which is not a plain T3) + optimizer state;
  `init_meta.json` format `chatterbox-t3` (full) or `chatterbox-lora-adapter` (LoRA); `mark_complete`; pruned to
  `keep_checkpoints`. Resume continues from the latest complete checkpoint.
- `checkpoints/final/`: merged `t3_cfg.safetensors` (plain T3 keys, no `t3.` prefix) + base `s3gen.safetensors`,
  `ve.safetensors`, `tokenizer.json` (copied from the pinned base download) + `init_meta.json` (format
  `chatterbox-t3`); LoRA runs also keep `final/adapter/`.

## 7. Eval

- `eval_loss`: the §6.2 loss (dropout off) on the eval data — `datasets.eval` when set, else the train dataset's val
  split.
- Synthesis: up to `hparams.eval.max_samples` (default 20) eval sentences, each with the speaker's `refs/` clip,
  `generate()` with the playground's settings (exaggeration 0.5, cfg_weight 0.5, temperature 0.8), seed 0 per
  sentence. Outputs `eval/audio/<sample_id>.wav`, `eval/samples.jsonl` (`sample_id`, `text`, `audio`), `rtf`.
- Baseline: the untouched BosonLab model on the same sentences and reference clips, cached per (base model, eval data
  hash, eval spec) as the platform does (§8.3 of the training-backends design); metrics under `base/`.

## 8. Export (`chatterbox-dir`)

- `export/chatterbox-dir/` = copy of `final/` model files + `refs/<speaker>.wav|txt`; `export/manifest.json` artifact
  `{format: "chatterbox-dir", path: "chatterbox-dir", serve_with: "chatterbox"}`.
- Before it is listed: merged-key check (§6.3) and one `ChatterboxTTS.from_local` load on CPU.
- No `conds.pt`. The playground's built-in-voice choice on such a run tells the user to pick a reference clip.

## 9. Warm start

- `init_from` may point at another `chatterbox` run's `final` or at a `chatterbox-t3` (full) checkpoint; any method
  pair is allowed (full ↔ LoRA), since both hold a complete T3.
- `chatterbox-lora-adapter` joins `UNSTARTABLE_FORMATS` in `backend/app/runs_init.py`:
  "is a LoRA adapter checkpoint; use 'final'"; such checkpoints are not listed as init sources.

## 10. Playground

- Registry unchanged: the run appears from `export/manifest.json`, with its `refs/` voices.
- `worker_chatterbox.py`: `ChatterboxHandler(tts_class=None, text_fn=None)`; `text_fn` defaults to a lazy import of
  `mlops_backend.text.chatterbox_text` (present in the chatterbox venv the worker runs in), applied before
  `generate()`. UI-venv tests inject `text_fn`.

## 11. Catalog

`catalog/tts/chatterbox-bangla.yaml` (fields as `indicf5.yaml`): license MIT, commercial_ok true, Bangla status per
the catalog schema with the evidence "fine-tuned by BosonLab on ~99 h of Bangla", dataset recommendations from the specs file (clips 3–15 s, ≤ 30 s), methods
`[full, lora]`, and a `recipe_template` that validates against the backend schema (tested like the others).

## 12. Errors

- Missing pinned code or weights download → prepare/train fail with the repo, revision and HF error.
- OOV text, bad duration, undecodable audio → per-clip skip with reason (platform skip-share limit).
- Bad LoRA names → train fails at start, listing valid names.
- Merged keys differ from base → export fails naming extra/missing keys; nothing listed in the manifest.
- NaN loss → `NanGuard` stops the run (`TrainingDiverged`).

## 13. Testing

Light (CPU, Windows PC and VM, `scripts/test_backend.sh chatterbox`):
- capabilities schema: both methods, LoRA block bounds; catalog `recipe_template` validates.
- `chatterbox_text` and vocab check (`৳` handling, OOV skip).
- prepare converter with fake VE/tokenizer: length filter, skips, `.pt` contents, refs, cache key.
- loss/masks/cond dropout on a tiny T3 vs the kit's wrapper.
- LoRA: valid names accepted, typo rejected with the valid-name list; merge key check; `t3.` prefix never written.
- export layout picked up by `tts-playground/registry._run_entry`; `UNSTARTABLE_FORMATS` entry.

Heavy (VM GPU, only when the user says the GPU is free, `scripts/test_backend.sh chatterbox --heavy`):
- ~20 clips, a few dozen steps, `full` then `lora`: prepare → train → eval → export, then the export loads in the
  playground worker and synthesizes one sentence with a refs clip.

## 14. Docs

- `backend/workers/backends/chatterbox/README.md`: backend + VM install.
- `model-specification/TTS/chatterbox-specs.md`: platform settings (30 s cap, `chatterbox_text`, LoRA defaults) and,
  later, measured results per run (like `indicf5-specs.md`).
- Training-backends design gains a short §18 pointing here.
