# fish (training backend)

LoRA fine-tuning of [fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro) (Fish Audio S2 Pro, 4.4B dual-AR)
on a Bangla TTS dataset, with upstream [fish-speech](https://github.com/fishaudio/fish-speech) at the commit on line 1
of `UPSTREAM_COMMIT` (branch `s2-sft`; main has no training code). Method `lora` only; export `fish-dir`.

License: Fish Audio Research License, **non-commercial**. Runs are benchmark-only (catalog `fish-s2-pro`, role
benchmark; recipes set `base_model_meta: {license: fish-audio-research, commercial_ok: false}`).

## Phases

- **prepare**: `<split>/audio/<speaker>/<id>.wav` + `.lab` (Bangla text normalised as the voice agent does), then
  upstream `tools/vqgan/extract_vq.py` (VQ tokens, batch `hparams.prepare.vq_batch_size`, default 4) and
  `tools/llama/build_dataset.py` (`protos/`) as subprocesses; one 44.1 kHz reference clip per speaker in `refs/`.
- **train**: upstream's Hydra config `text2semantic_finetune` + platform overrides (`overrides.py`), upstream's Lightning
  module run in-process (`runner.py`) with the platform callback (`callback.py`: status, metrics, NaN guard, stop).
  Every `save_steps` optimizer steps: `checkpoints/checkpoint-N/lora.ckpt` (LoRA weights + optimizer and scheduler
  state; resumable, not a warm-start source) and a validation. At the end the LoRA is merged on CPU in fp32
  (`merge.py`) into `checkpoints/final/` (`model.pth` in bf16 + config, tokenizer, codec.pth), format `fish-merged`
  (a warm start for another run). No epochs: the upstream train set is an infinite stream; `max_steps` decides.
- **eval**: the last validation loss (`eval_loss`). No synthesis: listen in the voice agent.
- **export** `fish-dir`: `final/` without the LoRA checkpoint + the train `refs/`; checked (config.json, codec.pth,
  model.pth with no LoRA keys). The voice agent lists it as a Fish S2 Pro TTS entry.

## Base weights

By default the pinned snapshot is downloaded to the HF cache at the first prepare (~11 GB; the repo is gated: accept
the terms on Hugging Face and log in). To use a local copy instead, set **`FISH_BASE_DIR`** in the worker's env, e.g.
on the VM `FISH_BASE_DIR=/srv/mlops/models/fish-speech/checkpoints/s2-pro` (the voice agent's copy, same revision).
It must hold config.json, the tokenizer files, codec.pth and the safetensors index; nothing is downloaded.
`FISH_SPEECH_DIR` likewise overrides the fish-speech checkout (default `.upstream/`).

## Install (VM)

    bash scripts/setup_venvs.sh                     # clones fish-speech into .upstream/ and writes a .pth for it
    cd backend/workers/backends/fish && uv run python -m mlops_backend.check

The check prints torch/CUDA, the fish-speech commit (must equal `UPSTREAM_COMMIT`), the imports and whether the
patches apply.

## Tests

- CPU, workspace venv (torch tests skip): `bash scripts/test_backend.sh fish`
- VM, backend venv (adds the torch, Lightning and Hydra tests: a real CPU Lightning stop/resume, the overrides composed
  against the real upstream config): `PYTHONPATH=backend/workers/backends uv run --project backend/workers/backends/fish
  pytest backend/workers/backends/fish/tests -m "not heavy" --confcutdir backend/workers/backends/fish -q`
- GPU (VM only, when the GPU is free): the same with `-m heavy` (20-step train; stop after checkpoint 10, resume to 20).
- End to end through the API: `bash scripts/smoke_backends.sh fish` (not in the default list).

## Memory (32 GB card)

LoRA r8/a16, batch 2 x grad_accum 2, max_length 4096: ~28 GB at ~0.22 micro-batch/s (manual run 2026-12-17). Batch 4
OOMs; an fp32 frozen base OOMs; extract_vq batch 16 OOMs (4 is fine). `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
is set for training. Full fine-tuning does not fit.

## In-process fixes to upstream (patches.py; nothing under .upstream/ is edited)

1. `llama.checkpoint` forced to `use_reentrant=False`: with every base weight frozen the reentrant variant gives the
   LoRA weights no gradient.
2. `llama.setup_lora` casts the frozen base weights to bf16 (LoRA weights stay fp32) and turns off loralib's
   merge-on-eval, so the model fits and validation does not merge LoRA into the bf16 base. The merge uses upstream's
   unpatched `setup_lora` (fp32, merge on eval).
3. `TextToSemantic.on_save_checkpoint` keeps optimizer and scheduler state (upstream drops them) and the module loads
   LoRA-only checkpoints non-strictly, so a stopped run resumes where it was.

Also overridden: `tokenizer.model_path` (upstream points at a `tokenizer.tiktoken` that S2 Pro does not have).

## Fish Audio's warnings

Fine-tuning an RL-trained model may degrade it, and LoRA learns speaking style more than timbre: compare with the base
model by ear and keep using a reference clip of the speaker. See `model-specification/TTS/fish-s2-specs.md`.
