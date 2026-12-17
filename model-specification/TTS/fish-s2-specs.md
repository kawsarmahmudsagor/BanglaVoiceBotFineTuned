# Fish Audio S2 Pro (fishaudio/s2-pro): model facts for fine-tuning and recipes

What the model and its training code do, so a recipe can be written without re-reading the sources. Read from the
sources below on 2026-12-17. Recommendations not yet measured through the platform are marked **untested**; add
measured results (VRAM peak, step rate, prepare time, listening notes) after the first platform run (plan Task 10).

## Sources

| Source | What it is | Pinned at |
|---|---|---|
| [fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro) | Weights, tokenizer, codec, model card (gated: non-commercial agreement) | `1de9996b6be38b745688de084d87a5633f714e4e` (HF main 2026-12-17 = the VM copy) |
| [fish-speech, branch s2-sft](https://github.com/fishaudio/fish-speech/tree/s2-sft) | Training code (main has inference only) | `66b1128c286c28c6b85e902a05dceb43792dd758` (`backend/workers/backends/fish/UPSTREAM_COMMIT`) |

In this repo: `backend/workers/backends/fish/` (training backend), `catalog/tts/fish-s2-pro.yaml` (role benchmark),
`voice-agent/server/voicebot/bn/fish_tts.py` (inference through fish-speech's api_server).

## License

Fish Audio Research License: **non-commercial**. The catalog role is `benchmark`, `commercial_ok: false`; recipes set
`base_model_meta: {license: fish-audio-research, commercial_ok: false}`, so every run is tagged non-commercial.

## Architecture and files

- 4.4B, dual autoregressive (Qwen3 based): a slow AR over text tokens and the first codebook, a fast AR over the other
  codebooks. Codec: RVQ, 10 codebooks, ~21 Hz frames, 44.1 kHz audio (`codec.pth`, config `modded_dac_vq`).
- Model dir: `config.json` (`model_type: fish_qwen3_omni`), `model-0000{1,2}-of-00002.safetensors` +
  `model.safetensors.index.json`, tokenizer files (`tokenizer.json`, `tokenizer_config.json`,
  `special_tokens_map.json`, `chat_template.jinja`; a HF tokenizer, not `tokenizer.tiktoken`), `codec.pth`.
- A merged fine-tune is saved as `model.pth` next to the same non-weight files and **no safetensors index**:
  `BaseTransformer.from_pretrained` prefers the index when it exists.
- Languages: 80+; bn is among the "other supported languages" (tier 1 ja/en/zh, tier 2 ko/es/pt/ar/ru/fr/de).

## Training pipeline (fish-speech s2-sft)

1. `tools/vqgan/extract_vq.py <audio dir> --config-name modded_dac_vq --checkpoint-path codec.pth`: a `.npy` of VQ
   tokens next to each clip. Batch 16 OOMed on the 32 GB card; 4 is fine (`hparams.prepare.vq_batch_size`, default 4).
2. `tools/llama/build_dataset.py --input <audio dir> --output <protos dir> --text-extension .lab`: `.protos` shards.
3. `fish_speech/train.py --config-name text2semantic_finetune +lora@model.model.lora_config=r_8_alpha_16`: Lightning,
   bf16-mixed. The train set is an infinite iterable (no epochs; `max_steps` decides the length).
4. `tools/llama/merge_lora.py`: LoRA merged into the base, saved as `model.pth`.

The platform runs 1-2 as subprocesses and 3-4 in-process (`runner.py`, `merge.py`).

## Upstream problems and the in-process fixes (patches.py)

| Problem (at the pinned commit) | Fix |
|---|---|
| `llama.py` calls `checkpoint(..., use_reentrant=True)`: with every base weight frozen the LoRA weights get no gradient ("does not require grad") | forced `use_reentrant=False` |
| `setup_lora` keeps the frozen base in fp32: 4.4B x 4 bytes plus activations does not fit 32 GB | frozen weights cast to bf16 (LoRA stays fp32); loralib merge-on-eval turned off so validation does not merge LoRA into the bf16 base |
| `TextToSemantic.on_save_checkpoint` drops optimizer and scheduler state from LoRA checkpoints: a resume restarts AdamW and the warmup | both kept; `strict_loading = False` so a LoRA-only checkpoint resumes |
| `text2semantic_finetune.yaml`: `tokenizer.model_path: ${pretrained_ckpt_path}/tokenizer.tiktoken` (S1-mini layout) | override `tokenizer.model_path=${pretrained_ckpt_path}` |
| `merge_lora.py` builds `LoraConfig` whose default targets add embeddings and output; the training preset targets attention + mlp only | the merge passes the preset's targets |

## Platform defaults (capabilities.json)

| hparam | default | note |
|---|---|---|
| learning_rate | 1e-4 | the manual run's rate |
| max_steps | 1000 | optimizer steps |
| batch_size x grad_accum | 2 x 2 | batch 4 OOMs at max_length 4096 |
| warmup_steps | 100 | constant after warmup (upstream scheduler) |
| save_steps | 250 | a LoRA checkpoint (~tens of MB, with optimizer state) and a validation every 250 steps |
| keep_checkpoints | 2 | |
| max_length | 4096 | tokens per sample (text + codes) |
| method.lora | r 8, alpha 16, dropout 0.01 | upstream preset r_8_alpha_16 |

Eval: the last validation loss only (no synthesis; listen in the voice agent). Export `fish-dir`: the merged model dir +
`codec.pth` + `refs/`.

## Measured (manual run on the VM, 2026-12-17, 32 GB card, sm_120)

Sonya + Lina, LoRA r8/a16, lr 1e-4, batch 2 x accum 2, max_length 4096, with the three fixes as local edits:
~28 GB VRAM, ~0.22 micro-batch/s (3000 steps ~7.5 h); loss ~12 -> 2.8 in 135 optimizer steps (top-5 acc 0.51). Without
the fixes: fp32 base OOMs, batch 4 OOMs, reentrant checkpointing fails.

Platform run: **not yet measured** (VRAM peak, step rate, prepare time go here).

## Pitfalls

- Fish Audio warns that fine-tuning an RL-trained model may degrade it. Compare against the base by ear.
- LoRA learns speaking style more than timbre: keep a reference clip of the speaker at inference.
- Full fine-tuning does not fit a 32 GB card (method `lora` only).
- The HF repo is gated: set `FISH_BASE_DIR` to a local copy (VM: `/srv/mlops/models/fish-speech/checkpoints/s2-pro`)
  or log in to HF before the first prepare.
