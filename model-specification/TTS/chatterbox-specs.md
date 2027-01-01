# Chatterbox Bangla (BosonLab/chatterbox-bangla): model facts for fine-tuning and recipes

This file collects what the model and its training code actually do, so a fine-tuning recipe can be written from it
without re-reading the sources. Facts were read from the sources below on 2026-12-01. Anything not stated by a
source is marked **not stated**; recommendations that have not been measured on our data are marked **untested**.
Add measured results and problems found (like `indicf5-specs.md` does) once runs exist.

Goal agreed on 2026-12-01: fine-tune for **one target voice** (a single speaker, a few hours of audio, as with the
IndicF5 Farhan runs), not general Bangla.

## Sources

| Source | What it is | Pinned at |
|---|---|---|
| [BosonLab/chatterbox-bangla](https://huggingface.co/BosonLab/chatterbox-bangla) | The Bangla checkpoint (model card + weights) | sha `025a56f71bef7fddc9ee878c9e9557d2ca559499` (last modified 2026-04-05) |
| [BosonLab/chatterbox-bangla Space](https://huggingface.co/spaces/BosonLab/chatterbox-bangla), folder `chatterbox-finetuning/` | BosonLab's copy of the training kit; the model code our playground venv runs | revision `c684caa` |
| [gokhaneraslan/chatterbox-finetuning](https://github.com/gokhaneraslan/chatterbox-finetuning) | Upstream training kit (README read 2026-12-01). **Newer than the Space copy** (adds LoRA, Turbo/Nano variants, `extend_vocab`, `merge_lora.py`) | not pinned |
| [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) | Base model files, incl. the multilingual tokenizer `grapheme_mtl_merged_expanded_v1.json` | main |

In this repo: `backend/workers/backends/chatterbox/` (venv only, no `capabilities.json` yet) and
`tts-playground/worker_chatterbox.py` (inference).

## Licenses (commercial use)

| Part | License |
|---|---|
| Base Chatterbox (ResembleAI) | MIT |
| BosonLab/chatterbox-bangla weights | MIT (card tag) |
| Training kit (gokhaneraslan) | Apache-2.0; vendored Chatterbox code in `src/chatterbox_/` is MIT |
| Bangla training data: ai4bharat/Shrutilipi, ai4bharat/Rasa, SPRINGLab/IndicTTS_Bengali | CC-BY-4.0 each (HF dataset metadata) |

All permit commercial use; CC-BY-4.0 needs attribution. Our own fine-tune data must be checked separately.
Generated audio carries Resemble's Perth implicit watermark (`perth.PerthImplicitWatermarker` in `generate()`).

## Architecture

| Component | File | Role | Trained by BosonLab? | Trained by the kit? |
|---|---|---|---|---|
| T3 | `t3_cfg.safetensors` (2.14 GB) | Llama 520M (`Llama_520M`) text → speech-token transformer, conditioned on speaker embedding + speech prompt tokens + emotion | **yes** (only this) | **yes** (only this) |
| S3Gen | `s3gen.safetensors` (1.06 GB) | speech tokens → mel (flow matching) → wav (HiFT-GAN), 24 kHz output; also holds the S3 speech tokenizer | no (unchanged from base) | frozen |
| Voice encoder | `ve.safetensors` (5.7 MB) | 256-d speaker embedding from 16 kHz audio | no | frozen |
| Built-in voice | `conds.pt` (107 kB) | precomputed conditionals (T3Cond + S3Gen ref dict) used when no reference clip is given | no (base model's) | not produced |
| Tokenizer | `tokenizer.json` (71.5 kB) | text tokenizer, see below | extended | used as is |

T3 constants (`T3Config`): start/stop text token 255 / 0; start/stop speech token 6561 / 6562; speech vocab 8194;
`speech_cond_prompt_len` 150 tokens; speaker embed 256; perceiver resampler on; emotion_adv on.
Speech tokens: S3 tokenizer at 16 kHz, **25 tokens per second** (so 850 tokens ≈ 34 s).

## Tokenizer and text

- 2,530 entries, BPE with 265 merges (none involve Bangla), `Whitespace` pre-tokenizer, **no normalizer**.
- It is Resemble's **multilingual** grapheme vocabulary (`grapheme_mtl_merged_expanded_v1.json`, 2,454 entries) with
  2,452 ids unchanged, 2 dropped, and 78 added: `[PLACEHOLDER45]` and 77 Bengali code points (ids ~2453–2529).
  So the T3 base was multilingual Chatterbox, even though the card says "704 → 2,530" (704 is the English model).
- Every Bengali letter, vowel sign, virama, digit, `ঁ ং ঃ ৎ` is **one token per code point** (graphemes, no phonemes).
  `।` (U+0964) = 1755, `॥` = 1756, ZWNJ = 2050, ZWJ = 2051, space is encoded as `[SPACE]` (id 2).
- Both forms of ড় ঢ় য় exist: precomposed U+09DC/09DD/09DF and base + nukta (U+09BC). Unicode NFC turns the
  precomposed forms into base + nukta. **Use one normalization everywhere** (data prep and inference); which one
  BosonLab used is **not stated** ("Text cleaned and normalized").
- `৳` (U+09F3) is **not in the vocab** → `[UNK]`. Check every training transcript for characters missing from the
  vocab and fix or drop those clips (an OOV character trains on `[UNK]`).
- `punc_norm()` runs on every text, in preprocessing **and** in `generate()`:
  - replaces `...`/`…` → `, `, `:` → `,`, `;` → `, `, ` - ` → `, `, em/en dash → `-`, curly quotes → straight;
  - collapses spaces; capitalises the first letter (no effect on Bangla);
  - **appends `.` unless the text ends with one of `. ! ? - ,`**. `।` is not in that list, so `…খাই।` becomes `…খাই।.`
    in both training and inference. Keep it consistent (do not "fix" it for training only).
- Card: works best on "clear, well-punctuated Bengali text". English words in Latin script are in the vocab
  (the card's examples mix in "fast", "Morty", "resilient").

## The training kit as pinned (Space copy `c684caa`)

Entry point `train.py`, settings in `src/config.py` (`TrainConfig` dataclass, no YAML, no CLI flags).

**What it does:**
1. Loads the base model from `model_dir` (`ChatterboxTTS.from_local`), builds a new T3 with `new_vocab_size`,
   copies all weights; new embedding / head rows (if the vocab grew) get the **mean** of the old rows.
2. Freezes S3Gen and the voice encoder; **all of T3 is trained (full fine-tune). The pinned copy has no LoRA.**
3. Preprocessing (`preprocess = True`): per clip, resample to 16 kHz mono, then save one `.pt` with
   `speech_tokens` (+ stop token 6562), `speaker_emb` (VE of the whole clip), `prompt_tokens` (S3 tokens of the
   clip's **own first 3 s**, `prompt_duration`), `text_tokens` (`punc_norm` + tokenizer on the **3rd** CSV column).
   No VAD trim, no loudness normalisation, no length filter (failures are logged and skipped).
4. Dataset: truncates text to 254 tokens + SOT/EOT and speech to 850 tokens (a truncated clip **loses its stop
   token** — filter long clips out instead). **20 % conditioning dropout**: speaker_emb and prompt zeroed.
5. Loss = text cross-entropy + speech cross-entropy. Speech positions inside the prompt length are masked
   (standard collator: the batch's longest prompt length).
6. HF `Trainer`: bf16, gradient checkpointing, `logging_strategy="epoch"`, TensorBoard,
   `save_strategy="steps"`, `save_total_limit`. **No eval split, no validation loss.** Optional
   `InferenceCallback` synthesises one sample per saved checkpoint (`is_inference`, `inference_prompt_path`,
   `inference_test_text`).
7. Output: `<output_dir>/checkpoint-N/model.safetensors` (wrapper state, keys prefixed `t3.`) and at the end
   `<output_dir>/t3_finetuned.safetensors` (T3 state dict, no prefix). `from_local` needs the T3 file named
   `t3_cfg.safetensors` with **no `t3.` prefix** (BosonLab's own commit "strip 't3.' from state dict").
   A usable model folder = that T3 + the unchanged `s3gen.safetensors`, `ve.safetensors`, `tokenizer.json`
   (+ optional `conds.pt`).

**`TrainConfig` defaults (pinned copy):**

| Field | Default | Note |
|---|---|---|
| `new_vocab_size` | 2454 | **must be 2530** for chatterbox-bangla (= `len(tokenizer)`) |
| `batch_size` × `grad_accum` | 16 × 2 (effective 32) | |
| `learning_rate` | 1e-5 | comment: "T3 is sensitive, keep low"; HF Trainer default schedule (linear decay, no warmup) |
| `num_epochs` | 120 | |
| `save_steps` / `save_total_limit` | 500 / 5 | |
| `max_text_len` / `max_speech_len` | 256 / 850 | 850 speech tokens ≈ 34 s |
| `prompt_duration` | 3.0 s | prompt = start of the same clip |
| `dataloader_num_workers` | 8 | |
| dataset format | `ljspeech = True`: `metadata.csv` `id|raw_text|norm_text`, no header, wavs in `wav_dir` | also `json_format` and file-based (`ID.wav` + `ID.txt`) |

Note: the Space's `T3Config.english_only()` was edited to return 2530 and `T3()` defaults to it, which is why the
card's one-line patch is not needed with this copy.

**Upstream kit additions (newer than the pin; `src/config.py` and `train.py` on GitHub main read 2026-12-01):**
LoRA via `peft` (`is_lora = True` default, recommended "especially below 10 hours of data"): `lora_r 32`,
`lora_alpha 64`, `lora_dropout 0.05`; Llama (Standard) targets `q_proj k_proj v_proj o_proj gate_proj up_proj
down_proj spkr_enc` (Turbo: `c_attn c_proj c_fc spkr_enc`); `lora_modules_to_save = ["text_emb", "text_head"]`
(there because its recipes extend the vocab: new rows must train fully); `learning_rate = 1e-4 if is_lora else 1e-5`;
`num_epochs = 10 if is_lora else 20`. `merge_lora.py` merges with `merge_and_unload()` and checks the merged keys equal
the base T3 keys. Also Turbo/Nano variants and `extend_vocab`.

**What a T3 fine-tune can change:** T3 decides the speech tokens (pronunciation, rhythm, pauses, prosody, style).
S3Gen, frozen in the kit and in BosonLab's run, turns tokens into audio and takes much of the **timbre** from the
reference clip (x-vector + prompt mel). So a T3 fine-tune makes the model speak *like* the target speaker; how close
the timbre sounds still depends on the reference clip. `cond_enc.spkr_enc` (Linear 256 → 1024) is where the speaker
embedding enters T3, which is why upstream adapts it. Its troubleshooting says full fine-tuning **Turbo/Nano** can produce static or hallucinations
(not stated for the Standard model, which is what chatterbox-bangla is).

## BosonLab's own training run

About 99 h, 58,820 clips (Shrutilipi bn ~28 h, Rasa bn ~51 h, IndicTTS bn ~20 h), audio at 16 kHz, 20,000 steps,
~10.6 epochs (→ ~31 clips per step, consistent with the kit's 16 × 2). Learning rate, GPU, speaker count, full vs LoRA:
**not stated**.

## Data rules for a single-speaker fine-tune

From the kit README unless marked otherwise:
- Clips **3–15 s work well; never above ~34 s** (850-token cap). YTDS clips (15–25 s) are inside the cap but longer
  than the recommended range (**untested** on this model).
- Amount: "30+ minutes for a basic voice, several hours for a new language". Bangla is already learned, so a
  single-speaker set of 1–5 h (e.g. `tts-farhan-dataset@v2`, 1396 clips, 4.00 h) is in range.
- Any sample rate in; the kit resamples to 16 kHz mono. S3Gen outputs 24 kHz.
- Transcripts must match the audio exactly and be punctuated (the IndicF5 T8 lesson applies: wrong labels caused
  garble). Run the vocab check above; keep one Unicode normalization.
- Silence: the kit does no trimming; long leading silence ends up in the 3 s prompt and in the target.
  Trim to short natural margins in data prep (**untested** what margin is best).

## Inference settings

`generate()` defaults (also used by our playground worker): `exaggeration 0.5`, `cfg_weight 0.5`,
`temperature 0.8`, `repetition_penalty 1.2`, `min_p 0.05`, `top_p 1.0`, `max_new_tokens 1000` (= 40 s cap per
call, so split long text into sentences). Reference clip: the voice encoder uses up to 6 s at 16 kHz for the T3
prompt (`ENC_COND_LEN`), S3Gen up to 10 s at 24 kHz (`DEC_COND_LEN`); the kit README says reference audio must be
**over 5 s**. Without a reference, `conds.pt` (built-in voice) is used: for a single-speaker fine-tune, make a
`conds.pt` from a good clip of the target speaker (`prepare_conditionals` then `Conditionals.save`) so the
model speaks in that voice with no reference.

## C1. Short sentences came out garbled, and starts were wrong (fixed at inference, 2026-12-31)

**Symptom.** On calls with `r-0598e16e` a short last sentence was noise: "কোনটা আপনার পছন্দ?" gave 4.6 s of sound for
about 1.5 s of speech. Three seeds of seven short sentences: 23 of 42 garbled, or with the first word wrong or missing.

**Cause.** The model never learns how speech begins, from the kit's training (ours follows it):
- the prompt is the clip's own first 3 s, and the loss leaves those speech positions out. A sentence of up to 3 s lies wholly
  in the part that is never trained;
- the speech sequence starts with the clip's first sound token. The start-of-speech token (6561), which `generate()` starts
  from, never appears in training.

Longer sentences mostly recover after a bad start, which is why the garbling looked like a short-sentence problem.

**Fix** (`tts-playground/worker_chatterbox.py`, `speak_on`): a sentence is spoken as the continuation of a real clip of the
voice. T3 gets the clip's text plus the sentence, and the clip's speech tokens as already spoken from position 0 with no start
token; only what follows goes to S3Gen. The clip is the chosen reference, or for `voices/<speaker>.pt` the export's
`refs/<speaker>.wav|txt`, 3.5 to 20 s long. The end token is held back for the first moments (জি। sometimes ended unsaid)
and the length is capped by the text. No retraining. Without a clip and its text the old `generate()` is used.

| r-0598e16e, seeds 0-2, read back by Whisper r-6ffa943b | Short sentences bad | Character error, short | Time to make one, median |
|---|---|---|---|
| `generate()`, Sonya / Lina | 13 / 10 of 21 | 79 % / 42 % | 1.02 / 1.08 s |
| continuing the voice's own 9 s clip | 0 / 0 of 21 | 2 % / 4 % | 0.77 / 0.79 s |
| continuing the 5 s salam clip | 0 / 0 of 21 | 2 % / 3 % | 0.77 / 0.83 s |

The finished worker over 12 sentences (down to জি।), both voices, built-in and clip: 2 of 144 misheard. GPU memory peak 3.7 GB.

**For the next training run:** a prompt from another clip of the same speaker, with no positions left out of the loss, and the
start token in front, would teach it the start itself (untested). `mlops_backend/eval.py` still uses `generate()`, so its samples
sound worse on short sentences than the agents do.

## Recipe guidance (single speaker) — starting points, untested

| Setting | Start with | Why |
|---|---|---|
| Base | BosonLab/chatterbox-bangla T3, vocab 2530, no vocab change | Bangla already learned; only the voice is new |
| Method | `full` or `lora` (our backend adds LoRA via peft on the pinned code) | upstream recommends LoRA below 10 h |
| LoRA | r 32, alpha 64, dropout 0.05, targets `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj spkr_enc`, no `modules_to_save` | upstream defaults minus `text_emb`/`text_head` (vocab is not extended) |
| Learning rate | full: 1e-5 (kit default; 5e-6 when continuing our own fine-tune); LoRA: 1e-4 (upstream default) | "T3 is sensitive" |
| Effective batch | 32 (16 × 2); the 5090's 32 GB should fit it with bf16 + gradient checkpointing | kit default |
| Length | steps = epochs × ceil(clips / 32). 4 h ≈ 1400 clips ≈ 44 steps/epoch. Plan a few thousand steps, save every 250–500, and pick a checkpoint by listening | kit's 120 epochs ≈ 5,300 steps here; no validation loss exists, so over-fitting shows only in samples |
| Clip lengths | 3–15 s preferred, hard max 34 s | 850-token cap / stop token |
| Conditioning dropout | keep 20 % | built into the dataset |
| Eval | fixed sentence list + fixed reference clip of the speaker, synthesised per checkpoint and for the base model; ASR CER on the outputs | kit has no eval |
| Export | `t3_cfg.safetensors` (no `t3.` prefix) + base `s3gen`, `ve`, `tokenizer.json` + a speaker `conds.pt` | loads with `from_local` and in tts-playground |

## Unknowns to settle with a first run

- Best learning rate / step count for one speaker on this model, and whether full fine-tuning over-fits on 1–5 h.
- Whether 15–25 s clips work as well as 3–15 s ones.
- Which Unicode form BosonLab trained on (compare tokenized training-set statistics if a sample of their data is
  checked).
- Whether `punc_norm`'s `।.` ending matters for prosody.

## Measured runs

| Run | Recipe | Data | Method | Updates | Val loss (speech + text CE) |
|---|---|---|---|---|---|
| base | `BosonLab/chatterbox-bangla` | — | — | 0 | 9.04 (speech 5.79, text 3.25) |
| `r-a06953c5` | `training-9-chatterbox-tts-farhan-v3-lora` | `tts-farhan-dataset@v3` | LoRA r 32, lr 1e-4, 16x2 | 560 (20 epochs, 12 min) | 5.60 at 100, then rising every save to 6.92 at 560 (speech 4.60, text 2.31) |

Training-9 over-fitted after ~3.5 epochs: train loss 3.3 at the end, train text CE 0.10 (the 914 transcripts
memorised), train speech CE 3.21 vs val 4.60. Base and final measured on 48 val + 48 train clips on CPU. For 2.45 h of
one speaker, ~4 epochs is the right length (`training-10`). The loss is a sum of two cross-entropies: speech CE over
6,561 S3 tokens at 25 Hz stays around 4-6 nats even for a good model, so judge the trend of val `speech_loss` (logged
apart since 2026-12-01), not the absolute value.

## Platform settings (backend `chatterbox`)

- Prepare: 16 kHz mono clips over 3 s up to `prepare.max_seconds` (default 40 s, max 60) train speech; the first 3 s of each clip is its voice
  prompt, so clips of 3 s or less are skipped (no speech target). Clips over the cap or over `max_text_tokens` are
  skipped.
- `prepare.max_text_tokens`: default 1024 (maximum 2046; T3 has 2048 learned text positions and 4096 speech
  positions, so neither cap is a model limit). Raised from the kit's 254 on 2026-12-01: a 15 s Bangla clip already
  carries up to ~350 tokens (one per code point), and real replies can be longer. Batches pad to their longest item
  only, so a high cap costs nothing unless the data really has long clips (then VRAM grows with batch x length).
- Farhan data: use `tts-farhan-dataset@v3` (2.45 h; see indicf5-specs.md T8 for how it was cleaned from v2).
  Recipe: `recipes/training-9-chatterbox-tts-farhan-v3-lora.yaml` (LoRA r 32, lr 1e-4, 20 epochs, effective batch 32).
- Data rule (Chatterbox has a stop token, unlike F5): a clip cut while the speaker is still voiced teaches T3 to emit
  the stop token mid-word. Drop such clips; pad clips with under 0.2 s of trailing silence to 0.25 s.
- Text: `chatterbox_text` is the one normalisation, used for training, eval and the playground worker.
- `learning_rate` is required, with no default: 1e-5 for `full`, 1e-4 for `lora`.
- LoRA defaults: r 32, alpha 64, dropout 0.05, targets `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
  spkr_enc`, `modules_to_save` empty.
- Export `chatterbox-dir`: `export/chatterbox-dir/` holds `t3_cfg.safetensors`, `s3gen.safetensors`,
  `ve.safetensors`, `tokenizer.json` and `refs/<speaker>.wav|txt`; no `conds.pt` (pick a reference clip in the
  playground).
