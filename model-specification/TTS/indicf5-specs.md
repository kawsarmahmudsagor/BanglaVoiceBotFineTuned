# Bangla IndicF5 (F5-TTS) in a voice bot: problems, fixes and required settings

This spec records every problem found while fine-tuning and testing IndicF5 Bangla text-to-speech on the MLOps
platform and in `tts-playground`. For each problem it gives the cause and the setting or code that fixes it. Apply
all of it when IndicF5 is deployed in a real voice bot (for example a LocalVoiceAgent-style RealtimeTTS pipeline).
Each fix is needed for a specific reason; leaving one out brings its problem back.

The reference implementation is `backend/workers/backends/f5/mlops_backend/tts.py`:
- `MODEL_CFG`, `build_model`, `load_weights` and `pick_state_dict` build and load the model.
- `synth_sentence`, `trim_tail`, `join_sentences` and `split_sentences` generate speech.

The playground glue is `tts-playground/worker_f5.py`, `speak.py` and `textsplit.py`. Text normalization is
`backend/app/core/text.py` (`bn_normalize`) plus `f5_text` in `mlops_backend/prepare/f5.py`.

Tested 2026-11-30 to 2026-12-01 on an RTX 5090 (32 GB), f5-tts 1.1.22, torch 2.7.1+cu128, vocos 0.1.0 (vocoder
`charactr/vocos-mel-24khz`). Base model `ai4bharat/IndicF5`. Fine-tuned speaker: Farhan, from `tts-farhan-dataset`.

## Fine-tuned models

All runs are full fine-tunes (all weights) on the `f5` backend, with batch 9600 mel frames x grad_accum 1. Each
update is about 10 clips (F5's `DynamicBatchSampler`, at most 32 samples).

| | `r-9672ca6a` | `r-2299159f` | `r-ac60368d` | `r-238b721e` |
|---|---|---|---|---|
| Recipe | `training-5-indicf5-tts-farhan` (v2) | `training-6-indicf5-tts-farhan-clean` | `training-7-indicf5-tts-farhan-clean-e100` | `training-8-indicf5-tts-farhan-clean-cont` |
| Starts from | `ai4bharat/IndicF5` | `ai4bharat/IndicF5` | `ai4bharat/IndicF5` | `r-ac60368d`, checkpoint `final` |
| Training data | `tts-farhan-dataset@v1` (hash `23efb5119d93367b`, 5.45 h) | `@v2` (hash `bd35df481e9f4e89`, 1396 clips, 4.00 h) | `@v2` | `@v2` |
| Learning rate, warmup | 1e-5, 500 | 1e-5, 500 | 1e-5, 1000 | 5e-6, 300 |
| Epochs, updates | 30, 6210 | 30, 4560 | 100, 15200 | 40, 6080 |
| Loss | — | — | 0.688 at the start, 0.629 at the end | 0.53 at the start |
| Wall time (train + eval + export) | 22 min | 18 min | 43 min | 21 min |
| Status | **invalid** (T1, T8) | **invalid** (T1) | good | **best so far** |

**Validity of each run:**
- Training-5 and training-6 ran before the T1 attention fix reached the VM, so they were trained with the wrong
  attention layout. Training-5 also used the v1 labels, which did not match their audio (T8).
- Training-7 started at 12:13:34 UTC on 2026-11-30. The T1 fix was committed on the VM at 12:14:39, after it had
  been edited and tested there, so the run most likely trained with the fix. Its output under the fixed model
  sounds right, which a wrong-attention model would not. The run does not record the attention setting, so this
  cannot be proven.
- Training-8's own eval samples were made before T5 and T6 existed, so they still have the abrupt endings.

The eval reports only real-time factor (`rtf`, about 0.40 at nfe 32 for every run) and keeps the 20 samples. There is
no intelligibility or speaker-similarity metric: listen to the samples.

**Files.** The runs root is `/srv/mlops/runs`. Each run has:
- `export/f5-ckpt/`: the model to deploy. It holds `model.safetensors` (EMA weights, 1.3 GB), `vocab.txt` (2546
  entries), `training_config.json` and `refs/<speaker>.wav` + `.txt` (the reference clip, T7). `export/manifest.json`
  records `"serve_with": "f5-tts"`.
- `checkpoints/final/`: `model_last.pt` (EMA only, 1.3 GB) and `vocab.txt`. Use it as `init_from` for further
  training.
- `checkpoints/update-N/`: intermediate checkpoints with optimizer state (5.1 GB each). `r-238b721e` keeps all of
  them (updates 1000 to 6000 and 6080), so you can roll back if the later ones overfit.
- `eval/samples.jsonl` and `eval/audio/`: the eval samples.

Load the export with the backend's own builder, never with the default `F5TTS_v1_Base` config (T1):

```python
from pathlib import Path
from f5_tts.infer.utils_infer import load_vocoder, preprocess_ref_audio_text
from mlops_backend.tts import build_model, load_weights, pick_state_dict, read_weights

ckpt = Path("/srv/mlops/runs/r-238b721e/export/f5-ckpt")
model = build_model(ckpt / "vocab.txt")                       # MODEL_CFG: pe_attn_head=1, text_mask_padding=False
load_weights(model, pick_state_dict(read_weights(ckpt / "model.safetensors")))
model = model.to("cuda").eval()
vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device="cuda")
ref_audio, ref_text = preprocess_ref_audio_text(str(ckpt / "refs/Farhan.wav"),
                                                (ckpt / "refs/Farhan.txt").read_text(encoding="utf-8"))
```

## Pipeline these rules apply to

```
LLM reply text
  -> bn_normalize(mode="tts") + dashes to commas            (T2)
  -> sentence split on । ? ! and closing quotes             (T3)
  -> per sentence: infer_process with extra length,
     trailing silence trimmed, pause appended                (T5, T6)
  -> RealtimeTTS TextToAudioStream (custom engine) -> speaker
```

F5 is not a streaming model. It generates one sentence at a time as a whole, so the first audio arrives after the
whole first sentence has been generated (T9).

## Summary of required settings

| Setting | Stock value | Required value | Fixes |
|---|---|---|---|
| DiT `pe_attn_head` | None (v1: rotary on all heads) | **1** | T1: model loads cleanly but speaks garble |
| DiT `text_mask_padding` | True (v1) | **False** | T1: same pre-v1 recipe |
| Text before synthesis | raw | **`bn_normalize(mode="tts")`, then en/em dash to `, `** | T2: digits, symbols and dashes read wrongly |
| Sentence split | `chunk_text` splits on ASCII `.` only | **split on `।`, `?`, `!` (and stacked runs, closing quotes)** | T3: whole paragraphs in one generation |
| Weights | any key in the checkpoint | **EMA weights, run's own `vocab.txt`** | T4 |
| Output length per sentence | upstream estimate (no tail room) | **estimate + 0.6 s, trailing silence trimmed to 0.25 s** | T5: sentences end mid-breath |
| Pause between sentences | 0 (RealtimeTTS `sentence_silence_duration=0`, plain concatenation) | **0.2 s** after each sentence | T6: sentences run into each other |
| Reference clip | any | **6 to 12 s, one speaker, exact transcript, ends in a full stop and a pause** | T7 |
| f5-tts version | any | **pin 1.1.22**; re-run the checks after any upgrade | T5 copies its duration formula |

The constants are in `mlops_backend/tts.py`: `TAIL_PAD_S = 0.6`, `TAIL_KEEP_S = 0.25`, `SENTENCE_GAP_S = 0.2`,
`SILENCE_DB = -35`.

## T1. The model loads cleanly but speaks garble

**Symptom.** Base IndicF5 and every fine-tune spoke garbled Bangla: wrong syllables, words that do not exist.
Nothing failed at load time: no missing keys, no shape errors.

**Cause.** IndicF5 is a pre-v1 F5 checkpoint (`F5TTS_Base`). It applies rotary position encoding to attention head 0
only and does not mask text padding. f5-tts 1.x defaults to `F5TTS_v1_Base` behaviour: rotary on all heads
(`pe_attn_head=None`) and `text_mask_padding=True`. Neither setting changes a weight shape, so the checkpoint loads
without error into a model that runs it with the wrong attention.

**Evidence.** On 3 Bangla sentences, base IndicF5 had a Whisper-bn character error rate of 1.02 with the v1 settings
and 0.05 with the fix.

**Fix.** Build the DiT exactly as upstream `configs/F5TTS_Base.yaml`:

```python
MODEL_CFG = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4,
                 text_mask_padding=False, pe_attn_head=1)
```

Training, eval and the playground all build the model from this one `MODEL_CFG`. The test
`test_model_cfg_matches_upstream_legacy_f5tts_base` pins it to the upstream file. The fix applies to training as well
as inference. Any run trained before it learned the wrong layout and is invalid.

**Cost.** None.

## T2. Text normalization

**Symptom.** Digits, dates, times, currency and percentages are read wrongly or skipped. En and em dashes produce
noise.

**Cause.**
- The model was trained on spoken-form text, so it has no reading for `৳৫০০` or `১২:৩০`.
- IndicF5's vocab has no U+2013 or U+2014. A dash becomes a new, untrained embedding row.

**Fix.** Run every text through `f5_text()` both in training-data preparation and at inference. It applies
`bn_normalize(text, mode="tts")`:
- Unicode NFC, with zero-width characters removed.
- Quotes unified, and `|` mapped to `।`.
- Latin digits mapped to Bangla digits.
- Numbers, `dd/mm/yyyy` dates, `hh:mm` times, `৳` amounts and `%` written out as Bangla words.
- Thousands commas removed.

It then turns each en or em dash into `, ` (a spoken pause).

Prepared training data records `bn_normalize_version`, and the f5-arrow prep spec is version 2. A change to the
normalizer must bump them, so that cached data is rebuilt.

**Check the vocab when the text source changes.** Every character the bot can send must be in `vocab.txt`. The run's
vocab is identical to IndicF5's 2546 entries, including the nukta U+09BC and the composed `য়` U+09DF.

## T3. Sentence splitting

**Symptom.** Long replies come out rushed or garbled, and their prosody drifts.

**Cause.**
- F5's `chunk_text` splits only on ASCII punctuation. A Bangla paragraph separated by `।` reaches the model as one
  chunk.
- The model was trained on single clips of 2 to 15 s. It does best with one sentence per generation.

**Fix.** Split before synthesis and generate one sentence per `infer_process` call.
- **Eval:** `split_sentences` splits after each `।`.
- **Voice bot:** use `tts-playground/textsplit.split`. It also splits on `?` and `!`, keeps stacked terminators
  (`?!`, `।।`) and closing quotes with their sentence, and splits on `.` only when whitespace follows, so `৩.৫`
  stays whole.
- **RealtimeTTS:** pass the splitter as `tokenize_sentences=textsplit.split` with `minimum_sentence_length=10`,
  `fast_sentence_fragment=False` and `force_first_fragment_after_words=30` (see `PLAY_KWARGS` in
  `tts-playground/speak.py`).

## T4. Weights and vocab

**Fix.**
- **Use the EMA weights.** `pick_state_dict` prefers `ema_model_state_dict` and strips the `ema_model.` and
  wrapper prefixes. The exported `model.safetensors` already holds only the EMA weights.
- **Use the run's own `vocab.txt`.** Row i of the text embedding is the i-th vocab line. Another vocab file maps
  characters to the wrong embeddings.
- **Load strictly.** `load_weights` raises on any missing or unexpected key apart from the mel buffers.
- **Hub weights.** The `ai4bharat/IndicF5` repo is gated and ships its DiT weights inside a `trust_remote_code`
  wrapper. `hub_files` finds the raw weights with `list_repo_files`. Load them with `build_model`, not the wrapper.

## T5. Sentence endings sound unfinished ("as if it wants to keep talking")

**Symptom.** Sentences stop right at the last syllable, without the falling pitch and breath that end a spoken
sentence. Listeners hear a speaker who is about to continue.

**Cause.**
- **F5 has no end-of-speech token.** It fills exactly the duration it is given, and it learns from the training
  clips what the last frames of that duration sound like.
- **Upstream gives no room for a pause.** It estimates the total duration as reference frames plus the reference's
  frames-per-UTF-8-byte times the new text's bytes, so nothing is left after the last word.
- **The training clips end tight.** Measured on 300 clips of `tts-farhan-dataset@v2`: median trailing silence
  220 ms, 33% under 50 ms, and 23% still loud in the last 100 ms (cut mid-word or mid-breath).
- **The output copies that.** Of the 20 training-8 eval samples, 75% ended with under 50 ms of silence (median
  20 ms).

**Fix.** Give each sentence 0.6 s more than upstream's estimate. Then trim the trailing silence to 0.25 s after the
last 20 ms frame within 35 dB of the peak, so a sentence that did not need the room gets no long gap:

```python
from mlops_backend.tts import synth_sentence   # default_duration_s + TAIL_PAD_S, infer_process, trim_tail
wave = synth_sentence(model, vocoder, ref_audio, ref_text, sentence, "cuda", nfe_step=32)
```

`default_duration_s` copies f5-tts 1.1.22's formula from `infer_batch_process`:
- the reference is resampled to 24 kHz, hop 256;
- one space is appended to the reference text when its last character is ASCII;
- speed 0.3 is used for texts under 10 bytes.

If `chunk_text` still splits a very long sentence, f5-tts shares the extra length among the chunks by byte count.

**Evidence.** Listened A/B on training-8, 5 eval texts with 2 to 7 sentences each, same seed and reference:

| Text | Trailing silence, stock | +0.4 s | +0.8 s | +0.6 s (shipped) |
|---|---|---|---|---|
| s1 | 160 ms | 60 ms | 0 ms | 220 ms |
| s2 | 40 ms | 40 ms | 120 ms | 60 ms |
| s3 | 0 ms, still loud | 60 ms | 300 ms | 180 ms |
| s4 | 20 ms | 60 ms | 240 ms | 80 ms |
| s5 | 100 ms | 100 ms | 40 ms | 0 ms |

+0.8 s sounded clearly better than stock, and +0.6 s was chosen as the balance. The numbers show the limit: in some
sentences the model fills the extra time with more speech instead of a pause, because the training data taught it
to (T8). This reduces the problem but does not remove it.

**Cost.** About 0.6 s more mel frames per sentence. Generation time scales with reference plus output length, so
with a 10.5 s reference that is roughly 4% more compute per sentence. This has not been measured separately.

## T6. Sentences run into each other

**Symptom.** In multi-sentence replies, each sentence starts the instant the previous one stops.

**Cause.**
- Eval generated each sentence separately and concatenated the waves with no gap.
- The playground's RealtimeTTS runs with `sentence_silence_duration=0`.
- Combined with T5, every sentence boundary sounded like a mid-sentence join.

**Fix.** Put 0.2 s of silence after each sentence, on top of the 0.25 s tail that T5 keeps:
- **Eval:** `join_sentences` puts the gap between sentences.
- **RealtimeTTS:** the engine gets one sentence per call, so `worker_f5.py` appends the gap to each sentence it
  emits. Do the same in the voice bot's engine and leave `sentence_silence_duration=0`, so the pause is not added
  twice.

## T7. The reference clip

F5 is zero-shot conditioned: every generation continues the reference clip. The model copies the clip's voice,
tempo, loudness and recording quality.

**Rules:**
- **One speaker, clean audio, 6 to 12 s.** The reference is part of every generation, so a longer clip costs
  compute on every sentence.
- **The transcript must match the audio exactly.** The speaking rate in T5's length estimate comes from it.
- **End on a finished sentence and at least 0.3 s of silence.** A reference that ends tight teaches the same tight
  ending as T5.
- **Never over 12 s.** F5's `preprocess_ref_audio_text` cuts a longer clip to 12 s (at a silence if it finds one,
  else hard) but keeps the whole transcript. The text then describes audio that is not there, and every generation
  is garbled. Seen on `r-8561459d` (training-12, `tts-farhan-dataset@v5`): its export shipped an 18.35 s reference
  and sounded far worse than `r-75b415a9`. With `r-75b415a9`'s 8.3 s reference the same weights sounded fine, so the
  export's `refs/Farhan.*` was replaced by that clip (the 18 s one is kept in `r-8561459d/refs.orig-18s/`).
- **How exports pick it** (`backend/app/core/tts_refs.py` `pick_reference`, F5 prepare spec version 3): per speaker,
  the training clips of 6-12 s whose text ends in `।?!.`, closest to 9 s first; the first of those with at least
  0.3 s of trailing silence (35 dB under the clip peak) wins. With none, a warning and the best by length. Before
  this, the median-duration clip was taken, which v4/v5's 15-30 s clips turned into an 18 s reference.
- The playground shows each dataset voice's length and warns for an F5 reference over 12 s.
- **Normalize the transcript with `f5_text`** like any other text. `preprocess_ref_audio_text` adds `. ` at the end.

## T8. Training data: the root cause of T5 and of the early garble

**Dataset v1** (`23efb5119d93367b`):
- 39% of the audio was in clips cut at the 15 s length cap, with speech continuing after the label ends.
- 106 labels ended in `--`.
- The model learned to speak words that were not in the text, which sounded like gibberish.
- Labels of clips under 13 s were accurate.

**Dataset v2** (`bd35df481e9f4e89`, 1396 train clips, 75 val, 4.00 h, mean clip 10.5 s) removed the mismatched clips.
It still has these problems:
- **Endings:** see T5 for the measured numbers.
- **Labels:** 200 of 1396 do not end in `।`, `?` or `!`, and 14 end in `-`.
- **Misused `।`:** at least 57 end in `।` after a word that leaves the thought open (`যে।`, `এবং।`, `যখন।`, …).
  For example `…এইরকম ইমেল যখন আমি পাই যে।`. The model should learn that `।` means a falling end; these labels teach
  the opposite.

**Rules for the next dataset (v3):**
- Cut clips only at pauses of at least 250 ms, and keep about 200 ms of silence after the last word.
- Re-cut or drop clips that end while the speaker is still voiced. Padding silence does not fix a clip cut mid-word.
- Pad clips with under 150 ms of trailing silence to 200 to 300 ms.
- Use `।` only where the sentence really ends. Use `,` or no punctuation for a cut mid-thought. Better still, split
  on sentence boundaries instead of a length cap.
- Keep clips at 15 s or less. Check that the label covers all the audio and nothing more.

After v3, continue from the current checkpoint: the voice is already learned.

**Dataset v3** (`73745bb60571191a`, built 2026-12-01 for Chatterbox; rules in
`/srv/mlops/import/tts-farhan-v3/curation.json`). Measuring all of v2 showed it still had 436 clips (28%) at the
15 s cap, 86% of them still voiced at the cut. v3 keeps 1020 of 1549 clips (2.45 h; train 914, val 54, test 52):
- dropped 343 cap clips still voiced or with under 0.1 s of trailing silence, 120 labels ending in `-`, `--` or
  `...`, and 66 other clips still voiced in the last 100 ms;
- padded 248 endings with under 0.2 s of trailing silence to 0.25 s of digital silence;
- turned 38 final `।` after an open word (`যে`, `কারণ`, `এবং`, ...) into `,`.
Not done yet: re-cutting the dropped cap clips at their last real sentence end (needs ASR word timestamps), which
would recover up to ~1.5 h.

## T9. Latency in a voice bot

Measured in `tts-playground` (RTX 5090, nfe 32, 10.5 s reference, before T5):
- **First audio:** 1.2 to 1.8 s after the text arrives. This is the time to generate the whole first sentence.
- **Real-time factor:** 0.36 to 0.43 on 17 to 24 s replies.
- **CosyVoice3, for comparison:** first audio 2.2 to 2.3 s, real-time factor 0.78 to 1.5.

Because F5 is not streaming, first-audio latency grows with the length of the first sentence. In the voice bot:
- **Keep the model loaded.** Loading takes minutes.
- **Keep the first fragment short.** Use RealtimeTTS `force_first_fragment_after_words` or have the LLM open with a
  short sentence.
- **Feed sentences as the LLM produces them**, so later sentences generate while earlier ones play.
- **`nfe_step` trades quality for speed.** Voice agent default 16 since 2026-12-17: Whisper CER 0.016 at both 32
  and 16 steps on r-30a9e238 (3 voices x 10 texts), and the user heard no difference. 8 steps: CER 0.022 (Farhan 0.04).
- **Run the DiT in bf16 under `torch.compile`** (`tts-playground/worker_f5.py`, `F5_FAST`, per-request `fast`).
  Measured 2026-12-17 on the RTX 5090, short refs, first audio per sentence:

  | Setting | First audio | CER |
  |---|---|---|
  | fp32 eager, 32 steps (old) | 650-970 ms | 0.015 |
  | fp32 eager, 16 steps | 290-470 ms | 0.012 |
  | bf16 + compile, 32 steps | 210-385 ms | 0.015 |
  | bf16 + compile, 16 steps | 110-205 ms | 0.015 |

  Rules learned:
  - Cast only the transformer's parameters, and hide them from the CFM. `CFM.sample` builds the ODE state and
    timesteps in the dtype of its first parameter; in bf16 the sway-sampled timesteps collapse
    (`t must be strictly increasing`). Keep buffers (rotary frequencies) in fp32.
  - **fp16 garbles** (CER above 1.0): overflow. Use bf16.
  - bf16 without compile is not faster than fp32: the model is small and launch-bound.
  - **Quantisation does not pay.** torchao int8 weight-only without compile is 2x slower, int8 dynamic 10x slower;
    int8 + compile only matches bf16 + compile; fp8 (PerRow) fails under autocast.
  - **Recompiles stall a sentence for 15 s to 4 min.** Two causes: inductor's matmul shape padding adds a guard at
    512 frames (set `torch._inductor.config.shape_padding = False`), and a warm-up under `no_grad` while
    `infer_process` runs under `inference_mode` (warm up under `inference_mode`). With both fixed, one warm-up over
    a short and a long text covers 1-70 words with zero recompiles.
  - Warm-up costs about 60-75 s on a cold compile cache and about 8-11 s with it; keep `TORCHINDUCTOR_CACHE_DIR` on a
    disk that survives a reboot. The fp32 transformer stays loaded beside the bf16 copy (+~0.7 GB) for A/B.
- **Keep the first fragment short.** RealtimeTTS `force_first_fragment_after_words` (voice agent
  `TTS_FIRST_FRAGMENT_WORDS`, 30 on the VM) still bounds first audio for a long first sentence.

If the engine runs in a worker subprocess that talks over stdout, redirect file descriptor 1 at the OS level before
loading torch. Otherwise native libraries can write into the frame stream; see `tts-playground/worker.py`.

## Required checks after an upgrade or a model change

1. **Attention layout (T1).** Generate 3 known sentences and transcribe them with a Bangla Whisper. CER must be
   about 0.05; values near 1.0 mean garble. Run `test_model_cfg_matches_upstream_legacy_f5tts_base`.
2. **Duration formula (T5).** After an f5-tts upgrade, compare `infer_batch_process`'s duration code with
   `default_duration_s`, and re-run `test_default_duration_matches_upstream_formula`.
3. **Endings (T5, T6).** Generate a reply of 3 or more sentences and listen to every sentence boundary and to the
   end. Measure trailing silence: most sentences should end with 50 to 250 ms of silence, not under 20 ms.
4. **Vocab (T2, T4).** Every character in the bot's possible output after `f5_text` must be in `vocab.txt`.
5. **Latency (T9).** First audio for a short first sentence must stay under about 2 s on the deployment GPU (with
   the fast path: about 0.2 s). Run a few dozen sentences of different lengths with `TORCH_LOGS=recompiles` after the
   warm-up: there must be no recompiles.

## What not to rely on

- **Runs `r-9672ca6a` and `r-2299159f`.** Both were trained before the T1 fix, and `r-9672ca6a` also on the v1
  labels.
- **`F5TTS_v1_Base` or the f5-tts CLI defaults** for IndicF5 checkpoints (T1).
- **The eval metrics as a quality signal.** They are only RTF. Listen to the samples.
- **More epochs on v2 to fix the endings.** Training-7's loss was flat at the end (0.636 to 0.629 over its last
  5000 updates). The endings come from the data (T8) and from the duration estimate (T5), not from too little
  training.
- **Padding alone.** T5 reduces the abrupt endings; the clean fix is the v3 data in T8.
