# Handoff: IndicF5 sentence endings + run delete (2026-12-01)

Context for a Claude coding session on the VM (`xr23@10.112.145.130`, repo `~/Projects/BanglaVoiceBotFineTuned`,
RTX 5090). Read this first, then `model-specification/TTS/indicf5-specs.md`. The spec is the durable record of every
TTS problem and fix. Keep it updated: the user will build a LocalVoiceAgent-style voice bot from it later and does
not want to rediscover these problems.

## The user's problem

After fine-tuning IndicF5 on the Farhan voice (dataset `tts-farhan-dataset@v2`), quality "improved a lot", but
**sentence endings don't sound like endings, as if the model is trying to say more**. The user asked whether this
comes from the dataset, where many clips are cut off abruptly.

## Diagnosis: yes, mostly the data, plus how F5 picks the output length

1. **F5 has no end-of-speech token.** It fills exactly the duration it is given, and learns from the training clips
   what the last frames sound like.
2. **Upstream gives no room for a pause.** It estimates the duration from the reference clip's bytes-per-second and
   adds nothing after the last word (`f5_tts/infer/utils_infer.py` `infer_batch_process`).
3. **Dataset v2 endings are tight.** 300 random train clips:
   - median trailing silence 220 ms;
   - 33% under 50 ms;
   - 23% still loud in the last 100 ms (cut mid-word or mid-breath).
4. **The model copies this.** 20 eval samples of training-8: 75% end with under 50 ms of silence, median 20 ms.
5. **Labels.**
   - 200 of 1396 don't end in `।`, `?` or `!` (14 end in `-`).
   - At least 57 end in `।` after a word that leaves the thought open (`যে।`, `এবং।`, `যখন।`). The model learns
     that `।` doesn't mean a falling end.
6. **Sentences were joined with no pause.**
   - Eval synthesized each sentence and concatenated them with no gap.
   - The playground's RealtimeTTS runs with `sentence_silence_duration=0`.
   - So every sentence boundary sounded unfinished too.
7. **The reference clip ends tight.** `refs/Farhan.wav` (10.5 s) has only 40 ms of silence after `…রাখার জন্য।`.

## What was tried

An A/B listening test on the training-8 final checkpoint, with 5 eval texts of 2 to 7 sentences each, the same seed
and the same reference. Each text was rendered as stock, +0.4 s, +0.8 s and later +0.6 s of extra length per
sentence, with trailing silence trimmed to 0.25 s and a 0.2 s pause between sentences.
- The user: **+0.8 s sounds better**; they asked for +0.6 s as the balance.
- The numbers: padding helps but doesn't solve it. In some sentences the model fills the extra time with more
  speech instead of a pause.
- Throwaway scripts and wavs: `~/f5_end_test/` on the VM (`sN_AB.wav` plays stock, then +0.6, then +0.8;
  `report.json`).

## What was changed (committed to main)

**F5 sentence endings** (`backend/workers/backends/f5/mlops_backend/tts.py`):
- Constants: `TAIL_PAD_S = 0.6`, `TAIL_KEEP_S = 0.25`, `SENTENCE_GAP_S = 0.2`, `SILENCE_DB = -35`.
- `default_duration_s(ref_frames, ref_sr, ref_text, gen_text)` copies f5-tts 1.1.22's duration formula. Re-check it
  after any f5-tts upgrade.
- `trim_tail(wave)`: cuts trailing silence to 0.25 s after the last frame within 35 dB of the peak.
- `synth_sentence(model, vocoder, ref_audio, ref_text, text, device, tail_pad_s=0.6, **infer_kwargs)`: calls
  `infer_process` with `fix_duration = default + 0.6`, then `trim_tail`.
- `join_sentences(waves)`: 0.2 s gap between sentences.
- `make_synthesizer` (eval) uses these.
- `f5_baseline_key` now includes the tail and gap settings, so cached baselines are recomputed.
- `tts-playground/worker_f5.py` uses `synth_sentence` and appends the 0.2 s gap to each sentence (RealtimeTTS
  joins sentences with no gap).
- Tests: 7 new in `backend/workers/backends/f5/tests/test_tts.py`.

**Spec:** `model-specification/TTS/indicf5-specs.md`, sections T1 to T9:
- T1: the garble fix (`pe_attn_head=1`, `text_mask_padding=False`).
- T2: normalization.
- T3: sentence split.
- T4: EMA weights and vocab.
- T5 and T6: endings and the pause between sentences.
- T7: the reference clip.
- T8: dataset rules for v3.
- T9: latency in a voice bot.

**Recipe:** `recipes/training-8-indicf5-tts-farhan-clean-cont.yaml`, the run that produced `r-238b721e`.

**Run delete** (separate commit):
- `DELETE /api/runs/{id}` now accepts `done` runs too (`DELETABLE = TERMINAL`), and removes the run dir including
  its model.
- It still refuses queued or training runs, a run another run warm-starts from, and a run a registered model
  points at.
- The Runs page has a trash-can Delete button on every row, disabled while a run is active, with a confirm prompt
  that mentions the model. The run detail page shows Delete for every finished run.
- Shared helpers: `frontend/src/lib/run-delete.ts` (`deleteRunPrompt`) and `isTerminal` / `TERMINAL_STATES` in
  `frontend/src/lib/types.ts`.

## State of the runs (all on the VM under `/srv/mlops/runs`)

| Run | Recipe | Notes |
|---|---|---|
| `r-9672ca6a` | training-5 (dataset v1) | invalid: trained before the T1 attention fix, labels mismatched |
| `r-2299159f` | training-6 (v2, 30 epochs) | invalid: trained before the T1 fix |
| `r-ac60368d` | training-7 (v2, 100 epochs, lr 1e-5) | good; the parent of training-8, so it can't be deleted while training-8 exists |
| `r-238b721e` | training-8 (continued from r-ac60368d final, lr 5e-6, 40 epochs) | **best**; keeps checkpoints update-1000 to 6000 and 6080 |

Training-8's own `eval/` samples were made before the endings fix, so they still end abruptly. Re-run eval, or use
the playground, to hear the fix.

## To do on the VM after `git pull`

1. **Restart the platform API and frontend**, so the run-delete change is live. Check how they're started on this
   VM; ask the user if unsure.
2. **Restart the TTS playground** (`tts-playground/run.sh`). The running worker imported the old `mlops_backend.tts`;
   reloading the model is not enough.
3. **Run the tests:**
   - `bash scripts/test_backend.sh f5`, or from `backend/workers/backends/f5`:
     `.venv/bin/python -m pytest -q -m "not heavy" tests --confcutdir .`
   - The playground: `cd tts-playground && .venv/bin/python -m pytest -q`.
4. **GPU rule:** ask the user before any GPU job; the GPU is often busy.

## Open items: what to discuss or do next with the user

The user says the endings are better but **still not perfect**, and wants to discuss further changes. Candidates,
cheapest first:
1. **A better reference clip (T7).**
   - Pick a 6 to 12 s Farhan clip with an exact transcript that ends on a full stop followed by at least 0.3 s of
     silence.
   - The current clip comes from `pick_reference` (the median-duration clip) and ends with 40 ms of silence.
   - Could add a rule to `pick_reference` (prefer clips with trailing silence of 0.3 s or more and a terminal
     `।`/`?`/`!`), or let the user choose.
2. **Dataset v3 (T8).**
   - Re-cut only at pauses of 250 ms or more, keeping about 200 ms of silence after the last word.
   - Drop or re-cut the roughly 23% of clips that end voiced.
   - Pad clips with under 150 ms of trailing silence to 200 to 300 ms.
   - Fix the labels: `।` only at real sentence ends; `,` or nothing for mid-thought cuts.
   - Then continue training from `r-238b721e` final.
   - Clips come from the Windows `youtube-tts-dataset` builder; its segmentation rules are the real fix.
   - A script could sort the v2 clips into "pad", "re-cut" and "ok" lists. It was offered and not yet written.
3. **Tuning.** `TAIL_PAD_S` (0.6 now), `TAIL_KEEP_S`, `SENTENCE_GAP_S` and `nfe_step` (32). Listen to any change
   before keeping it.
4. **Record the model architecture** (`MODEL_CFG`, including `pe_attn_head`) in each run's
   `training_config.json`. Today nothing proves which runs trained with the T1 fix.

Measuring tool, from the analysis: trailing silence is the time after the last 20 ms frame within 35 dB of the
peak. The `tail()` helper in `~/f5_end_test` scripts (or `mlops_backend.tts.trim_tail`'s logic) does it. Dataset v2
files: `/srv/mlops/data/datasets/tts-farhan-dataset/bd35df481e9f4e89/files/<manifest.file>`; the manifest is
`manifest.parquet` with columns `file`, `text`, `duration_s`, `split` and `speaker`.
