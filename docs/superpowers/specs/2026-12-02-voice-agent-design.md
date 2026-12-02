# Bangla voice agent (LocalVoiceAgent port) — design

- **Date:** 2026-12-02
- **Branch:** `feat/voice-agent` (worktree `.claude/worktrees/voice-agent`)
- **Reference project:** `C:\Users\BS23-DESKTOP-00038\Projects\LocalVoiceAgent`, branch `feat/call-UI-integration`,
  commit `19f8d29d0144097d1441fb90a596cd783dc6e9b3` (2026-11-25). It contains v1 (voice bot), v2 (model switching,
  benchmarks), v3 (RAG, barge-in), v4 (speaker diarization) and the `/call` page. LocalVoiceAgent itself is not modified.
- **Replaces:** §8 "Voice call" of `2026-11-23-bangla-voice-mlops-design.md` (that section planned a port into the
  Next.js platform; the user chose a standalone app instead).
- **Model facts this design applies:** `model-specification/STT/whisper-specs.md` (P1–P7),
  `model-specification/TTS/indicf5-specs.md` (T1–T9), `model-specification/TTS/chatterbox-specs.md` (inference settings).

## 1. Goal

The same local voice bot as LocalVoiceAgent — browser mic → STT → LLM → TTS → browser, with per-stage timing — but
speaking Bangla with the models this platform fine-tunes. The STT and TTS pipelines (RealtimeSTT recorder and
endpointing, RealtimeTTS `TextToAudioStream`) are the reference's, so turn latency can be compared with the reference's
`logs/turns.jsonl` span by span. Everything the reference has at `19f8d29` is carried over: model switching without a
restart, RAG, barge-in, speaker diarization, the playground page, the `/call` page, the latency log and report, and the
benchmark tools.

### Decisions (2026-12-02, with the user)

| Topic | Decision | Reason |
|---|---|---|
| Where it lives | Standalone `voice-agent/` in this repo, copied from the reference, with Bangla adapters beside the copied code | Fewest changes to the reference, so latency differences come from the models, not from new code |
| Where it runs | The VM only (Ubuntu 24.04, RTX 5090). Browser audio over the SSH tunnel | The whole project except `youtube-tts-dataset` runs on the VM |
| Language | Bangla only. STT forced to `bn`, Bangla system prompt, `bn_normalize` before TTS | The fine-tuned TTS models cannot read Latin script |
| Realtime STT | None for now (`STT_REALTIME=off`). Barge-in `onset` mode only; `words` greyed out | `nemotron-rt` is English only; no Bangla streaming model exists yet. A future one is a catalog entry |
| Whisper fixes | P1–P6 always on, and **P7 streaming always on** (no toggle) | P1–P4 fix the cut-off sentences; P7 removes the whole-turn decode from the latency |
| Catalog | Bangla only, none of the reference's English entries. Base entries + every finished run under `/srv/mlops/runs` with a deployable export, with a Rescan button | Same model discovery as the playgrounds |
| TTS families | IndicF5, Chatterbox Bangla, CosyVoice3 (both CosyVoice models) | All three families the platform trains |
| LLM | `unsloth/Qwen3.5-9B-GGUF:Q4_K_M` via llama-server in Docker, as in the reference; any GGUF through `LLAMA_HF_REPO` | Same LLM as the reference. Its Bangla quality is unmeasured (see §6) |

### Success criteria

1. A Bangla voice turn works end to end on the VM through the tunnel, and its `turns.jsonl` record has every span set.
2. Model switching (STT, TTS, reference voice) works from the UI without a restart.
3. Barge-in (`off`, `onset`), diarization (each latency mode) and RAG work as in the reference.
4. Long Bangla turns (15–25 s) are transcribed without cuts: the P1–P4 checks pass.
5. All reference tests ported, plus the new `bn/` tests, pass with no GPU, network or models.
6. `latency_report` groups turns by `stt_model`, `tts_model`, `barge_in_mode`, `diarization` and compares with the
   reference's logs.

### Non-goals

- English or code-switched (Bangla + English in Latin script) conversation.
- A Bangla realtime STT model (future work: Bangla Nemotron, see memory `bangla-stt-latency-design`).
- Qwen3-ASR or NeMo STT runs in the bot (they are not faster-whisper models; later).
- Runs without an export (the playgrounds convert those on the fly; the bot does not).
- Integration with the platform's database, GPU lock or Next.js UI.
- Server audio mode (`AUDIO_IO=server`); the reference already rejects it on Linux. Its code is kept unchanged.

## 2. Layout and runtime

```
voice-agent/
  PORTED.md               source commit + every edit made to a copied file, with the reason
  README.md               setup, run, SSH tunnel, VM checks
  .env.example            Bangla defaults (§7)
  catalog.toml            5 base entries (§5.4)
  scripts/                setup_venv.sh, dev.sh, test.sh, check_vm.sh, build_llama_image.sh (copied, adapted)
  bench/                  reference bench tools' data, Bangla sentences/prompts
  server/
    pyproject.toml
    voicebot/             copied from LVA 19f8d29 (session, timing, speech_filter, audio_io, diarizer, rag/,
                          llm/, catalog, latency_report, bench/, web, …)
    voicebot/bn/          new: whisper_fixes.py (P1–P6), stream.py (P7), runs.py (run scanner),
                          tts_worker.py (WorkerEngine glue), text.py (TTS text prep), llm_check.py
    tests/                copied tests + tests for bn/
  web/                    copied React/Vite UI incl. /call
```

- **One server venv** (`voice-agent/.venv`, uv): Python 3.12, `torch==2.7.1+cu128`, faster-whisper **1.2.1** and
  ctranslate2 **4.9.1** pinned (P1 depends on their internals), RealtimeSTT and RealtimeTTS as pinned git dependencies
  from the user's LocalVoiceAgent fork at `fd6bb52258a3154a20d75249ee803dcd99dc3df7` — the commit the playgrounds pin;
  the vendored directories are identical at `19f8d29`. The 1000 vendored files are not copied again.
- **TTS models never load in the server process.** Each runs as a worker subprocess inside its backend venv
  (`backend/workers/backends/{f5,chatterbox,cosyvoice}`), as in `tts-playground`.
- **Ports (configurable in `.env`):** API **8020**, Vite dev server **5180**, llama-server **8091** in container
  `voice-agent-llama`. The platform holds 8000, 3000, 5000; the playgrounds 7860 and 7862.
- **GPU:** about 7 GB LLM + 1.6 GB Whisper + 2–4 GB TTS + the diarizer. The bot does not take the platform's GPU lock.
  Every turn records GPU memory used and utilisation, so turns slowed by a training run can be spotted.
- **Copied code:** a copied file is edited only where a hook is unavoidable; each edit is listed in `PORTED.md`.

## 3. STT path

```
browser mic -> RealtimeSTT AudioToTextRecorder (silero VAD, turn end after post_speech_silence_duration 0.6 s)
            -> P7 TurnStreamer decodes chunks during speech -> at turn end only the rest is decoded
            -> faster-whisper BatchedInferencePipeline, patched with P1–P4 -> Bangla text
            -> session (noise filter, diarization check, LLM)
```

**Recorder:** `language="bn"` (the reference hard-codes `"en"`; it becomes a per-entry catalog field `language`,
default `bn`), `ensure_sentence_ends_with_period=False` (P5), beam 5, batch 16, compute type float16,
`post_speech_silence_duration` 0.6 s.

**Fixes (always on), ported from `stt-playground/whisper_chunking.py` and `live_stream.py`:**

| Fix | Applied as |
|---|---|
| P1 | `WhisperModel.max_length = 880` after construction, patched at import of the module that builds the recorder, so it also runs in RealtimeSTT's spawned child (CTranslate2 then allows 440 new tokens) |
| P2 | Decode windows of at most 10 s built from silero VAD regions (`min_silence_duration_ms=160`, `speech_pad_ms=400`), split at pauses, sent as `clip_timestamps` in one batched call |
| P3 | Unbroken speech over 10 s: cut at the quietest 20 ms frame in the last 2 s, next window starts 1 s earlier, duplicate run of up to 8 words removed (fuzzy ratio ≥ 0.75) |
| P4 | A window with ≥ cap − 2 tokens, or ≥ 2.5 s long with < 12 tokens/s, is re-decoded as 5 s sub-windows; the retry wins if it has more tokens and compression ratio ≤ 2.4 |
| P5 | No added period; the raw text is logged before the noise filter |
| P6 | Each turn's audio is written to `logs/audio/<turn>.wav`; the window plan, forced splits, retries and settings (`whisper_max_length`, `window_s`) go into the turn record |
| P7 | While a turn is recorded, a thread reads the recorder's frames every 100 ms and commits a chunk at a 0.3 s pause after ≥ 1.5 s of audio (pause capped at 75 % of the turn-end silence), or after 10 s without a pause (quietest-point cut, 1 s overlap, P3 duplicate removal, plus the partial-word comparison from whisper-specs P7). Chunks are decoded by the recorder's own engine (`perform_final_transcription(audio_bytes=…)`), so no second model copy. Chunk periods are stripped (P5) |

**Hook into the copied session:** in `session._listen_loop`, `recorder.text()` becomes `stream.text(recorder)` =
`wait_audio()`, wait for a chunk decode in flight, decode the uncommitted rest (skipped when VAD finds no speech in
it), join. The streamer starts from `on_recording_start`, chained onto the callbacks barge-in and diarization already
use. Both edits go in `PORTED.md`.

**With barge-in and diarization:** speech that interrupts the bot is recorded by the same recorder and streamed the
same way. The speaker check runs on the finished turn as in the reference; a turn rejected as another speaker discards
its chunk texts.

**Failures (fail open):** a chunk that fails to decode is decoded again in the flush. If the streamer itself fails, the
turn falls back to the reference's whole-turn `recorder.transcribe()`. Both are logged in the turn record.

**Timing:** the reference's marks are unchanged (`speech_end`, `endpoint`, `stt_start`, `stt_end`). `stt_ms` becomes the
time after the endpoint (flush wait + flush decode). New fields: `stt_model`, `stt_chunks` (start, end, reason, decode
ms, text), `stt_flush_wait_ms`, `stt_flush_decode_ms`, `stt_windows`, `stt_retries`, `stt_fallback`.

## 4. TTS path

```
LLM tokens -> speech_filter (reference) -> bn_normalize(mode="tts") (+ en/em dash -> ", " for F5: f5_text)
           -> RealtimeTTS TextToAudioStream -> WorkerEngine -> worker subprocess in backend venv -> PCM -> browser
```

**Stream settings** (`tts-playground/speak.py` `PLAY_KWARGS`, which match the reference's `.env` defaults):
`minimum_sentence_length=10`, `fast_sentence_fragment=False`, `force_first_fragment_after_words=30`,
`sentence_silence_duration=0`, `tokenize_sentences=textsplit.split` (splits on `।`, `?`, `!`, keeps stacked marks and
closing quotes, splits on `.` only before whitespace), `muted=True` in browser mode.

**Engine:** the existing `tts-playground` worker scripts (`worker_f5.py`, `worker_chatterbox.py`,
`worker_cosyvoice.py`) run unchanged through the playground's `WorkerEngine`, `WorkerClient` and frame protocol, so the
playground's measurements carry over and a worker fix reaches both. Workers redirect fd 1 before loading torch (T9).

| Family | Settings |
|---|---|
| IndicF5 | `synth_sentence`: `MODEL_CFG` with `pe_attn_head=1`, `text_mask_padding=False` (T1); EMA weights and the run's own `vocab.txt` (T4); +0.6 s length, tail trimmed to 0.25 s (T5); 0.2 s pause appended per sentence (T6); `nfe_step` 32, editable |
| Chatterbox | `generate()` defaults: exaggeration 0.5, cfg_weight 0.5, temperature 0.8 (repetition_penalty 1.2, min_p 0.05, max_new_tokens 1000); reference clip > 5 s, or the built-in `conds.pt` voice |
| CosyVoice3 | Streamed synthesis (`stream=True`); prompt = the backend's `INSTRUCT` + the reference transcript |

**Reference voice:** a Settings dropdown with the playground's choices (the run's own `refs/` clip first, dataset
voices, docs voices). Default: the run's own clip. Recorded in every turn record (`tts_ref`).

**Model switch:** the reference's v2 switch flow. The old worker stops first (frees VRAM), the new one loads, the UI
shows loading, and one short Bangla phrase is synthesised muted as warm-up.

**Word reveal and barge-in history:** the reference's MMS forced aligner only aligns Latin letters, so word alignment
is unavailable for Bangla (toggle greyed out with a reason). The browser uses the reference's fallback: words spread
over each sentence's audio by length. The history kept after a barge-in is therefore an estimate of the heard words.

**Timing:** reference spans unchanged (`tts_first_audio_ms`, `playback_ms`, …). New fields: `tts_model`, `tts_ref`,
`nfe_step`, `tts_sentences` (per sentence: synthesis ms, audio s, first-chunk ms, error), from `WorkerEngine.timings_log`.

**Failures:** a failed sentence is skipped and logged; the rest of the reply plays. A crashed worker ends the turn with
a TTS error in the UI, and the next turn restarts the worker.

## 5. LLM, RAG, diarization, catalog, UI

### 5.1 LLM

The reference's llamacpp backend, unchanged: `unsloth/Qwen3.5-9B-GGUF:Q4_K_M`, context 8192, temperature 0.7, top_p 0.8,
history 10 turns. Default system prompt in Bangla: one to three short spoken sentences, Bangla script only, no lists,
markdown or emoji, numbers written as words. Editable in the UI.

`max_tokens` (reference 256) is set from the LLM check below: Bangla costs several times more tokens per word than
English, so 256 may cut replies. The spec's value is updated after the check.

**`python -m voicebot.bn.llm_check`:** 20 Bangla prompts through llama-server; saves the replies for the user to read
and reports per reply: tokens, whether it hit `max_tokens`, Latin letters present, and characters missing from
IndicF5's `vocab.txt` after `f5_text` (T2). Needs the GPU.

Qwen3.5-9B's model card claims 201 languages but does not name Bengali or report a Bengali score (checked 2026-12-02).
If the check shows weak Bangla, another GGUF is a `.env` change (`LLAMA_HF_REPO`).

### 5.2 RAG

The reference's pipeline (Chroma, loaders for `.txt`, `.md`, `.pdf`, `.docx`, two embedder backends). Default embedder
`BAAI/bge-m3` (multilingual). The chunker's sentence split is checked for `।`; if it only splits on `.`, a hook adds
`।` (listed in `PORTED.md`). A CPU test with a fake embedder covers Bangla chunking; a Bangla retrieval check with real
embeddings is part of the VM checks.

### 5.3 Diarization

As the reference: `nvidia/Nemotron-3-Diarization` (OpenMDW 1.1) via transformers 5.23.0 (`diarization` extra), Speaker 0
(first voice) is the main user, Clear resets it, latency modes `ultra_low_latency` / `very_low_latency` /
`low_latency`, off by default, checks both turn start and barge-in, fails open.

### 5.4 Catalog

- `catalog.toml` base entries: `mozilla-ai/whisper-large-v3-turbo-bn` (STT, converted to CT2 once and cached),
  `ai4bharat/IndicF5`, `BosonLab/chatterbox-bangla`, `kawshikbuet17/bengali-cosyvoice3-tts`,
  `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`.
- `bn/runs.py` adds every finished run under `/srv/mlops/runs` (override `VOICE_RUNS_ROOT`) whose export is deployable:
  Whisper `ct2` → STT (`faster_whisper` engine); `f5-ckpt`, `chatterbox-dir`, `cosyvoice-dir` → TTS (worker engine).
  Labels follow the playgrounds (e.g. `FT · Whisper turbo-bn · r-5af3e11f · WER 14.4%`). A run's slug is its run id (e.g. `r-5af3e11f`), which fits the reference's kebab-case slug rule.
- Runs without an export, unfinished runs, and Qwen3-ASR or NeMo runs are skipped.
- "Rescan runs" in Settings re-reads the runs root.

### 5.5 UI

The reference's playground page and `/call`, with only these changes: Settings gains reference voice, F5 steps and
Rescan runs; Noto Sans Bengali for transcript text; `words` barge-in and word alignment greyed out with the reason. UI
labels stay English.

### 5.6 Benchmarks

The reference's `bench/` tools with Bangla data: `run_stt` (WER on clips the user records with the clip-recording
mode), `run_tts` (time to first audio on `stt-playground/test_sentences_bn.txt`), `latency_report --by …`. Entries come
from the catalog plus scanned runs.

## 6. Known issues carried in

- **Chatterbox endings garble** (base and fine-tuned). Suspected cause: `AlignmentStreamAnalyzer` is off because
  `T3Config.is_multilingual` requires vocab 2454 (BosonLab's is 2530). Unverified; the GPU A/B test is pending. A fix
  lands in `worker_chatterbox.py` and reaches the bot.
- **IndicF5 reference clip** `refs/Farhan.wav` ends with 40 ms of silence (T7). Pick a better clip by hand.
- **IndicF5 endings** are improved by T5/T6 but not removed; the clean fix is training on v3 data (training-11).
- **Qwen3.5-9B Bangla quality** is unmeasured (§5.1).
- **Barge-in history** is a length-based estimate (§4).

## 7. Defaults (`.env.example`)

`LLM_BACKEND=llamacpp`, `AUDIO_IO=browser`, `LLAMA_RUNTIME=docker`, `LLAMA_PORT=8091`, `WEB_PORT=8020`,
`STT_FINAL=r-5af3e11f`, `STT_REALTIME=off`, `TTS_MODEL=r-238b721e` (its own reference clip),
`STT_SILENCE_SEC=0.6`, barge-in `off`, diarization off, RAG off, `RAG_EMBEDDER=hf:BAAI/bge-m3`, Bangla
`SYSTEM_PROMPT`, `LLM_MAX_TOKENS` from the LLM check.

## 8. Testing

**Automated, no GPU, network or models** (the reference's rule), run by `scripts/test.sh`:
- All reference server tests (386) and web tests (48), ported. A test changes only where a Bangla default changes its
  expectation; each change is listed in `PORTED.md`.
- New: P1–P5 (ported from the playground); P7 streamer with a fake recorder (cuts at pauses, forced cuts, flush, flush
  skip on silence, fallback, chunks dropped for a rejected speaker); run scanner on a fake runs tree (each export
  type, no export, unfinished, Qwen3-ASR/NeMo skipped); TTS text prep; `WorkerEngine` with a fake worker (timings,
  failed sentence, crash); turn-record fields; LLM-check report logic on canned replies.

**On the VM, GPU checks only when the user says the GPU is free**, in order, each passing before the next:
1. `vmcheck` plus the f5, chatterbox and cosyvoice backend venvs present.
2. LLM Bangla check (§5.1); the user reads the replies; `max_tokens` set.
3. STT checks from whisper-specs: 224 tokens at `max_length` 448 and a natural end at 880; pause-drop; no false
   retries; streaming latency on the two recorded turns (copied to a durable place first).
4. TTS checks from indicf5-specs: Whisper CER ≈ 0.05 on 3 sentences; trailing silence at boundaries; first audio
   < ~2 s; vocab coverage; one Chatterbox and one CosyVoice sentence.
5. Smoke turn: a recorded Bangla WAV fed through the browser audio path gives a complete `turns.jsonl` record.

**By the user through the tunnel:** voice turns, barge-in `off`/`onset`, diarization with one and two speakers, a RAG
question, model switches, `/call`, then `latency_report` against the reference's logs.

## 9. Documentation

`voice-agent/README.md` (setup, run, tunnel, checks), `PORTED.md` (source commit, every edit to copied code),
measured numbers in an `ENGINEERING.md`-style section, and every fix found while testing recorded in the matching
`model-specification/` file.

## 10. VM results (2026-12-02, RTX 5090)

Run with `voice-agent/docs/vm-checks.md` on main `9c14ffb`; STT `r-5af3e11f`, TTS `r-238b721e` (IndicF5, ref `Farhan.wav`, NFE 32), LLM `unsloth/Qwen3.5-9B-GGUF:Q4_K_M`, turn-end silence 0.6 s, beam 5.

| Check | Result |
|---|---|
| `check_vm.sh` | OK; torch `2.7.1+cu128`, CUDA available |
| LLM check (20 prompts, `LLM_MAX_TOKENS=256`) | all Bangla script; 0/20 hit the cap (median 73, max 103 tokens); 1/20 wrote `python` in Latin; nothing outside the F5 vocab. Keep 256. Some replies are factually wrong (Dhaka population, invented place names) |
| STT token cap (P1, 18.4 s clip, direct decode) | 448 → exactly 224 tokens, cut mid-word; 880 → natural end at 289 tokens |
| Pause drop (P2, 14.8 s clip) | phrase after the pause present (decoded `সেটা জুলে মিলি টেস্ট করা`) |
| Retries (P4) | `retries: []` for both clips; windows split at pauses, no forced splits |
| Decode latency, safeguards on vs off (batched, VAD) | 18.4 s: 0.48 vs 0.59 s; 14.8 s: 0.43 vs 0.43 s |
| cuBLAS load order | without `import torch` first, ctranslate2 loads the VM's CUDA 12.0 system cuBLAS: beam 5 takes 2.0 s per 10 s window (0.36 s with the venv's CUDA 12.8 cuBLAS); fixed in the follow-up commits |
| `ensure_ct2` fallback (`whisper-turbo-bn`) | failed on main (`tokenizer.json` copy, torchaudio 2.11 vs torch 2.7.1); with the follow-up fixes it converts in 17 s and decodes |
| IndicF5 `r-238b721e` (20 sentences, CER by `r-5af3e11f`) | CER median 0.036, mean 0.054 (worst rows are digit-vs-word scoring); first audio 1.37–1.47 s; RTF 0.38–0.75; trailing audio 200–460 ms per sentence (incl. the 0.2 s gap), none under 20 ms; peak VRAM 2.2 GB |
| Chatterbox Bangla (base, built-in voice, 3 sentences) | first audio 2.5 s; CER 0.04–0.31; sentence 1 ends garbled with 0 ms tail (known end-garble) |
| CosyVoice3 Bengali (base, Bangla docs voice, 3 sentences) | first audio 3.0 s; CER 0.03–0.34; every sentence ends with 0 ms trailing silence; sentence 3 lost its first words; onnxruntime CUDA provider missing `libcudnn_adv.so.9` in that backend venv (falls back to CPU) |
| Bangla RAG (`bge-m3`, 3 documents) | each question retrieved its own document (27–33 ms) and was answered from it; one reply inverted a detail |
| Bangla RAG, browser (user, after this table) | specific questions (`রূপসা টেকের অফিস কোন কোন দিন খোলা থাকে?`) were answered from the document, but "আমাকে রূপসা/নীলাচল সম্পর্কে বলুন" retrieved nothing and the LLM invented places. Cause: the English BGE query prefix ("Represent this sentence for searching relevant passages: ") copied from the reference; bge-m3 scores were 0.46/0.48 with it, 0.56/0.57 without (`min_score` 0.5). Fixed: the prefix is only used for `bge-*-en[-v1.5]`. Already indexed documents need no reindex (documents were never prefixed) |
| Customer-service test (user, `mock_rag.txt`, a clothing shop) | replies were long, used lists and Latin letters, invented products, and answered "two shirts get a discount" wrongly. Fixed with a new Bangla customer-service system prompt and a strict Bangla RAG template, a rewritten knowledge file (one topic per paragraph, synonyms, summaries, worked discount examples) and chunk size 500 / overlap 0. On the VM (`bge-m3`, CPU) each earlier question's top hit is now the right paragraph (0.59–0.65); an off-catalog phone question tops out at 0.47, under min_score 0.5, so the bot says it has no information. `turns.log` now has the RAG hits and text, the prompt, and the per-sentence TTS timings |
| Voice turns over the websocket (real-time pace) | 14.8 s turn: 2 P7 chunks (1 forced, 1 pause); 18.4 s turn: 3 chunks at pauses; STT after the endpoint 7–9 ms (flush 3 ms); LLM TTFT 152–257 ms; TTS first audio 2.3–2.4 s (first sentence 6 s of audio); perceived 3.1–3.3 s; whole-turn WAV saved |
| Barge-in `onset` | reply cut 0.5 s into the interrupting speech (`barge_detect_ms` 200); interrupted turn marked; the interrupting utterance became the next turn whole |
| TTS switch | refused while a reply plays (reference rule); idle switches to Chatterbox and CosyVoice worked and spoke (first audio 3.4 s) |
| Web UI build | needs Node ≥ 20 (VM: nvm 20.20.2; system Node 18 fails); `npm install` on Node 18 rewrote the lockfile, so setup now uses `npm ci` |

Not run here (the user's tunnel checks, `vm-checks.md` §7): diarization with one and two speakers, the `/call` page, the browser UI itself, `latency_report` against the reference's `turns.jsonl`.
