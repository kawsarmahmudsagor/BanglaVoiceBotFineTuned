# TTS playground — design

Date: 2026-11-30. Status: draft for review.

## 1. Purpose

A web UI on the VM to listen to and time the TTS models the platform trains, the way `stt-playground/` does for STT.
You paste Bangla text, pick a model and a reference voice, and the model speaks it back while it is still
generating. The latency numbers must match what the voice bot will feel, so the speaking path is LocalVoiceAgent's
TTS pipeline (RealtimeTTS `TextToAudioStream`), not a one-shot synthesis call.

In scope: the two TTS backends this repo trains, `f5` (IndicF5) and `cosyvoice` (CosyVoice3, incl. the Bengali
fine-tune), their base models, and every TTS run under the runs root.

Out of scope: CER via ASR, training or exporting from the UI, Windows support, microphone input, other TTS
families (Kokoro, Piper, XTTS, …).

### Decisions (from the user)

| Topic | Decision |
|---|---|
| Where it runs | The Linux VM, like stt-playground. Runs are read from `/srv/mlops/runs`. |
| Model loading | One worker process per model, inside that backend's own venv (`backend/workers/backends/<f5\|cosyvoice>`). The UI process never imports f5_tts or cosyvoice. |
| Reference voice | The run's saved reference clips, or an uploaded clip with its typed transcript. |
| Shown per test | Latency (per sentence and whole text) and an A/B compare of two models. |
| Playback | Streamed: audio starts as soon as the first chunk exists. Full WAV offered afterwards. |

## 2. Layout

```
tts-playground/
  README.md
  pyproject.toml        UI venv: gradio>=5, RealtimeTTS (LocalVoiceAgent git subdirectory), bangla-voice-backend, numpy
  run.sh                exec uv run python tts_ui.py   (PORT, TTS_RUNS_ROOT, TTS_LOG)
  tts_ui.py             Gradio app: model slots A/B, text box, Speak, streaming audio, metrics, history
  registry.py           model dropdown: base models + runs; reference clips per entry
  protocol.py           worker message framing (shared by UI and worker; stdlib + numpy only)
  engine.py             WorkerEngine(RealtimeTTS BaseEngine) + WorkerClient (spawns / talks to a worker)
  speak.py              one "Speak" = TextToAudioStream run with timing marks; returns chunks + metrics
  textsplit.py          bn sentence splitter used as RealtimeTTS tokenize_sentences
  runlog.py             JSONL log (copy of stt-playground/runlog.py, TTS_LOG, default logs/tts.jsonl)
  worker.py             worker entry point, run inside a backend venv; dispatches to the family module
  worker_f5.py          load + synthesize with mlops_backend.f5 helpers
  worker_cosyvoice.py   load + synthesize with cosyvoice CosyVoice3 (stream=True)
  tests/                light tests (no GPU); tests/test_smoke_gpu.py marked gpu
```

`worker*.py` import only the backend package (`mlops_backend`), `app.core` and numpy, which all exist in both
backend venvs; they never import gradio or RealtimeTTS.

## 3. Model registry (`registry.py`)

Entry: `{label, family: "f5"|"cosyvoice", ckpt: str, refs_dir: Path|None, run: str|None}`.

Base models (always listed):

| Label | family | ckpt |
|---|---|---|
| Base · IndicF5 (ai4bharat) | f5 | `ai4bharat/IndicF5` |
| Base · Bengali CosyVoice3 (kawshikbuet17) | cosyvoice | `kawshikbuet17/bengali-cosyvoice3-tts` |
| Base · Fun-CosyVoice3 0.5B (FunAudioLLM) | cosyvoice | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` |

Runs: every `r-*` dir under `TTS_RUNS_ROOT` (default `/srv/mlops/runs`) whose `config.json` has `task: tts` and
`backend` in `{f5, cosyvoice}`, newest first. Per run, one entry: the export from `export/manifest.json` (format
`f5-ckpt` or `cosyvoice-dir`) if present, else `checkpoints/final` when it holds `.complete`. Label:
`FT · <family> · <run> · <train dataset> · <export|final>` plus `, eval CER x%` from `eval/results.json`
`metrics.cer` and ` · run failed` with the same rule as stt-playground. `refs_dir`: `<export>/refs` when it exists,
else the run's prepared train dataset `refs/` (from `prepared_refs.json`), else None.

Reference clips for an entry: the `*.wav` files in `refs_dir` that have a matching `.txt`, labelled by speaker name.
Base models (no refs_dir) list the refs of every run, labelled `<speaker> (<run>)`. The ref dropdown always ends with
`Upload…`, which shows an audio upload and a transcript box. Speak is refused with a message when no usable
reference is selected (no clip, or an uploaded clip with an empty transcript).

"Rescan runs" rebuilds the registry.

## 4. Worker protocol (`protocol.py`)

The UI starts a worker with
`uv run --project <repo>/backend/workers/backends/<family> python <repo>/tts-playground/worker.py <family>`
(cwd `tts-playground/`), pipes stdin/stdout, and sends stderr to `logs/worker-<slot>.log`.

Framing, both directions: a 4-byte big-endian length, a 1-byte kind, then the payload.
Kind `J` = UTF-8 JSON object, kind `A` = audio: little-endian int16 mono PCM at the rate announced by `loaded`.

UI → worker (`J`):
- `{"op": "load", "ckpt": str, "device": "cuda"}`
- `{"op": "synth", "id": int, "text": str, "ref_wav": str, "ref_text": str, "seed": int, "nfe_step": int}` — one
  sentence. `nfe_step` is used by F5 only.
- `{"op": "quit"}`

Worker → UI:
- `J {"ev": "loaded", "sample_rate": int, "load_s": float, "device": str, "gpu": str}`
- `A <pcm>` zero or more per synth, in order
- `J {"ev": "done", "id": int, "synth_s": float, "audio_s": float}`
- `J {"ev": "error", "id": int|null, "message": str, "trace": str}`

One synth at a time per worker. The worker's stdout carries only frames: `worker.py` swaps `sys.stdout` for
`sys.stderr` before importing any model code, and writes frames to the original stdout buffer.

## 5. Workers

Common: `load` builds the model on the GPU and answers `loaded`. The UI then sends a warm-up `synth` with `id = 0`
and the selected reference; it discards id 0's audio and records its time as `warmup_s`, so the first real Speak
is not slowed by lazy initialisation (LocalVoiceAgent's `warm_up`).

Text arrives already normalized and split by the UI (§6); workers synthesize exactly the sentence they get.

**f5** (`worker_f5.py`), reusing `mlops_backend.f5`:
- hub id → `hub_files(repo)` (gated: `check_hf_access` first, its message is returned as the error); an `f5-ckpt`
  export → `model.safetensors` + `vocab.txt`; a `final` / `update-N` dir → `model_last.pt` + `vocab.txt`.
- `build_model(vocab)`, `load_weights(model, pick_state_dict(read_weights(w)))`, `.to(cuda).eval()`,
  `load_vocoder("vocos")`.
- synth: `preprocess_ref_audio_text` (cached per ref path + text), `torch.manual_seed(seed)`,
  `infer_process(..., nfe_step=nfe_step, mel_spec_type="vocos")`, one `A` frame with the whole sentence.
  sample_rate 24000.

**cosyvoice** (`worker_cosyvoice.py`), reusing the backend's `compat` helpers:
- hub id → `mlops_backend.cosyvoice.download_model(repo)`; a `cosyvoice-dir` export or `final` dir is used as is
  (must hold `cosyvoice3.yaml`; otherwise error "not a complete CosyVoice model dir").
- `CosyVoice3(dir)`.
- synth: `prompt_text = INSTRUCT + ref_text`, `torch.manual_seed(seed)`,
  `for out in model.inference_zero_shot(text, prompt_text, ref_wav, stream=True, text_frontend=False)` → one `A`
  frame per yielded chunk. sample_rate `model.sample_rate`.

## 6. Speaking path (UI process)

`WorkerEngine(BaseEngine)` (RealtimeTTS custom engine, `engine.py`):
- `get_stream_info()` → `(pyaudio.paInt16, 1, sample_rate)` from `loaded`.
- `synthesize(text)`: send `synth`, read frames until `done`/`error`, `self.queue.put(pcm_bytes)` for each `A`
  frame; record `(text, first_chunk_t, done_t, synth_s, audio_s)` per sentence; return False on `error` (and keep
  the message for the UI). `stop()` sets a flag; the engine keeps draining frames to `done` so the worker stays in
  sync.
- `get_voices` / `set_voice` are no-ops (the reference is part of each synth request).

`speak.py` runs one Speak:
1. `bn_normalize(text, mode="tts")` (app.core.text).
2. `stream = TextToAudioStream(engine, muted=True)`, `stream.feed(text)`,
   `stream.play_async(on_audio_chunk=put, muted=True, tokenize_sentences=textsplit.split, minimum_sentence_length=10,
   fast_sentence_fragment=False, force_first_fragment_after_words=30, sentence_silence_duration=0)` — LocalVoiceAgent's
   `play_kwargs` defaults (`TTS_FIRST_FRAGMENT_WORDS=30`, `TTS_FAST_SENTENCE_FRAGMENT=false`,
   `TTS_SENTENCE_SILENCE_MS=0`).
3. The Gradio handler is a generator: it yields `(sample_rate, int16 ndarray)` chunks from the `put` queue to a
   `gr.Audio(streaming=True, autoplay=True)`, then the final metrics and the full WAV path.

`textsplit.split(text)`: split after `।`, `?`, `!`, `.` (when followed by whitespace or end), and newlines; strip;
drop empties. A pure function, so it is the same split the backends' eval uses plus `? ! .`.

Timing marks (monotonic clock, seconds): `t0` = Speak click handled; `first_audio` = first `A` frame received;
per sentence `synth_s` (worker-measured) and `audio_s`; `total` = last `done`.

## 7. UI (`tts_ui.py`)

Same look as stt-playground (Gradio Blocks, Markdown header, tabs).

- Header: title, the log path.
- **Tab "Speak"**: slot A only. Model dropdown + "Rescan runs" + Load; status line (`loaded <label> on <gpu> in Xs,
  warm-up Ys`); reference dropdown (+ upload and transcript when `Upload…`); text box (multi-line, prefilled with
  two Bangla sentences); seed (default 0); F5 steps slider (8–64, default 32, shown only for f5); Speak and Stop
  buttons. Output: streaming audio, metrics box, full-WAV file, per-sentence table
  (`#, sentence, first chunk ms, synth ms, audio s, RTF`).
- **Tab "A/B"**: slots A and B side by side, each with its own model, Load, status and reference; one shared text
  box, seed and F5 steps; "Speak A then B". Runs A to completion, then B (never in parallel). Each column shows its
  audio (streamed), WAV and metrics; a summary row compares first-audio ms, total ms and RTF.
- **History** (below the tabs): one row per Speak: slot, model, ref, chars, sentences, first-audio ms, total ms,
  audio s, RTF.

Slot A is shared by both tabs (same worker). Loading a model into a slot stops that slot's previous worker first
(frees its GPU memory). A slot's worker is reused while its family is unchanged; a load of the other family
replaces the worker.

## 8. Metrics and log

Per Speak:
- `first_audio_ms` = first_audio − t0 (what a listener waits for).
- `total_ms` = total − t0; `audio_s` = sum of sentence audio; `rtf` = Σ synth_s / audio_s.
- per sentence: `first_chunk_ms` (from its synth request), `synth_ms`, `audio_s`, `rtf`.

`runlog.log` events (JSONL at `TTS_LOG`, default `tts-playground/logs/tts.jsonl`):
- `load`: slot, label, ckpt, family, load_s, warmup_s, device, gpu, sample_rate.
- `speak`: slot, label, ckpt, family, ref (path or "upload"), ref_text, seed, nfe_step, text, normalized text,
  sentences (with per-sentence timings), the four whole-text metrics, `audio_file`, `ab_id` when part of an A/B run.

Audio of every Speak is written to `logs/audio/<ts>-<slot>.wav`.

## 9. Errors

- Worker exits or sends `error` during load: slot status shows the message (last 20 stderr lines for a crash); the
  slot is empty; the next Load starts a new worker.
- `error` during a synth: that sentence is skipped, the message is shown under the output, the Speak continues with
  the next sentence; the log records it.
- No frame for 120 s during a synth (`TTS_SYNTH_TIMEOUT_S`): the worker is killed, the slot is marked unloaded.
- Stop: stops the RealtimeTTS stream; the in-flight sentence finishes in the worker and its audio is dropped.
- Gated IndicF5 without access: the `check_hf_access` message is shown as the load error.
- `uv` or the backend venv missing: the load error names the command and the backend dir.
- On UI exit, every worker gets `quit`, then is killed after 5 s.

## 10. Testing

Light (default `pytest`, no GPU, UI venv):
- `test_registry.py`: fake runs root with an f5 export, a cosyvoice final, a non-TTS run and a failed run; labels,
  order, refs listing (only wav with txt), base-model refs from all runs.
- `test_protocol.py`: round-trip of J and A frames; partial reads; EOF mid-frame raises.
- `test_textsplit.py`: danda, ? !, `.` with decimals (`৩.৫` not split), newlines, empties.
- `test_engine.py`: `WorkerEngine` against a fake worker script (python, stdlib) that streams canned PCM: chunks reach
  the queue in order, per-sentence timings recorded, `error` skips the sentence, timeout kills the worker.
- `test_speak.py`: `speak` with the fake worker through a real `TextToAudioStream(muted=True)`: first-audio and
  totals computed, WAV written, log record written.

GPU (`-m gpu`, run on the VM by the user): `test_smoke_gpu.py` loads each base model in its worker and speaks one
sentence with a reference clip from `TTS_SMOKE_REF` (wav + txt); asserts audio length > 0.5 s and a `speak` record.

## 11. Open risks

- RealtimeTTS's `play_async` with a custom `tokenize_sentences` and `muted=True` is how LocalVoiceAgent runs it; if
  `fast_sentence_fragment` paths ignore the custom tokenizer, the first fragment may split differently. Covered by
  `test_speak.py`.
- F5 sentences are whole-sentence synths: first audio = first sentence's synth time. This is expected (catalog:
  "No streaming").
- The VM shares the GPU with training runs; latency rises while one runs (same note as stt-playground).
