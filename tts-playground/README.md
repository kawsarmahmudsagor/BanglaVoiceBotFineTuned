# tts-playground

Gradio UI to listen to and time the Bangla TTS models the platform trains, the way `stt-playground/` does for STT:

- **IndicF5** (`f5`): whole-sentence synthesis, vocos vocoder, 24 kHz. The F5 steps slider (`nfe_step`, 8–64,
  default 32) trades quality for speed.
- **CosyVoice3** (`cosyvoice`, incl. the Bengali fine-tune): streamed synthesis (`stream=True`), so audio starts
  before the sentence is done. Prompt = the backend's `INSTRUCT` + the reference transcript.
- **Chatterbox Bangla** (`chatterbox`, [BosonLab/chatterbox-bangla](https://huggingface.co/BosonLab/chatterbox-bangla)):
  whole-sentence synthesis, 24 kHz, with the demo Space's settings (exaggeration 0.5, cfg 0.5, temperature 0.8).
  It clones from the reference audio alone (the transcript is ignored) and also has a built-in voice (`conds.pt`).
  The model code is BosonLab's copy of chatterbox-finetuning, downloaded from their Space at a pinned revision
  (see `backend/workers/backends/chatterbox/README.md`). Output carries Resemble's Perth audio watermark.

Text is spoken through LocalVoiceAgent's TTS pipeline, RealtimeTTS `TextToAudioStream` (minimum sentence length
10, no fast first fragment, first fragment forced after 30 words, no silence between sentences), so the latency is
what the voice bot will feel. Text is normalized with `bn_normalize(text, mode="tts")` and split into sentences
after `। ? ! .` and newlines. Each model runs in its own worker process inside its backend venv
(`backend/workers/backends/<f5|cosyvoice|chatterbox>`); the UI process never imports torch or model code.

**Model dropdown** (`registry.py`): the base models (`ai4bharat/IndicF5`, `kawshikbuet17/bengali-cosyvoice3-tts`,
`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`, `BosonLab/chatterbox-bangla`) plus every TTS run under `/srv/mlops/runs`
(override: `TTS_RUNS_ROOT`), newest first, one entry each: its export (`f5-ckpt` / `cosyvoice-dir`, with the
run's eval CER), or its `final` checkpoint when it has no export. A run is named after the model it fine-tunes, its
recipe and its train dataset, e.g. `FT · IndicF5 (ai4bharat) · recipe indicf5-farhan · data tts-farhan-dataset ·
r-9672ca6a · f5-ckpt export, eval CER 4.1%`. "Rescan runs" picks up new runs.

**Reference voice**, in this order:

| Label | What |
|---|---|
| `Model voice · Chatterbox Bangla built-in (conds.pt)` | Chatterbox only: the checkpoint's own voice, no clip |
| `Dataset voice · <speaker> (<dataset>, <length> s)` | a run's clips (`*.wav` with a `.txt` transcript, from the export's `refs/` or the prepared train dataset's `refs/`), first for that run |
| `Docs voice · Bangla news reader (Chatterbox Bangla card)` | every model: `audios/refs/005.wav` of the chatterbox-bangla card (Bangla, 4.4 s); the card has no transcript, ours is Whisper turbo-bn's |
| `Docs voice · Punjabi speaker (IndicF5 card)` | F5 models: the IndicF5 card's example prompt (gated repo: accept its terms, `hf auth login`) |
| `Docs voice · Mandarin speaker (CosyVoice examples)` | CosyVoice models: upstream `asset/zero_shot_prompt.wav` |
| `Dataset voice · <speaker> (<dataset>, run <run>, <length> s)` | base models: every run's clips |
| `Upload…` | a clip of your own and its transcript |

Docs voices are downloaded at a pinned revision the first time they are used (HF cache, or `TTS_REF_CACHE` for the
GitHub one); a failed download refuses the Speak with the reason. Speak is refused without a reference.

For F5 models a reference longer than 12 s shows a warning under the dropdown (uploads too) and above that Speak's
metrics: F5's `preprocess_ref_audio_text` cuts the clip to 12 s but keeps the whole transcript, and the speech comes
out garbled. It is a warning, not a refusal. Use a 6-12 s clip (`indicf5-specs.md` T7).

    ./run.sh                                  # http://localhost:7862
    PORT=7863 ./run.sh
    TTS_RUNS_ROOT=/other/runs ./run.sh

From your PC: `ssh -L 7862:localhost:7862 <vm>`, then open http://localhost:7862.

## Setup (VM)

- `sudo apt install portaudio19-dev` (pyaudio, which RealtimeTTS imports, builds against it; nothing is played on
  the VM, `muted=True`).
- Each backend venv must be synced once, since the workers run in them:
  `cd backend/workers/backends/f5 && uv sync`, `cd backend/workers/backends/cosyvoice && uv sync` and
  `cd backend/workers/backends/chatterbox && uv sync` (this venv is the Chatterbox playground worker and also the Chatterbox training backend).
- IndicF5 is gated on the Hub: accept its terms and log in (`hf auth login`) or the load shows the access error.

## Env vars

| Var | Default | What |
|---|---|---|
| `PORT` | 7862 | UI port (listens on 0.0.0.0) |
| `TTS_RUNS_ROOT` | `/srv/mlops/runs` | where the training runs are listed from |
| `TTS_LOG` | `tts-playground/logs/tts.jsonl` | the run log |
| `TTS_LOAD_TIMEOUT_S` | 1800 | no answer to a load for this long: the worker is killed, the load fails |
| `TTS_SYNTH_TIMEOUT_S` | 120 | no audio frame for this long during a sentence: the worker is killed, the slot unloaded |
| `TTS_REF_CACHE` | `~/.cache/tts-playground/refs` | where docs voices that are not on the Hub are downloaded |
| `TTS_SMOKE_REF` | – | GPU tests: a reference wav, its transcript in the `.txt` beside it |

## Using it

- **Speak** tab: slot A. Pick a model, Load (status: `loaded <label> on <gpu> in Xs, warm-up Ys`; the warm-up is
  one sentence spoken with the selected reference and thrown away, so the first real Speak is not slowed by lazy
  initialisation), pick a reference, Speak. Audio plays while it is generated; then the metrics, the full WAV and a
  per-sentence table. Stop stops the stream; the sentence in flight finishes in the worker and its audio is dropped.
- **A/B** tab: slots A and B side by side, one text, seed and F5 steps; "Speak A then B" runs A to completion,
  then B (never both at once), and a summary row compares first-audio ms, total ms and RTF. Slot A is the same
  worker as the Speak tab's: a load from either tab updates both tabs' status and F5 steps, and Speak uses the
  model loaded in the slot. A Speak or Load first stops the slot's previous stream and waits for its sentence in
  flight, so a Stop followed at once by Speak is safe.
- **History** (below the tabs): one row per Speak.
- A slot keeps its worker while the model family stays the same; loading the other family stops the worker (frees
  its GPU memory) and starts a new one. Worker stderr goes to `logs/worker-<slot>.log`; a crash shows its last 20
  lines in the status. On exit every worker gets `quit`, then is killed after 5 s.
- A sentence that fails is skipped (its error is listed under the metrics) and the Speak goes on.
- Latency rises while a training run shares the GPU.

## Metrics

All from the UI's clock, starting when Speak is handled (t0):

- **first audio ms**: t0 → first audio chunk received. What a listener waits for. For F5 this is the first
  sentence's whole synthesis; CosyVoice streams, so it is its first chunk.
- **total ms**: t0 → the last sentence's audio received.
- **audio s**: length of the speech produced (sum over sentences).
- **RTF**: Σ worker synthesis time / audio s. Below 1 = faster than real time.
- Per sentence: **first chunk ms** (from that sentence's request), **synth ms** (measured in the worker),
  **audio s**, **RTF**.

## Log

Every load and Speak is appended to `logs/tts.jsonl` (override: `TTS_LOG`), one JSON object per line, durations
in seconds unless the name says ms. Every record has `ts`, `event`, `session`.

- `load`: slot, label, ckpt, family, load_s, warmup_s, warmup_error, device, gpu, sample_rate.
- `speak`: slot, label, ckpt, family, ref (clip path or `upload`), ref_text, seed, nfe_step, `ab_id` (same id for
  both halves of an A/B run), text, normalized, first_audio_ms, total_ms (until the last sentence finished), audio_s, rtf, gpu, sentences (per sentence:
  text, start_ms, first_chunk_ms, end_ms (all in ms relative to the start of the Speak), synth_s, audio_s, error),
  audio_file, errors.

The audio of every Speak is saved to `logs/audio/<ts>-<slot>.wav` (`audio_file`). `pandas.read_json(path, lines=True)`
or `jq` reads the log.

## Tests

    uv run pytest                                          # light tests, no GPU (fake worker)
    TTS_SMOKE_REF=/path/ref.wav uv run pytest -m gpu       # VM: loads each base model in its worker, speaks a sentence

The GPU tests need the synced backend venvs and a free GPU; `ref.txt` next to `ref.wav` holds its transcript.
