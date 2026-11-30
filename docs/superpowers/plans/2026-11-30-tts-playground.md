# TTS Playground Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Gradio playground on the VM that speaks pasted Bangla text with IndicF5 / CosyVoice3 models (base and
fine-tuned runs) through LocalVoiceAgent's RealtimeTTS pipeline, streaming the audio and timing it, with an A/B tab.

**Architecture:** The UI process (own venv: gradio + RealtimeTTS) runs `TextToAudioStream` with a custom
`WorkerEngine`. Each model runs in a worker process started inside its backend's venv
(`uv run --project backend/workers/backends/<family>`); UI and worker talk over stdin/stdout with length-prefixed
JSON and PCM frames.

**Tech Stack:** Python 3.12, uv, Gradio 5, RealtimeTTS (LocalVoiceAgent fork), numpy, soundfile; workers: f5_tts,
cosyvoice (from the backends' venvs); pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-tts-playground-design.md` (section numbers below are the spec's).

## Global Constraints

- All new code lives in `tts-playground/`; no changes to `backend/` code.
- UI venv: `requires-python = ">=3.12,<3.13"`; `[tool.uv] environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'", "sys_platform == 'win32'"]` (Linux is the target, win32 only so light tests run on the dev PC). It must install on the Linux VM (lockfile resolves for Linux).
- RealtimeTTS source: `{ git = "https://github.com/kawsarmahmudsagor/LocalVoiceAgent", subdirectory = "RealtimeTTS" }`, dependency `RealtimeTTS[minimal]` plus `pyaudio>=0.2.14` (needs `portaudio19-dev` on the VM; README says so).
- The UI process never imports torch, f5_tts or cosyvoice. `worker*.py` never import gradio or RealtimeTTS.
- Env vars (exact names): `PORT` (default 7862), `TTS_RUNS_ROOT` (default `/srv/mlops/runs`), `TTS_LOG` (default `tts-playground/logs/tts.jsonl`), `TTS_SYNTH_TIMEOUT_S` (default 120), `TTS_SMOKE_REF` (wav path; its `.txt` sibling is the transcript).
- Wire format (§4): 4-byte big-endian length (of kind + payload), 1-byte kind `b"J"` (UTF-8 JSON) or `b"A"` (int16 LE mono PCM).
- Pacing (§6): `minimum_sentence_length=10`, `fast_sentence_fragment=False`, `force_first_fragment_after_words=30`, `sentence_silence_duration=0`, `muted=True`.
- Text normalisation: `app.core.text.bn_normalize(text, mode="tts")`.
- CosyVoice prompt: `INSTRUCT + ref_text` with `INSTRUCT` imported from `mlops_backend.prepare.cosyvoice`; `text_frontend=False`, `stream=True`.
- F5 steps slider: 8–64, default 32. Seed default 0. Warm-up synth uses `id = 0`.
- Light tests run with plain `uv run pytest` (pytest `addopts = "-m 'not gpu'"`, marker `gpu`).

## Review Focus

1. Pasted text with no sentence terminator, or only whitespace → one sentence / a "nothing to speak" message, never a hang. (Task 2 `test_split_no_terminator`, Task 7 `test_speak_empty_text`.)
2. Worker dies mid-synth (CUDA OOM kills the process) → the Speak ends with an error message and the slot shows unloaded, no hang waiting on a pipe. (Task 6 `test_worker_crash_mid_synth`.)
3. Speak pressed with no model loaded, or Upload selected with an empty transcript → a clear message, no worker call. (Task 10 `test_speak_requires_model_and_ref`.)
4. A run dir with a broken / missing `config.json` or `manifest.json` under the runs root → skipped, other runs still listed. (Task 3 `test_registry_skips_broken_runs`.)
5. Stop pressed mid-text → playback stops, the worker is left in sync, and the next Speak works. (Task 6 `test_stop_keeps_worker_in_sync`.)

---

### Task 1: Scaffold, protocol and run log

**Files:**
- Create: `tts-playground/pyproject.toml`, `tts-playground/protocol.py`, `tts-playground/runlog.py`, `tts-playground/tests/conftest.py`
- Test: `tts-playground/tests/test_protocol.py`, `tts-playground/tests/test_runlog.py`

**Interfaces:**
- Produces (`protocol.py`, stdlib + numpy only):
  - `class ProtocolError(Exception)`
  - `write_json(out: BinaryIO, obj: dict) -> None`, `write_audio(out: BinaryIO, pcm: bytes) -> None` (both flush)
  - `read_frame(inp: BinaryIO) -> tuple[str, dict | bytes] | None` → `("J", dict)` / `("A", bytes)`; `None` on clean EOF before a frame; `ProtocolError` on EOF mid-frame or unknown kind.
  - `float_to_pcm16(audio: np.ndarray) -> bytes` (clip to [-1, 1], ×32767, int16 LE), `pcm16_to_array(pcm: bytes) -> np.ndarray` (int16).
- Produces (`runlog.py`): `LOG_PATH: Path`, `SESSION: str`, `log(event: str, **fields) -> None` — copy of `stt-playground/runlog.py` with `TTS_LOG` and default `logs/tts.jsonl`, and `gpu` taken from a `gpu=` field when given instead of importing torch (UI venv has no torch; default `"unknown"`).
- `conftest.py` puts `tts-playground/` on `sys.path`.

- [ ] **Step 1: Write `pyproject.toml`** — name `tts-playground`; deps `bangla-voice-backend` (path `../backend`, editable, no extras), `gradio>=5`, `RealtimeTTS[minimal]`, `pyaudio>=0.2.14`, `numpy`, `soundfile`; dev group `pytest`; pytest `testpaths = ["tests"]`, `markers = ["gpu: needs a GPU and the backend venvs"]`, `addopts = "-m 'not gpu'"`; environments and sources per Global Constraints. Run `cd tts-playground && uv sync`. Expected: resolves; `uv run python -c "import RealtimeTTS, gradio"` exits 0.
- [ ] **Step 2: Write the failing tests**

```python
def test_round_trip_json_and_audio():
    buf = io.BytesIO()
    write_json(buf, {"ev": "loaded", "sample_rate": 24000}); write_audio(buf, b"\x01\x00\x02\x00")
    buf.seek(0)
    assert read_frame(buf) == ("J", {"ev": "loaded", "sample_rate": 24000})
    assert read_frame(buf) == ("A", b"\x01\x00\x02\x00")
    assert read_frame(buf) is None

def test_eof_mid_frame_raises():
    buf = io.BytesIO(); write_json(buf, {"a": 1}); data = buf.getvalue()[:-2]
    with pytest.raises(ProtocolError): read_frame(io.BytesIO(data))

def test_unknown_kind_raises():
    with pytest.raises(ProtocolError): read_frame(io.BytesIO(b"\x00\x00\x00\x02Xz"))

def test_pcm_conversion_clips():
    assert pcm16_to_array(float_to_pcm16(np.array([0.0, 2.0, -2.0]))).tolist() == [0, 32767, -32767]

def test_log_writes_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "LOG_PATH", tmp_path / "t.jsonl")
    runlog.log("speak", text="আমি", gpu="X")
    rec = json.loads((tmp_path / "t.jsonl").read_text(encoding="utf-8"))
    assert rec["event"] == "speak" and rec["text"] == "আমি" and rec["gpu"] == "X"
```

- [ ] **Step 3: Run** `uv run pytest tests/test_protocol.py tests/test_runlog.py -v` — Expected: FAIL (modules missing).
- [ ] **Step 4: Implement `protocol.py` and `runlog.py`** per Interfaces.
- [ ] **Step 5: Run** the same command — Expected: PASS.
- [ ] **Step 6: Commit** `git add tts-playground && git commit -m "feat(tts-playground): scaffold, worker protocol, run log"`

### Task 2: Sentence splitter

**Files:** Create `tts-playground/textsplit.py`; Test `tts-playground/tests/test_textsplit.py`

**Interfaces:** Produces `split(text: str) -> list[str]` (used as RealtimeTTS `tokenize_sentences`, §6).

- [ ] **Step 1: Write the failing tests**

```python
def test_split_danda_and_marks():
    assert split("আমি ভাত খাই। তুমি কি খাও? দারুণ!") == ["আমি ভাত খাই।", "তুমি কি খাও?", "দারুণ!"]
def test_split_dot_needs_space():
    assert split("দাম ৩.৫ টাকা. পরে দেখা হবে") == ["দাম ৩.৫ টাকা.", "পরে দেখা হবে"]
def test_split_newlines_and_empties():
    assert split("এক\n\n দুই ।  ") == ["এক", "দুই ।"]
def test_split_no_terminator():
    assert split("শুধু একটি বাক্য") == ["শুধু একটি বাক্য"]
def test_split_blank():
    assert split("  \n ") == []
```

- [ ] **Step 2: Run** `uv run pytest tests/test_textsplit.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement `split`**: split after `।`, `?`, `!`; after `.` only when followed by whitespace or end; at every `\n`; strip; drop empties.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(tts-playground): Bangla sentence splitter`

### Task 3: Model registry and reference clips

**Files:** Create `tts-playground/registry.py`; Test `tts-playground/tests/test_registry.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Entry: label: str; family: str; ckpt: str; refs_dir: Path | None; run: str | None`
  - `@dataclass(frozen=True) class Ref: label: str; wav: Path; text: str`
  - `BASE_MODELS: list[Entry]` — the three rows of §3, labels verbatim: `Base · IndicF5 (ai4bharat)`, `Base · Bengali CosyVoice3 (kawshikbuet17)`, `Base · Fun-CosyVoice3 0.5B (FunAudioLLM)`.
  - `registry(root: Path | None = None) -> list[Entry]` (root default `TTS_RUNS_ROOT`): base models, then runs newest-first (dir mtime).
  - `refs_for(entry: Entry, entries: list[Entry]) -> list[Ref]` — §3 rules; base entries get every run's refs labelled `<speaker> (<run>)`; run entries labelled `<speaker>`.
  - `UPLOAD = "Upload…"` (the dropdown's last choice; the UI appends it).

- [ ] **Step 1: Write the failing tests** with a fixture building under `tmp_path`:
  `r-1` (config `{"task":"tts","backend":"f5","base_model":"ai4bharat/IndicF5","datasets":{"train":{"name":"farhan"}}}`, `export/manifest.json` `{"artifacts":[{"format":"f5-ckpt","path":"f5-ckpt"}]}`, `export/f5-ckpt/refs/{default.wav,default.txt,orphan.wav}`, `eval/results.json` `{"metrics":{"cer":0.0412}}`);
  `r-2` (cosyvoice, no export, `checkpoints/final/.complete`, prepared refs via `prepared_refs.json` `[{"role":"train","path":"<tmp>/prep"}]` with `<tmp>/prep/refs/spk.wav,.txt`);
  `r-3` asr run; `r-4` with `config.json` containing `{not json`; `r-5` tts f5 run with neither export nor final.

```python
def test_registry_lists_base_then_tts_runs(runs):
    labels = [e.label for e in registry(runs)]
    assert labels[:3] == [e.label for e in BASE_MODELS]
    assert labels[3:] == ["FT · cosyvoice · r-2 · farhan · final", "FT · f5 · r-1 · farhan · f5-ckpt export, eval CER 4.1%"]
def test_registry_skips_broken_runs(runs):
    assert not any(e.run in ("r-3", "r-4", "r-5") for e in registry(runs))
def test_refs_need_transcript(runs):
    f5 = next(e for e in registry(runs) if e.run == "r-1")
    assert [r.label for r in refs_for(f5, registry(runs))] == ["default"]
def test_prepared_refs_fallback(runs):
    cv = next(e for e in registry(runs) if e.run == "r-2")
    assert refs_for(cv, registry(runs))[0].text == "<spk transcript>"
def test_base_model_lists_all_run_refs(runs):
    es = registry(runs)
    assert sorted(r.label for r in refs_for(es[0], es)) == ["default (r-1)", "spk (r-2)"]
```
  (Set `r-2` mtime newer than `r-1` with `os.utime`; `r-2`'s config names dataset `farhan` too.)
- [ ] **Step 2: Run** `uv run pytest tests/test_registry.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per Interfaces and §3; unreadable JSON is treated as `{}` (as in `stt-playground/registry.py`); the "run failed" suffix uses stt-playground's rule.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(tts-playground): model registry and reference clips`

### Task 4: Worker loop

**Files:** Create `tts-playground/worker.py`, `tts-playground/tests/fake_worker.py`; Test `tts-playground/tests/test_worker.py`

**Interfaces:**
- Produces (`worker.py`):
  - `class Handler(Protocol)`: `load(ckpt: str, device: str) -> dict` (returns `{"sample_rate": int, "device": str, "gpu": str}`); `synth(text: str, ref_wav: str, ref_text: str, seed: int, nfe_step: int, emit: Callable[[np.ndarray], None]) -> None` (emit float audio, any number of times).
  - `serve(handler: Handler, inp: BinaryIO, out: BinaryIO) -> None`: loop of §4. `load` → `loaded` with `load_s`; `synth` → `A` frames (via `float_to_pcm16`) then `done {id, synth_s, audio_s}` (`audio_s` = samples / sample_rate); any exception → `error {id, message, trace}` and the loop continues; `quit` or EOF → return.
  - `main(argv: list[str]) -> None`: `argv[0]` in `{"f5","cosyvoice"}`; saves `sys.stdout.buffer` as `out`, sets `sys.stdout = sys.stderr`, then imports `worker_f5.F5Handler` / `worker_cosyvoice.CosyVoiceHandler` and calls `serve`.
- Produces (`tests/fake_worker.py`): runnable script `python fake_worker.py [--crash-on TEXT] [--hang-on TEXT] [--fail-on TEXT]` using `serve` with a `FakeHandler`: `sample_rate` 16000; synth emits 3 chunks of 0.1 s of 0.1-amplitude sine per sentence; `--fail-on` raises ValueError, `--crash-on` calls `os._exit(3)`, `--hang-on` sleeps 3600 s when the text contains TEXT.

- [ ] **Step 1: Write the failing tests** (drive `serve` in-process with `io.BytesIO` input built by `write_json`):

```python
def test_serve_load_synth_done():
    frames = run_serve([{"op":"load","ckpt":"x","device":"cpu"},
                        {"op":"synth","id":1,"text":"ক","ref_wav":"r.wav","ref_text":"খ","seed":0,"nfe_step":32},
                        {"op":"quit"}])
    assert frames[0][1]["ev"] == "loaded" and frames[0][1]["sample_rate"] == 16000
    assert [k for k, _ in frames[1:4]] == ["A", "A", "A"]
    done = frames[4][1]; assert done["ev"] == "done" and done["id"] == 1 and done["audio_s"] == pytest.approx(0.3)
def test_serve_error_keeps_running():
    frames = run_serve([load, synth(1, "boom"), synth(2, "ok"), quit], handler=FakeHandler(fail_on="boom"))
    errs = [f for k, f in frames if k == "J" and f.get("ev") == "error"]
    assert errs[0]["id"] == 1 and "boom" in errs[0]["message"]
    assert frames[-1][1] == {"ev": "done", "id": 2, **ANY_TIMES}
```
  (`ANY_TIMES`: assert keys `synth_s`, `audio_s` exist rather than exact equality.)
- [ ] **Step 2: Run** `uv run pytest tests/test_worker.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `serve`, `main` and the fake worker.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(tts-playground): worker loop and fake worker`

### Task 5: Worker client (process management)

**Files:** Create `tts-playground/client.py`; Test `tts-playground/tests/test_client.py`

**Interfaces:**
- Produces:
  - `class WorkerError(Exception)` (message includes the last 20 lines of the worker's stderr log on a crash).
  - `worker_command(family: str, repo: Path) -> list[str]` → `["uv", "run", "--project", str(repo/"backend/workers/backends"/family), "python", str(repo/"tts-playground/worker.py"), family]`.
  - `class WorkerClient`: `__init__(self, cmd: list[str], log_path: Path, timeout_s: float = TTS_SYNTH_TIMEOUT_S)`; `load(ckpt: str, device: str = "cuda") -> dict` (the `loaded` payload; raises WorkerError on `error`/exit); `synth(req: dict) -> Iterator[tuple[str, dict | bytes]]` yielding `("A", pcm)` then exactly one final `("J", done|error)`; `alive() -> bool`; `close() -> None` (`quit`, wait 5 s, kill). A reader thread pushes frames onto a queue; no frame within `timeout_s` → kill, raise WorkerError("no audio for N s"); process exit mid-synth → WorkerError.
  - `sample_rate: int | None` attribute set by `load`.

- [ ] **Step 1: Write the failing tests** (cmd = `[sys.executable, "tests/fake_worker.py", ...]`):

```python
def test_load_and_synth_stream():
    c = WorkerClient(fake_cmd(), tmp_log); info = c.load("x")
    frames = list(c.synth(req(1, "ক")))
    assert info["sample_rate"] == 16000 and [k for k, _ in frames] == ["A","A","A","J"] and frames[-1][1]["ev"] == "done"
def test_worker_crash_mid_synth():
    c = WorkerClient(fake_cmd("--crash-on", "x"), tmp_log); c.load("m")
    with pytest.raises(WorkerError): list(c.synth(req(1, "x")))
    assert not c.alive()
def test_synth_timeout_kills_worker():
    c = WorkerClient(fake_cmd("--hang-on", "x"), tmp_log, timeout_s=1); c.load("m")
    with pytest.raises(WorkerError, match="no audio for 1"): list(c.synth(req(1, "x")))
    assert not c.alive()
def test_close_stops_process():
    c = WorkerClient(fake_cmd(), tmp_log); c.load("m"); c.close(); assert not c.alive()
def test_worker_command_paths():
    assert worker_command("f5", Path("/r"))[:4] == ["uv", "run", "--project", str(Path("/r/backend/workers/backends/f5"))]
```
- [ ] **Step 2: Run** `uv run pytest tests/test_client.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `client.py` (`subprocess.Popen`, stdin/stdout pipes, stderr to `log_path` opened for append, `cwd` = tts-playground dir).
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(tts-playground): worker client with timeout and crash handling`

### Task 6: RealtimeTTS engine

**Files:** Create `tts-playground/engine.py`; Test `tts-playground/tests/test_engine.py`

**Interfaces:**
- Consumes: `WorkerClient` (Task 5).
- Produces:
  - `@dataclass class SentenceTiming: text: str; start: float; first_chunk: float | None; end: float; synth_s: float; audio_s: float; error: str | None` (monotonic seconds).
  - `class WorkerEngine(BaseEngine)`: `__init__(self, client: WorkerClient)`; `configure(ref_wav: str, ref_text: str, seed: int, nfe_step: int) -> None` (stored, sent with every synth); `synthesize(text: str, *args) -> bool` (puts each PCM chunk on `self.queue`, appends a SentenceTiming to `self.timings_log`, returns False on `error` frame or WorkerError and stores it in `self.errors`); `get_stream_info()` → `(pyaudio.paInt16, 1, client.sample_rate)`; `stop()` sets `self._stopped`: `synthesize` keeps reading to the final frame but stops queuing audio; `reset()` clears timings, errors and the stop flag; `get_voices()` → `[]`, `set_voice(v)` no-op; `engine_name = "tts-playground-worker"`.
  - Request ids increment from 1 per engine.

- [ ] **Step 1: Write the failing tests** (real `WorkerClient` on the fake worker):

```python
def test_synthesize_queues_chunks_and_records_timing(engine):
    assert engine.synthesize("ক।") is True
    assert engine.queue.qsize() == 3
    t = engine.timings_log[0]; assert t.text == "ক।" and t.first_chunk is not None and t.audio_s == pytest.approx(0.3)
def test_error_sentence_returns_false(engine_fail_on_boom):
    assert engine_fail_on_boom.synthesize("boom") is False and "boom" in engine_fail_on_boom.errors[0]
def test_stop_keeps_worker_in_sync(engine):
    engine.stop(); engine.synthesize("ক"); assert engine.queue.qsize() == 0
    engine.reset(); assert engine.synthesize("খ") is True and engine.queue.qsize() == 3
def test_stream_info(engine):
    assert engine.get_stream_info()[1:] == (1, 16000)
```
- [ ] **Step 2: Run** `uv run pytest tests/test_engine.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `engine.py`.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(tts-playground): RealtimeTTS engine backed by a worker`

### Task 7: Speak (one timed run through TextToAudioStream)

**Files:** Create `tts-playground/speak.py`; Test `tts-playground/tests/test_speak.py`

**Interfaces:**
- Consumes: `WorkerEngine` (Task 6), `textsplit.split` (Task 2), `runlog.log` (Task 1).
- Produces:
  - `PLAY_KWARGS: dict` — the Global Constraints pacing values plus `muted=True`, `tokenize_sentences=textsplit.split`.
  - `@dataclass class SpeakResult: text: str; normalized: str; sentences: list[SentenceTiming]; first_audio_ms: float | None; total_ms: float; audio_s: float; rtf: float | None; wav_path: Path | None; errors: list[str]`.
  - `class Speaker`: `__init__(self, engine: WorkerEngine, audio_dir: Path)`; `run(text: str, meta: dict) -> Iterator[np.ndarray | SpeakResult]` — yields int16 chunks as they arrive, then one SpeakResult last; logs one `speak` record (`meta` fields + §8 fields) and writes `<audio_dir>/<ts>-<meta["slot"]>.wav`; `stop() -> None` stops the stream and the engine.
  - Empty/blank text (after `bn_normalize`) → yields only a SpeakResult with `errors == ["nothing to speak"]`, no worker call, no log.
  - `first_audio_ms` = first `on_audio_chunk` − t0; `rtf` = Σ synth_s / audio_s (None when audio_s is 0).

- [ ] **Step 1: Write the failing tests** (fake worker through a real `TextToAudioStream(engine, muted=True)`):

```python
def test_speak_streams_and_measures(speaker, tmp_path):
    out = list(speaker.run("এক। দুই।", {"slot": "A"}))
    res = out[-1]; chunks = out[:-1]
    assert len(chunks) == 6 and [s.text for s in res.sentences] == ["এক।", "দুই।"]
    assert 0 < res.first_audio_ms <= res.total_ms and res.audio_s == pytest.approx(0.6)
    assert res.wav_path.exists() and sf.info(res.wav_path).samplerate == 16000
    assert json.loads(LOG.read_text(encoding="utf-8").splitlines()[-1])["event"] == "speak"
def test_speak_empty_text(speaker):
    out = list(speaker.run("   ", {"slot": "A"})); assert out[0].errors == ["nothing to speak"]
def test_speak_continues_after_sentence_error(speaker_fail_on_boom):
    res = list(speaker_fail_on_boom.run("boom। ঠিক।", {"slot": "A"}))[-1]
    assert len(res.errors) == 1 and res.audio_s == pytest.approx(0.3)
```
- [ ] **Step 2: Run** `uv run pytest tests/test_speak.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** with `stream.feed(normalized)`, `stream.play_async(on_audio_chunk=q.put, **PLAY_KWARGS)`, draining `q` until `stream.is_playing()` is False and the queue is empty. If RealtimeTTS ignores `tokenize_sentences` for the first fragment (spec §11), the first test catches it: fix by keeping `fast_sentence_fragment=False` and passing `minimum_first_fragment_length=10`.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(tts-playground): timed speak through TextToAudioStream`

### Task 8: F5 worker handler

**Files:** Create `tts-playground/worker_f5.py`; Test `tts-playground/tests/test_worker_f5.py` (light), `tts-playground/tests/test_smoke_gpu.py` (gpu, F5 part)

**Interfaces:**
- Consumes: `Handler` protocol (Task 4); from `mlops_backend.f5`: `hub_files`, `build_model`, `load_weights`, `pick_state_dict`, `read_weights`, `SAMPLE_RATE`; `app.core.backend_kit.hf_access.check_hf_access`; `f5_tts.infer.utils_infer`: `load_vocoder`, `preprocess_ref_audio_text`, `infer_process`.
- Produces: `resolve_f5(ckpt: str) -> tuple[str, str] | None` — local dir → (weights, vocab): `model.safetensors`+`vocab.txt` (f5-ckpt export) or `model_last.pt`+`vocab.txt` (final / update-N); a path that does not exist returns None (= hub id); a dir with neither raises `ValueError("no F5 weights (model.safetensors or model_last.pt) with vocab.txt in <dir>")`. `class F5Handler` implementing `Handler`: hub id → `check_hf_access` then `hub_files`; synth caches `preprocess_ref_audio_text` per (ref_wav, ref_text), seeds torch, `infer_process(..., nfe_step=nfe_step, mel_spec_type="vocos", show_info=quiet, device=device)`, emits once.
- The light test imports only `resolve_f5`, so `worker_f5.py` must import torch / f5_tts / mlops_backend inside methods.

- [ ] **Step 1: Write the failing light tests** for `resolve_f5`: export dir, final dir, missing path → None, empty dir → ValueError with the exact message.
- [ ] **Step 2: Run** `uv run pytest tests/test_worker_f5.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `worker_f5.py`.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Write `test_smoke_gpu.py::test_f5_base_speaks`** (`@pytest.mark.gpu`, skip without `TTS_SMOKE_REF`): `WorkerClient(worker_command("f5", REPO), log)`, load `ai4bharat/IndicF5`, synth one sentence with the smoke ref; assert a `done` frame and decoded audio > 0.5 s.
- [ ] **Step 6: Commit** `feat(tts-playground): F5 worker handler`

### Task 9: CosyVoice worker handler

**Files:** Create `tts-playground/worker_cosyvoice.py`; Test `tts-playground/tests/test_worker_cosyvoice.py` (light), `tests/test_smoke_gpu.py` (gpu, CosyVoice part)

**Interfaces:**
- Consumes: `Handler` (Task 4); `mlops_backend.cosyvoice.download_model`, `mlops_backend.prepare.cosyvoice.INSTRUCT`, `mlops_backend.compat` (`ensure_deepspeed_stub`, and whatever import-path setup `eval.py` relies on before `from cosyvoice.cli.cosyvoice import CosyVoice3` — read `mlops_backend/eval.py` and `compat.py` and do the same); `CosyVoice3`.
- Produces: `resolve_cosyvoice(ckpt: str) -> str | None` — existing dir with `cosyvoice3.yaml` → the dir; existing dir without → `ValueError("not a complete CosyVoice model dir (no cosyvoice3.yaml): <dir>")`; missing path → None (hub id → `download_model`). `class CosyVoiceHandler` implementing `Handler`: synth = `torch.manual_seed(seed)`, `for out in model.inference_zero_shot(text, INSTRUCT + ref_text, ref_wav, stream=True, text_frontend=False): emit(out["tts_speech"].squeeze(0).float().cpu().numpy())`; `nfe_step` ignored; `sample_rate = model.sample_rate`.

- [ ] **Step 1: Write the failing light tests** for `resolve_cosyvoice` (3 cases above, exact message).
- [ ] **Step 2: Run** `uv run pytest tests/test_worker_cosyvoice.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `worker_cosyvoice.py` (heavy imports inside methods).
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Add `test_smoke_gpu.py::test_cosyvoice_base_streams`**: load `kawshikbuet17/bengali-cosyvoice3-tts`; assert ≥ 2 `A` frames for a two-clause sentence (streaming works) and audio > 0.5 s.
- [ ] **Step 6: Commit** `feat(tts-playground): CosyVoice worker handler (streaming)`

### Task 10: Slots and the Gradio UI

**Files:** Create `tts-playground/slots.py`, `tts-playground/tts_ui.py`, `tts-playground/run.sh`, `tts-playground/README.md`; Test `tts-playground/tests/test_slots.py`

**Interfaces:**
- Consumes: Tasks 3, 5, 6, 7.
- Produces (`slots.py`, no gradio import):
  - `class Slot`: `__init__(self, name: str, repo: Path, logs: Path, spawn: Callable[[str], WorkerClient] | None = None)` (`spawn(family)` default builds `WorkerClient(worker_command(family, repo), logs/f"worker-{name}.log")`); `load(entry: Entry, warm_ref: Ref) -> str` (status line `loaded <label> on <gpu> in Xs, warm-up Ys`; reuses the client when the family is unchanged and alive, else closes it and spawns; runs warm-up synth id 0 with `warm_ref`, discards audio; logs `load`); `speak(text: str, ref: Ref, seed: int, nfe_step: int, ab_id: str | None = None) -> Iterator[np.ndarray | SpeakResult]`; `stop() -> None`; `close() -> None`; `entry: Entry | None`.
  - `class NotReady(Exception)` raised by `speak` with `"Load a model first."` or `"Pick a reference clip, or upload one with its transcript."` before any worker call.
  - `resolve_ref(choice: str, refs: list[Ref], upload_path: str | None, upload_text: str) -> Ref | None` (`UPLOAD` → Ref("upload", Path(upload_path), text) when both are given, else None).
- `tts_ui.py`: Blocks per §7 (header with `runlog.LOG_PATH`; tabs "Speak" and "A/B"; History dataframe with columns `slot, model, ref, chars, sentences, first audio ms, total ms, audio s, RTF`); streaming output `gr.Audio(streaming=True, autoplay=True)` fed by generator handlers yielding `(sample_rate, chunk)`; the A/B handler runs slot A's generator to completion, then slot B's; F5 steps slider visible only when the slot's family is f5; `demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7862)))`; `atexit` closes both slots.
- `run.sh`: `cd "$(dirname "$0")" && exec uv run python tts_ui.py`.
- README: what it is, the run command and SSH tunnel (`ssh -L 7862:localhost:7862`), env vars, `portaudio19-dev`, that each backend venv must be synced (`cd backend/workers/backends/<f5|cosyvoice> && uv sync`), what each metric means (§8), the log format, `uv run pytest -m gpu` with `TTS_SMOKE_REF`.

- [ ] **Step 1: Write the failing tests** (spawn = fake worker client):

```python
def test_speak_requires_model_and_ref(slot, ref):
    with pytest.raises(NotReady, match="Load a model first."): next(slot.speak("ক", ref, 0, 32))
    slot.load(F5_ENTRY, ref)
    with pytest.raises(NotReady, match="Pick a reference clip"): next(slot.speak("ক", None, 0, 32))
def test_load_reuses_worker_for_same_family(slot, ref, spawned):
    slot.load(F5_ENTRY, ref); slot.load(F5_RUN_ENTRY, ref); assert len(spawned) == 1
def test_load_other_family_replaces_worker(slot, ref, spawned):
    slot.load(F5_ENTRY, ref); slot.load(COSY_ENTRY, ref)
    assert len(spawned) == 2 and not spawned[0].alive()
def test_warmup_not_in_speak_audio(slot, ref):
    slot.load(F5_ENTRY, ref); out = list(slot.speak("এক।", ref, 0, 32)); assert len(out) == 4
def test_resolve_ref_upload_needs_text():
    assert resolve_ref(UPLOAD, [], "/x.wav", "  ") is None
```
- [ ] **Step 2: Run** `uv run pytest tests/test_slots.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `slots.py`, then `tts_ui.py`, `run.sh`, README.
- [ ] **Step 4: Run** `uv run pytest -v` — Expected: all light tests PASS. Then `uv run python -c "import tts_ui"` — Expected: exits 0 (builds the Blocks without launching; launch only under `if __name__ == "__main__"`).
- [ ] **Step 5: Commit** `feat(tts-playground): slots and Gradio UI (Speak, A/B, history)`

### Task 11: VM verification (user)

The user runs these on the VM (GPU may be busy: ask first):
- [ ] `cd backend/workers/backends/f5 && uv sync`; same for `cosyvoice`; `cd tts-playground && uv sync`.
- [ ] `TTS_SMOKE_REF=/path/ref.wav uv run pytest -m gpu -v` — Expected: both smoke tests PASS.
- [ ] `./run.sh`, tunnel, open `http://localhost:7862`: load each base model and one fine-tuned run, speak two sentences, run one A/B; check that audio starts before the text is finished and that `logs/tts.jsonl` has `load` and `speak` records.
