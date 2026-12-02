# VM checks runbook

Run these on the VM, in order, each passing before the next. Run GPU steps only when the GPU is free. Paths are from `voice-agent/`; `PY=.venv/bin/python` and server commands run in `server/` (`cd server`, `PY=../.venv/bin/python`).

## 1. VM prerequisites

```
scripts/check_vm.sh
```

Pass: the last line starts with `OK`. It covers `nvidia-smi`, the Docker nvidia runtime, disk, and the `backend/workers/backends/{f5,chatterbox,cosyvoice}/.venv` directories.

## 2. LLM check and LLM_MAX_TOKENS

```
cd server && $PY -m voicebot.bn.llm_check
```

Pass: 20 replies in `logs/llm_check.jsonl`, all rows with `tokens_source` `usage`. Read the replies (Bangla quality, Bangla script only). Decide `LLM_MAX_TOKENS` from the summary (replies with `finish_reason` `length`): set it in `.env`, update the spec §5.1, and rerun with `--max-tokens N` to confirm. Weak Bangla: try another GGUF via `LLAMA_HF_REPO`.

## 3. STT checks

The two recorded turns live on the VM at `stt-playground/logs/audio/20261127-054133-755.wav` and `20261127-055458-311.wav`. They are not in git. Copy them to a durable place first:

```
mkdir -p voice-agent/bench/clips
cp stt-playground/logs/audio/20261127-054133-755.wav stt-playground/logs/audio/20261127-055458-311.wav voice-agent/bench/clips/
```

Checks (from `model-specification/STT/whisper-specs.md`):

- Token cap: a long utterance is cut at 224 tokens with `max_length` 448 and ends naturally with 880. Pass: `stt_windows.jsonl` shows the natural end, no truncation.
- Pause drop: speech after a pause is not dropped. Pass: the transcript has every phrase of the clip.
- No false retries: `stt_retries` is 0 in the turn record on clean speech.
- Streaming latency: feed both clips through the bot (step 6 path) and run `latency_report`. Pass: the final transcript is available shortly after the end of speech (chunks already decoded at pauses; compare with the non-streaming time in `stt_windows.jsonl`).

## 4. TTS checks

From `model-specification/TTS/indicf5-specs.md`:

- CER: synthesize 3 sentences from `bench/sentences.txt`, transcribe with Whisper. Pass: CER about 0.05.
- Trailing silence: pass: about 0.6 s at sentence boundaries, no clipped ends.
- First audio: pass: under about 2 s from the end of the LLM sentence (`tts_first_audio` in the record).
- Vocab: pass: no characters missing from IndicF5's `vocab.txt` after `f5_text` (the LLM check reports this too).
- One Chatterbox sentence and one CosyVoice sentence through the UI model switch. Pass: audible Bangla speech, no worker crash in `logs/tts-worker-<family>.log`. Chatterbox endings may garble (known issue).

## 5. Bangla RAG

Upload 3 Bangla documents with known answers in the RAG tab with embedder `hf:BAAI/bge-m3`. Ask one question per document. Pass: each retrieval returns the right document at the top and the answer uses it.

## 6. WAV smoke turn

Feed a recorded Bangla WAV (a clip from step 3) through the browser audio path (the UI, or the `/call` page with a virtual microphone). Pass: one complete `logs/turns.jsonl` record with the STT chunk timings, TTS sentence timings, GPU fields and the reply audio played.

## 7. Through the tunnel (by the user)

`ssh -L 8020:localhost:8020 -L 5180:localhost:5180 xr23@<vm-ip>`, then `http://localhost:5180`:

- Voice turns in Bangla; barge-in `off` and `onset`.
- Diarization with one and two speakers.
- A RAG question.
- Model switches (STT, TTS) and "Rescan runs".
- The `/call` page.
- `latency_report` against the reference's `turns.jsonl`.

Record measured numbers and every fix found in the matching `model-specification/` file.
