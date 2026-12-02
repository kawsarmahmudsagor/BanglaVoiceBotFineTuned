# VM checks runbook

Run these on the VM, in order, each passing before the next. Run GPU steps only when the GPU is free. Paths are from `voice-agent/`; server commands run in `server/` (`cd server`) with `../.venv/bin/python`.

## 1. VM prerequisites

```
scripts/check_vm.sh
```

Pass: the last line starts with `OK`. It covers `nvidia-smi`, the Docker nvidia runtime, disk, and the `backend/workers/backends/{f5,chatterbox,cosyvoice}/.venv` directories.

## 2. LLM check and LLM_MAX_TOKENS

```
cd server && ../.venv/bin/python -m voicebot.bn.llm_check
```

Pass: 20 replies in `logs/llm_check.jsonl`, all rows with `tokens_source` `usage`. Read the replies (Bangla quality, Bangla script only). Decide `LLM_MAX_TOKENS` from the summary (replies with `finish_reason` `length`): set it in `.env`, update the spec §5.1, and rerun with `--max-tokens N` to confirm. Weak Bangla: try another GGUF via `LLAMA_HF_REPO`.

## 3. STT checks

The two recorded turns live on the VM at `stt-playground/logs/audio/20261127-054133-755.wav` (18.4 s) and `20261127-055458-311.wav` (14.8 s, has a 0.4 s pause before its last phrase). They are not in git. Copy them to a durable place first:

```
mkdir -p voice-agent/bench/clips
cp stt-playground/logs/audio/20261127-054133-755.wav stt-playground/logs/audio/20261127-055458-311.wav voice-agent/bench/clips/
```

Checks (from the P1 to P7 verification list in `model-specification/STT/whisper-specs.md`). Re-run them after any faster-whisper or ctranslate2 upgrade (pinned 1.2.1 and 4.9.1).

- **Token cap (P1).** The bot's fixes are always on, so `stt_windows.jsonl` cannot show the 224 cut. Decode the 18.4 s clip `20261127-054133-755.wav` directly with a `WhisperModel` loaded from the CT2 cache (`VOICE_CT2_CACHE`), first with `max_length=448`, then with `max_length=880` (set after construction). Pass: 448 stops at exactly 224 tokens; 880 ends naturally with fewer than 440 tokens. If the 448 result changes, the halving rule changed: recompute the cap.
- **Pause drop (P2).** Decode `20261127-055458-311.wav` with 10 s windows (the bot's default). Pass: the phrase after the pause, `সেটা জন্যই মিল্লি টেস্ট করা`, is in the transcript.
- **Latency (P7 and safeguards).** Pass: a normal 15 to 18 s turn costs about the same with and without the safeguards (measured 0.37 s vs 0.37 s and 0.32 s vs 0.31 s on the RTX 5090). Through the bot, the time from speech end to text is dominated by the turn-end silence wait (`STT_SILENCE_SEC`), because the chunks are already decoded; see `latency_report`.
- **No false retries (P4).** Pass: the two clips log `retries: []` in `logs/stt_windows.jsonl` and `stt_retries` is 0 in their turn records.

## 4. TTS checks

From `model-specification/TTS/indicf5-specs.md`:

- CER (T1): synthesize 3 known sentences from `bench/sentences.txt` and transcribe them with a Bangla Whisper. Pass: CER about 0.05. A CER near 1.0 means garble (the attention layout is wrong).
- Trailing silence (T5, T6): generate a reply of 3 or more sentences, listen to every boundary and the end, and measure the trailing silence of each sentence. Pass: most sentences end with 50 to 250 ms of silence, not under 20 ms (0.25 s is kept after the trim, plus a 0.2 s inter-sentence gap).
- First audio: pass: 1.2 to 1.8 s after the text arrives (the time to generate the whole first sentence).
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
