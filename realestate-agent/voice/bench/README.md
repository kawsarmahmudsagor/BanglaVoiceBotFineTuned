# Call benchmarks

Run on the VM from `realestate-agent/` with `.env` loaded, `PYTHONPATH=voice` and `DATABASE_URL` pointing at a **test copy**
of the database: scripted calls write bookings (`text_bench` refuses the live name). LLM calls cost OpenRouter credits.

- `text_bench`: 18 scripted conversations through the real prompt, tools and LLM, no audio. `rescore` corrects runs saved
  before 2026-12-22's harness fixes.
- `text_bench --ollama gemma4:26b`: the same on a local Ollama model, no credits. Gemma skips more tool calls than Luna, so compare
  one prompt with another, not with the Luna numbers below.
- `customer_audio` then `voice_bench`: synthesized customer speech over the call WebSocket (latency = last speech sample
  sent to first reply audio), `--special` for interruptions, noise and pauses, `--snr` for background noise.
- `text_bench --jev --max-usd X`: the same with the Jev pipeline on; `intent_bench`: Jev, the lookup arguments and the quick line alone
  (results in `docs/jev-quick-reply-design.md`).
- `phone_stt synth` then `phone_e2e`: spoken phone numbers. `llm_probe`: LLM latency per OpenRouter host.

## Results 2026-12-22 (RTX 5090, STT r-5af3e11f, TTS r-aebbf032, Sonya(salam))

| | before, gpt-oss-120b | before, gpt-6-luna | after, gpt-6-luna |
|---|---|---|---|
| Text: turns correct | 69% and 53% (2 runs) | 86% | 94% (2 repeats) |
| Voice, 3 calls: latency p50 / p90 / max | 2.19 / 2.93 / 3.67 s | 4.50 / 5.86 / 6.67 s | 2.09 / 2.90 / 4.02 s |
| Voice: calls that reached a correct booking | 0/3 | 0/3 | 3/3 |
| Spoken phone numbers read | 1/216 | 1/216 | 189/216 (6 wrong) |

The customer is synthesized speech, cleaner than real callers, and the samples are small. In the "after" voice run the
caller repeats a number when asked; the "before" runs had no repeat step.

## Speaker diarization

`voice_bench --voice farhan --other lina` plays a second person into a call: they must be ignored and unable to interrupt, unlike the
customer. `python -m bench.diar_bench --speaker NAME=WAV_DIR ...` scores the model alone on calls built from single-speaker clips.
On 2026-12-22 (4 voices, 12 calls of 20 turns): 0 of 189 customer turns wrongly ignored, about 1 GB of VRAM, 0.36 x real time
with 3 calls at once.

## Speaker isolation

`python -m bench.iso_bench --speaker NAME=WAV_DIR ...` scores the other choice, by loudness, on the same kind of calls. On 2026-12-22 (the
same 4 voices, 24 calls of 20 turns per row; the customer's own loudness varies by +-4 dB):

| The other person is quieter by | Customer turns wrongly ignored | Other people's turns ignored |
|---|---|---|
| 8 dB | 0 of 314 | 12 of 166 |
| 14 dB | 0 of 314 | 75 of 166 |
| 20 dB | 0 of 314 | 131 of 166 |
| 30 dB | 0 of 314 | 166 of 166 |

Part of the misses are takeovers: three turns in a row by somebody else are answered from the third on. `voice_bench --other lina --other-db -20`
plays the same into a real call.
