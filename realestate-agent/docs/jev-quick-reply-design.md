# Jev pipeline: early lookups and model-written quick lines

Status: built 2026-12-23 on `feat/realestate-jev`. **Off by default.** Tested offline and as text with the real models; not yet in a spoken call.

## The switch

| | Where | Off (default) | On |
|---|---|---|---|
| Real estate | Dashboard, Chatbot page, Model and voice tab, "Jev pipeline" and its model | the main LLM alone, fixed "one moment" clips | this pipeline, from the next call |
| Voice agent | "Jev pipeline" under tool calling, or `JEV_ENABLED=true` | the main LLM alone | this pipeline, from the next message, while tool calling is on |

Without an OpenRouter key it stays off. The code is `voicebot/jev` (shared), with one profile per agent: `revoice/jev_profile.py` and
`voicebot/jev/shop.py`.

## One turn

```
transcript -> at once, side by side:
   main LLM       all tools, exactly as with the pipeline off
   Jev            next step + several requests?       (typesafe/jev-1.16)
   quick model    one short line                      (google/gemini-3.5-flash-lite)
   quick model    the lookup's arguments, JSON
-> Jev sure of one lookup and valid arguments, before the main LLM has answered: run it, drop the main LLM's first request
-> otherwise the main LLM's own choice counts
```

Because the main LLM starts at the same moment, a slow, unsure or failed small model costs no time.

## Rules

- Started early: read-only lookups only, p >= 0.7, one request, arguments that fit the tool. Bookings, orders and ending a call never.
- The line is said before the main LLM has picked a tool only if Jev is nearly certain one is coming (lookup 0.7, other step 0.95),
  else when the tool runs. If the tool is not what Jev expected, the line is written again for it.
- One line a turn; a second only if tools start again more than 3 s after the first. Never one of the last three.
- Code drops a line with Latin letters, a question, money, a result, a promise, a finished action, a number or area nobody said, or over
  5 words. A dropped or late line is silence.
- The line is in the call log, not in the main LLM's history. Phone numbers are hidden from the small models.
- A TTS that cannot speak beside a reply (not a worker model) keeps the fixed clip.

## Measured 2026-12-23 (text, real models)

- Jev: 40 of 40 labelled messages right, 13 of 16 searches sure enough to start, 0 wrong starts, median 0.29 s.
- Quick line: median 0.48 to 0.52 s. 12 of 13 usable in the last check; the other was too long and dropped.

| 40 messages, 5 conversations, GPT-6 Luna | Off | On |
|---|---|---|
| First sentence of the answer, tool turns (median) | 1.87 s | 1.69 s |
| Replies that passed every check | 39 | 38 |
| Searches started early | - | 16 |
| Cost per message | $0.0002 | $0.0009 |

Both failures with it on were needless searches for other cities; the rule was corrected and the 16 messages of those two conversations then
all passed (tool turns 1.80 s, against 1.87 s off). "On" leaves out what OpenRouter bills for dropped main LLM requests.
The line makes the first sound come sooner, but the answer waits until it has been said: hence at most 5 words. By the voice's usual pace the
answer is then heard at about the same time as today. Only a spoken test can confirm that.

Quick models tried: Gemini 3.5 Flash Lite (chosen), Gemini 2.5 Flash Lite (slower, weaker wording), Claude Haiku 5.5 (1.2 s),
GPT-4.1 nano (wrong arguments), Mistral 5 nano (cut off).

Repeat: `python -m bench.intent_bench --jev --max-usd 0.002` and `python -m bench.text_bench --llm gpt-6-luna [--jev] --max-usd 0.02 --out FILE`.
