# Real-estate agent optimization report

Date: 22 December 2026. Branch: `feat/realestate-optimization` (from `main` 8c03bb5). Merged into `main`, not deployed on the VM yet.

**Result:** with GPT-6 Luna, the optimized agent gets 94% of text turns right, against 53–69% for the current setup
(gpt-oss-120b). In voice tests it completed 3 of 3 bookings, against 0 of 3. The typical wait barely changed
(2.19 s to 2.09 s). Testing stopped early, so some checks are missing (section 6).

## 1. What was done

- Branched from `main` and tested on a separate copy of the database.
- Wrote 15 scripted conversations of at most 20 customer messages each: normal bookings, wrong dates and numbers,
  off-topic questions, prompt attacks, English/Banglish and cold calls.
- Ran voice calls through the real call connection with Whisper OpenSLR (`r-5af3e11f`), TTS `r-aebbf032` and the
  reference voice Sonya (salam).
- Measured the original code, fixed what failed, then measured again.

## 2. Problems and fixes

### Accuracy and call flow

| Problem found | Cause | Fix |
|---|---|---|
| "জি", "না" and digits-only answers got no reply | The noise filter counted letters only, not vowel signs or digits | They now count as answers |
| Spoken phone numbers came out wrong | Whisper OpenSLR garbles digit strings | Two other Whisper models re-read the number; if it is unclear, the agent asks again |
| Long numbers were cut off (introduced during this work) | Output was capped at 100 tokens | Follows `model-specification/STT/whisper-specs.md`: `max_length` 880, 10 s windows |
| The agent could not be interrupted | The feature was never switched on | On, including during the greeting |
| "হুম" cut the agent off, then silence (appeared once interruptions were on) | A short sound counted as an interruption | The agent now carries on, though "হুম" can still cut in |
| A 1.2 s pause lost half the request | Each half was treated as its own turn | The halves are joined |
| The agent forgot names and flats in long calls | It kept only 10 turns | It keeps 40 |
| The last exchange of a call was never saved | Saving stopped before the final turn was written | It waits for that turn |
| Calls ended silently or did not hang up | The LLM skipped the goodbye or the hang-up step | Both are now enforced |
| "I'm busy" ended the call with an invented callback time (partly introduced during this work) | The LLM made up a time, and the new hang-up rule then ended the call | No automatic hang-up after an action; the instructions now require the customer's own time |
| The voice stumbled on dashes and Hindi letters | The LLM writes them | Cleaned before speaking |

### Speed

| Problem found | Fix |
|---|---|
| Luna was sent to slow hosts (1.45–1.76 s to its first word) | Fixed to the fastest host (0.68–0.79 s) |
| The first reply of a call took 6–8 s | The prompt is sent ahead while the greeting plays |
| About 1 in 10 replies stalled for 3–4 s | A second request goes out after 1.3 s, and the first to answer is used |
| Silence during searches and bookings | A short filler plays, such as "জি, একটু দেখছি।" |

### Off switches (`realestate-agent/.env`)

| Setting | Default | Controls |
|---|---|---|
| `VOICE_BARGE_IN`, `VOICE_BARGE_IN_MS` | on, 400 | Interrupting the agent |
| `VOICE_FILLERS` | on | Filler phrases |
| `VOICE_LLM_HEDGE_MS` | 1300 (0 = off) | The second request when the LLM stalls |
| `VOICE_PHONE_STT` | built-in pair (off = none) | The phone number reader |

## 3. Before and after

### Text conversations

| | Before: gpt-oss-120b, run 1 / run 2 | Before: Luna | After: Luna |
|---|---|---|---|
| Correct turns | 69% / 53% | 86% | **94%** |
| Goals reached | 12/15 / 17/30 | 13/15 | **25/30** |
| First sentence, median | 2.00 / 1.33 s | 2.95 s | 1.72 s |
| First sentence, slowest 10% from | 4.44 / 2.68 s | 4.37 s | 2.81 s |

### Voice calls (3 calls, 31 turns)

| | Before: gpt-oss-120b | Before: Luna | After: Luna |
|---|---|---|---|
| Typical wait (median) | 2.19 s | 4.50 s | **2.09 s** |
| Slowest 10% from | 2.93 s | 5.86 s | 2.90 s |
| Longest wait | 3.67 s | 6.67 s | 4.02 s |
| Correct bookings | 0/3 | 0/3 | **3/3** |
| Correct turns | 17/31 | 18/31 | 25/31 |
| Turns with no reply | 2 | 1 | 0 |

### Specific behaviours

| | Before | After |
|---|---|---|
| Phone numbers read correctly | 1/216 | 189/216 (6 wrong, 21 not read) |
| Interrupting the agent | Never worked | Stops in about 0.6 s |
| 1.2 s pause mid-sentence | Second half lost | Joined |
| Background noise only | No false turns | No false turns |

## 4. LLM comparison (original code, 15 conversations each)

| LLM | Correct turns | First sentence, median | Cost |
|---|---|---|---|
| **GPT-6 Luna** | **86%** | 2.95 s | $0.074 |
| gpt-oss-120b | 69% | 2.00 s | $0.152 |
| DeepSeek V4.1 Flash | 61% | 1.10 s | $0.247 |
| Nemotron 3.5 Lightning | 31% | 0.63 s | $0.015 |

Recommendation: Luna. It was the most accurate and the second cheapest, and the fixes remove most of its delay.

## 5. How far to trust these numbers

- **Small samples:** the voice result is only 3 calls. gpt-oss scored 69% and 53% on the same original code.
- **Synthetic callers:** real callers will be harder to understand. The number reader was also tuned on some of its
  test clips.
- **Not identical voice tests:** the "after" caller could repeat a phone number when asked; the "before" caller could
  not. One of the three bookings needed that.
- **Fillers:** on search and booking turns, the "after" wait runs to the filler, not the full answer.
- **Scoring:** faults in the scoring were corrected, with the same corrections applied to the saved text runs.

## 6. Not finished

- **Sonya (take2):** the run was stopped, so there are no results.
- **Not tested:** background noise during speech, a second customer voice, and fillers on versus off.
- **Latest fixes:** saving the last exchange, the hang-up change and the callback wording have not been tried in a full
  LLM call.
- **20-turn conversation:** it still fails in the results above. The test was not using the longer memory; that is
  fixed but was not rerun.
- **Unit tests:** all 208 voice tests pass. The other suites have 3 failures from packages or data missing on the VM,
  and 1 from a test that was already unreliable. A timing test failed once, then passed 3 reruns.

## 7. Cost and next steps

About $2.00 of the $4 limit was spent. The OpenRouter workspace has a $2 daily budget that resets at 00:00 UTC (6 AM in
Dhaka). When it is used up, the live agent's cloud LLM stops replying too.

1. After the reset, run the missing tests, starting with Sonya (take2).
2. Deploy `main` on the VM.
3. Then switch the dashboard LLM to `gpt-6-luna`. Doing this before deploying would make calls slower.

How to rerun the benchmarks: `realestate-agent/voice/bench/README.md`.
