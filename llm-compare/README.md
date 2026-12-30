# llm-compare: Gemma 4 E4B base vs fine-tuned checkpoints

Runs the same fixed queries through several GGUF models in llama-server and writes a report with metrics and every
output side by side. Standard library only; the mock shop, tools and prompts are imported from
`voice-agent/server/voicebot/shop`, so the test matches what the voice agent sends.

## Tracks

| Track | File | Turns | What it tests |
|---|---|---|---|
| A | `cases_chat.json` | 25 (22 conversations) | Sellora prompt + knowledge-base notes (`voice-agent/mock_rag.txt`, the paragraphs that answer the question): store facts, things not in the notes (must not invent), general support, a 4-turn sale |
| B | `cases_tools.json` | 26 (6 conversations) | Seller prompt + the 12 trained tools, answered by `MockShop`: product search, stock, delivery, offers, placing an order, existing orders (tools unseen in training) |
| C | built from `sellora-ecommerce@v1` | 20 | One test-split row per category (the 20 biggest), scored with chrF against the reference reply |

Every model gets every track, so each checkpoint is also tested outside the setup it was trained for.

## Metrics

Per turn, from the text: expected facts found (`expect` groups), forbidden statements (`forbid`), invented numbers
(numbers not in the prompt, notes, conversation or tool results), markdown, emoji, thinking-channel leak, empty,
hit max_tokens, তুমি (informal), Bangla letter share, sentences, chars, latency, decode tok/s.
Track B also: right first tool (or none), right tool anywhere in the turn, right arguments, invalid JSON calls,
calls the shop rejected. Track C: chrF. Optional LLM judge (`judge` command): correct / grounded / natural, 0-2 each.

Text-match metrics miss correct answers in other words; read the outputs in `report.md`.

## Run

```
# PC (RTX 4060): GGUFs copied to var/llm-compare/models, llama.cpp b13146 win cuda-12.4 in var/llm-compare/llama.cpp
python -X utf8 llm-compare/compare.py run --config llm-compare/models.local.json --out var/llm-compare/run-<date>

# VM (RTX 5090), from the repo checkout, when the GPU is free: llama.cpp server-cuda image, GGUFs read in place
python3 llm-compare/compare.py run --config llm-compare/models.vm.json --out var/llm-compare/run-<date>

# Re-render the report; optional judge (e.g. gemma4:26b on the VM host Ollama)
python -X utf8 llm-compare/compare.py report --out var/llm-compare/run-<date>
python -X utf8 llm-compare/compare.py judge --out var/llm-compare/run-<date> --judge-url http://127.0.0.1:11434/v1 --judge-model gemma4:26b
python -X utf8 llm-compare/compare.py list
```

`run` resumes: models already in `results.jsonl` are skipped. Output: `results.jsonl` (every turn, tool calls,
timings), `summary.json`, `report.md`, `llama-server-<model>.log`.

Decoding: temperature 0, top_p 1, max_tokens 384, seed 7, `chat_template_kwargs {"enable_thinking": false}`,
context 8192. The voice agent uses temperature 0.7 / top_p 0.8 / max_tokens 256; greedy is used here so runs repeat.
