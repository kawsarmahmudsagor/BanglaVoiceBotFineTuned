# Gemma 4 E4B-it in the Bangla e-commerce voice bot: settings, tools, problems and fixes

This spec records everything learned while fine-tuning `google/gemma-4-E4B-it` on the MLOps platform and serving
it with llama.cpp. It covers the training and serving settings to use, the tool set the model is trained on, and
every problem found, with its cause and its fix. Before production, work through the checklist at the end. Each
setting is there for a specific reason, and leaving one out brings its problem back.

Keep this file current: update it after every fix, new finding or decision about this model.

The reference code:
- Training backend: `backend/workers/backends/unsloth/mlops_backend/`: `models.py` (model list and per-model
  Unsloth env), `phases.py` (sets that env), `llm.py` (train and eval), `export.py`, `prepare/chat.py`.
- Catalog entry: `catalog/llm/gemma-4-e4b-it.yaml`.
- Voice agent LLM client: `voice-agent/server/voicebot/` (llama-server via `LLAMA_*` settings in `.env`).

Tested 2026-12-09 on the RTX 5090 VM (32 GB): unsloth 2026.11.9, unsloth-zoo 2026.11.9, transformers 5.17.0,
trl 1.15.0, torch 2.7.1+cu128, llama.cpp image `ghcr.io/ggml-org/llama.cpp:server-cuda` (image id `0eee1b477a28`).

## 1. Status

| Item | State |
|---|---|
| Training backbone (LoRA train, eval, merged + GGUF export, warm start) | **Works.** Main `3669ccd`, smoke runs `r-2905e70c` and `r-98940898` |
| Tool-call format: platform prep, HF generate, llama-server `--jinja` | **Works.** Format test run `r-9ee46006` (section 5) |
| Seller-style e-commerce dataset | **Built**: `seller-ecommerce@v2` (section 2a, 6) |
| Tool-call evaluation in the platform | **Works** (G5 fixed; section 7) |
| Experiment B (style + tool calls) | **First run done**: `r-48218d8d`, call_exact 0.90 vs base 0.05; overfits after ~1 epoch (G12) |
| Voice agent serving a fine-tuned Gemma 4 | **Tool calling built** (2026-12-10, main): the 12 trained tools + a mock shop, the training prompt, thinking off per request (G4). Live check on the VM pending; G6, G7 open |

## 2. Runs

| Run | Purpose | Data | Settings | Result |
|---|---|---|---|---|
| `r-2905e70c` | infrastructure smoke | `smoke-chat` v1 | LoRA r16/a32, lr 1e-5, 20 steps, max_seq_len 512 | eval loss 4.70 vs base 4.87; merged 16.0 GB, Q4_K_M GGUF 5.34 GB |
| `r-98940898` | warm start from `r-2905e70c` | same | same | eval loss 4.08 vs parent 4.70 |
| `r-9ee46006` | tool-call format test | `toolfmt-synthetic` v1 | LoRA r16/a32, lr 2e-4, 40 steps, max_seq_len 2048 | eval loss 0.047 vs base 2.28 (overfit on purpose); correct tool calls in HF and llama-server |
| `r-28af04b6` | eval check (cancelled in the baseline pass) | `seller-ecommerce` v2 | as below, 100 steps | tuned only: 73/80 gold-call turns exact |
| `r-48218d8d` | Experiment B, first full run | `seller-ecommerce` v2, eval = its `test` (200 points) | LoRA r16/a32, lr 2e-4, 2 epochs = 306 steps, batch 2 x accum 4, max_seq_len 4096; 31 min train, 68 min total | see below; Q4_K_M GGUF 5.34 GB |

`r-48218d8d` vs untuned base (same 200 test points):

| Metric | Tuned | Base |
|---|---|---|
| eval_loss (test) | 0.320 | 2.384 |
| tool/decision_acc | 0.965 | 0.700 |
| tool/call_exact | 0.900 | 0.050 |
| tool/name_f1 | 0.950 | 0.250 |
| tool/arg_acc | 0.974 | 0.942 (on its few calls) |
| tool/missed_call_rate | 0.050 | 0.750 |
| tool/false_call_rate | 0.025 | 0.000 |
| tool/ungrounded_number_rate | 0.000 | 0.000 (see G13) |
| avg_reply_chars | 60 | 88 |
| markdown / emoji | 0 / 0 | 0.008 / 0.008 |

Of the 8 non-exact call turns: 3 are close search wording (kitten food vs cat food, doorbell vs calling bell, "moshari"),
1 is return vs exchange, 2 asked the budget first instead of searching (the source does both: 726 train rows ask first,
493 search first), and 2 are real misses: "আমাদের নিজেদের তোলা ছবি" without calling send_product_media, and the
invented "আমরা প্রায় ৪ বছর ধরে আছি" instead of get_shop_policy (that line is in 88 train rows, G14). The 3 false calls are
defensible: check_availability when the buyer picks a colour (2), search instead of asking the budget (1).

Failed runs kept on the VM for reference: `r-9c42e324` (G1), `r-eead2f0f` (G2), `r-7c70cce2` (G3).

Each run lives in `/srv/mlops/runs/<run>/`: `checkpoints/final/` (LoRA adapter, use as `init_from`),
`export/merged-safetensors/`, `export/gguf_gguf/gemma-4-E4B-it.Q4_K_M.gguf` (the file to serve) and
`export/gguf_gguf/gemma-4-E4B-it.BF16-mmproj.gguf` (vision projector, not needed for text).

## 2a. Datasets

Copies of every dataset version are in `datasets/<dataset>/v<N>/` next to this file (see `datasets/README.md`).
Add a row for each new version and say what it changed.

| Dataset version | Platform ref, hash | Rows (train/val) | Runs | Problems found / improvements |
|---|---|---|---|---|
| `smoke-chat` v1 | `smoke-llm-sft-1796798693@v1`, `efcf87eadc5fbc42` | 16 (12/2) | `r-2905e70c`, `r-98940898` | exposed G1-G3; pipeline works after fixes |
| `toolfmt-synthetic` v1 | `g4-toolfmt-1796804411@v1`, `5019ccbd8d9bea89` | 20 (14/4) | `r-9ee46006` | tool-call format works end to end; found G4, G5 |
| `seller-ecommerce` v1 | `seller-ecommerce@v1`, `d407ebb4d7928244` | 1,282 (1,219/25, test 38) | none (do not train) | 472 of 500 conversations; Sales Assistant prompt; **G11: dependent calls in one step** |
| `seller-ecommerce` v2 | `seller-ecommerce@v2`, `b495f5fb2c472e75` | 1,282 (1,219/25, test 38) | none yet | v1 with dependent calls in later steps (G11 fixed); use this one |

## 3. Training settings

Recommended starting point for the real dataset (from the catalog entry and the Unsloth Gemma 4 guide; confirm with
experiments A-D, section 7):

| Setting | Value | Why |
|---|---|---|
| `method` | `lora` (16-bit LoRA) | E4B fits easily in 32 GB; qlora not needed |
| `lora_r` / `lora_alpha` | 16 / 32 | |
| target modules | `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` | language layers only; these names match no vision or audio layer |
| `learning_rate` | 2e-4 | standard LoRA rate; the smoke runs used 1e-5 only to stay short |
| `epochs` | 2-3 | more risks losing general instruction following |
| `max_seq_len` | 4096 | system prompt + tool definitions + a 10-18 turn conversation |
| batch | platform default (2 x grad-accum 4) | |
| chat template | `gemma-4` (thinking off) | train on the final visible answer only |
| loss | assistant turns only (platform default) | tool results, system, tools and user text are masked |

Required environment, set automatically for this model by `ModelInfo.unsloth_env` in `models.py`:
- `UNSLOTH_COMPILE_DISABLE=1` (G1)
- `UNSLOTH_DECODE_CUDA_GRAPHS=0` (G3)

Anything that loads Gemma 4 with Unsloth outside the platform (scripts, notebooks) must set both before
`import unsloth`.

Expected numbers: one training step (batch 8, ~500 tokens) takes about 2.5 s on the 5090. Exports take about 5 min
and about 37 GB per run (merged 16 GB, a second 16 GB merged copy inside `export/gguf/`, GGUF 5.3 GB, mmproj
1 GB) (G9).

## 4. Serving settings (llama.cpp)

| Setting | Value | Why |
|---|---|---|
| model file | `export/gguf_gguf/gemma-4-E4B-it.Q4_K_M.gguf` | |
| `--jinja` | required | uses the GGUF's Gemma 4 template, which parses tool calls into OpenAI `tool_calls` |
| thinking | **off**: `chat_template_kwargs: {"enable_thinking": false}` per request, or `--chat-template-kwargs '{"enable_thinking":false}'` on the server | G4 |
| `--no-mmproj` | yes | text only; saves about 1 GB VRAM |
| context `-c` | 4096 or more | as in training |
| tools | send the exact tool definitions from section 5, in the same order | the model learned these names and argument names |
| tool arguments | arrive as a JSON string in `tool_calls[].function.arguments` | standard OpenAI format |
| tool results | `{"role": "tool", "tool_call_id": ..., "content": "<JSON string>"}` | same shape as training |

Verified 2026-12-09 on `r-9ee46006`: non-streaming and streaming both return `finish_reason: "tool_calls"` with
parsed calls, for example `search_products {"max_price":4500,"query":"ceiling fan"}`, and then a grounded reply
after the tool result.

## 5. Tool set and data format

### Tools (v1, confirmed by the user 2026-12-09)

Shop-agnostic: every shop-specific fact (catalog, prices, delivery zones, policies) comes from a tool. Nothing
shop-specific is trained into the model.

| Tool | Arguments | Returns |
|---|---|---|
| `search_products` | `query`, `category?`, `min_price?`, `max_price?`, `in_stock_only?` | up to 5 products: id, name, price, sale price, short description |
| `get_product_details` | `product_id` | specs, variants (size/color + stock + price), warranty, what is in the box |
| `check_availability` | `product_id`, `variant?`, `quantity` | in stock or not, alternatives |
| `send_product_media` | `product_id`, `variant?` | "sent" (the agent sends the shop's photos) |
| `get_delivery_quote` | `area`, `items?` | charge, estimated days, whether COD is available |
| `get_offers` | `product_id?` | active discounts, coupons, bundles, or none |
| `get_shop_policy` | `topic`: payment / return / exchange / warranty / delivery_days / hours | policy text |
| `create_order` | `items` [{`product_id`, `variant`, `qty`}], `customer_name`, `phone`, `address`, `area`, `payment_method`, `coupon?`, `note?` | order number, item total, delivery charge, grand total |
| `get_order_status` | `order_id` or `phone` | status, expected delivery |
| `cancel_order` | `order_id`, `reason` | cancelled or not, and why |
| `request_return_or_exchange` | `order_id`, `item`, `reason` | ticket number, next steps |
| `handoff_to_human` | `reason` | handoff confirmation |

Rules trained into the data:
- Totals come from `create_order`; before ordering, the model may only add numbers that came from tools.
- `create_order` needs name, phone and address, so the seller asks for whatever is missing.
- Every price, id or order number in a reply must appear in an earlier tool result (or be a correct total).

If the agent's real functions use other names, keep these names on the model side and map them in the agent (a thin
adapter per tool). Changing names, argument names or result fields means regenerating the data and retraining.

### Dataset row format

```json
{"messages": [
  {"role": "system", "content": "..."},
  {"role": "user", "content": "একটা ceiling fan খুঁজছি, ৪৫০০ টাকার মধ্যে।"},
  {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",
    "function": {"name": "search_products", "arguments": {"query": "ceiling fan", "max_price": 4500}}}]},
  {"role": "tool", "tool_call_id": "c1", "name": "search_products", "content": "[{\"product_id\": \"P7777\", \"price\": 3333}]"},
  {"role": "assistant", "content": "জি, AirFlow 56 আছে, দাম ৩৩৩৩ টাকা।"}],
 "tools": [ ...OpenAI-style tool definitions... ]}
```

How Gemma 4 renders it: the tool call, the tool response and the reply sit inside one model turn:

```
<|turn>model
<|tool_call>call:search_products{max_price:4500,query:<|"|>ceiling fan<|"|>}<tool_call|><|tool_response>response:search_products{value:<|"|>[...]<|"|>}<tool_response|>জি, AirFlow 56 আছে ...<turn|>
```

The platform's chat prep (`prepare/chat.py`) labels the tool call through `<|tool_response>` (which teaches the model
to stop and wait) and every reply. It masks the tool response, system, tools and user turns. Checked on all 20 rows
of the format test with none skipped.

## 6. Data plan (seller style)

Source: 500 xlsx conversations (one product each, header `ক্রেতা | বিক্রেতা`, 6,719 seller replies, 10-18 per
conversation, ~60 characters per reply, ~42% Latin letters, i.e. Banglish), in
`Downloads/Ecommerce_Conversations_510 (2)/Ecommerce_Conversations/` on the PC. Ignore `bikreta.txt` and
`kreta.txt`: they are misaligned copies.

Plan:
1. Hold out about 40 conversations (whole product categories) before any augmentation.
2. An LLM annotates each seller turn with the facts it uses and the tool call that would supply them. Code rebuilds
   each conversation in the format above and rejects rows whose numbers are not in tool results.
3. Value shuffling: 2-3 copies per training conversation with different prices, names, charges and order numbers,
   totals recomputed.
4. Generated conversations (about 150-200) for tools the source data lacks: tracking, cancel, return, handoff, and
   failures (out of stock, no delivery area, unknown product, garbled STT input).
5. Keep the seller's Latin words as they are (the TTS is being trained to read Latin); see G7.

Status: `seller-ecommerce` v1 built and ingested 2026-12-09 (472 of 500 conversations kept). The assistant is a
"Sales Assistant" (user decision 2026-12-09), not "বিক্রেতা"; the voice agent must use the same system prompt
(`datasets/seller-ecommerce/v1/system_prompt.txt`).

Decisions from the pilot (2026-12-09), implemented in `llm-dataset/` (design:
`docs/superpowers/specs/2026-12-09-seller-ecommerce-dataset-design.md`):
- **Bargaining (110 of 500 conversations):** the seller only grants a discount that `get_offers` returns (e.g.
  `{"type": "delivery_discount", "amount": 20}`). The last augmented copy of each bargaining conversation gets
  `{"offers": []}` and a polite refusal, with totals reverted, so the model learns to check before conceding.
- **Copy-paste leftovers in the source** (e.g. "can it be washed?" in a baby-cereal chat): an LLM check drops
  exchanges that do not fit the product.
- **Unsupported text facts** in exchanges without tool calls (e.g. "we have an outlet in Shyamoli") are dropped
  after the repair retries fail, keeping the rest of the conversation.
- **Splits:** 40 test conversations chosen as whole product groups (Pressure Cooker and Pressure Cooker 3L stay
  together), 25 val, 435 train; augmentation only on train.

Annotation and generation LLM (decided 2026-12-09): `gemma4:26b` (Q4_K_M, 18.7 GB) on the VM's host Ollama
(`localhost:11434`), `think: false`, `format: json`. It runs once, offline, while building the dataset, before any
upload to the platform. Probe on 2 conversations: about 380 tokens/s, 3-30 s per conversation, so about 25 min for
all 500. Its output needs code-side normalization and validation (see the dataset's `DATASET.md` once built).

## 7. Evaluation plan

Experiments on the same held-out set, same steps and seed (2 seeds for the final comparison):
- Baseline: untuned E4B, with the same tools and system prompt.
- A: seller style only (no tools). An ablation; it invents prices by design.
- B: style + tool calls.
- C: B + value shuffling + failure cases.
- D: C + tool definitions varied across examples (tests renamed tools).

Implemented (G5 fix, `app/core/evaluation.py` `run_llm_tool_eval`, `app/core/toolcalls.py`): for eval rows with
`tools`, every assistant message is a test point given the gold history (up to `hparams.eval.max_samples`, default
200, spread evenly over the rows). Point the recipe's eval dataset at `seller-ecommerce@v2` split `test`.

| Metric | Meaning |
|---|---|
| `tool/decision_acc` | called a tool when the gold did, answered in text when the gold did |
| `tool/call_exact` | gold-call turns with the same tool names and the same arguments (no extra ones) |
| `tool/name_f1` | tool-name overlap per gold-call turn |
| `tool/arg_acc` | gold argument keys matched (numbers and Bangla digits normalized; free text such as `query` by word overlap >= 0.5) |
| `tool/missed_call_rate` | gold-call turns answered in text (likely invented facts) |
| `tool/false_call_rate` | gold-text turns where it called a tool |
| `tool/parse_error_rate` | malformed tool-call output |
| `tool/ungrounded_number_rate` | text replies with a number > 10 not in the conversation (buyer text, tool results), not a multiple, sum of 2-3 or difference of them |
| `bangla_script_share`, `markdown_rate`, `emoji_rate`, `avg_reply_chars` | style, on text replies only |

Base-model metrics use the same code (`base/` prefix); the baseline cache key has `eval_version: 2`.

Planned metrics still to build: next-action accuracy per turn (right tool or none, argument accuracy), grounding (no number in a reply
missing from tool results), unavailable-product handling, style (blind A/B by the user, plus an LLM judge), then
simulated whole conversations (order completion).

### 7a. Side-by-side comparison, 2026-12-11 (`llm-compare/`)

`llm-compare/compare.py` runs fixed queries through GGUFs in llama-server (`--jinja`, thinking off, temperature 0,
max_tokens 384) and writes `report.md` with metrics and every output side by side. Tracks: A = Sellora prompt +
`mock_rag.txt` notes, no tools (25 turns); B = seller prompt + 12 tools + `MockShop` (26 turns, 6 conversations);
C = 20 `sellora-ecommerce@v1` test rows, chrF vs reference. Run on the PC RTX 4060, all Q4_K_M:
`var/llm-compare/run-2026-12-11/` (not in git).

| Metric | base | `r-48218d8d` (tools) | `r-3fce2683` (Sellora chat) |
|---|---|---|---|
| A: expected facts found | 96% | 65% | 37% |
| A: markdown / emoji | 76% / 28% | 0 / 0 | 0 / 0 |
| A: avg reply chars | 457 | 88 | 93 |
| B: right tool (first call) | 35% (never calls a tool) | 88% | 35% (never calls a tool) |
| B: expected facts found | 35% | 62% | 17% |
| B: other-script letters (Hindi, Sinhala) | 0% | 8% | 0% |
| C: chrF vs reference | 21.0 | 11.0 | 41.8 |
| C: 1-3 sentences | 10% | 100% | 100% |

Findings: base reads the notes best but answers like a chatbot (long, markdown, emoji, "নমস্কার") and never calls
tools; it said card payment is accepted (B5.5, wrong). `r-48218d8d` is the only usable tool caller but ignores tool
errors (G15). `r-3fce2683` copies the training style but does not use the notes: it says "যাচাই করে জানাচ্ছি"
instead of the price that is in the context (G16). Text-match metrics; no LLM judge yet (`compare.py judge`, e.g.
gemma4:26b on the VM when the GPU is free).

## 8. Problems and fixes

Each entry: symptom, cause, fix, where, and how to check it.

### G1. Training fails at step 0 with a gradient-checkpoint `CheckpointError` (fixed)

- **Symptom:** `torch.utils.checkpoint.CheckpointError: Recomputed values for the following tensors have different
  metadata than during the forward pass`, on the first backward.
- **Cause:** Unsloth 2026.11.9 compiles each `Gemma4TextDecoderLayer` as one `torch.compile` region. Gradient
  checkpoint recompute then sees different tensors. Both `use_gradient_checkpointing="unsloth"` and `True` fail.
- **Fix:** `UNSLOTH_COMPILE_DISABLE=1` before `import unsloth`. Losses match the no-checkpointing run, and steps are
  faster (3 steps in 5.5 s vs 128 s with compile and no checkpointing).
- **Where:** `models.py` `_GEMMA4_ENV`, applied in `phases.py` (main `26a75f1`, refined in `3669ccd`).
- **Check:** test `test_phases.py::test_gemma4_sets_unsloth_env`. Re-test if Unsloth is upgraded; a later release may
  fix the compile and make this setting unnecessary.

### G2. Eval fails with `'Gemma4Processor' object has no attribute 'pad'` (fixed)

- **Cause:** Unsloth loads Gemma 4 as a multimodal processor, not a tokenizer. `DataCollatorForSeq2Seq` needs the
  tokenizer's `pad`.
- **Fix:** `_text_tokenizer(tok)` in `llm.py` hands the collator `tok.tokenizer` when present (main `63dc7ca`).
- **Check:** `test_llm_eval.py::test_text_tokenizer_unwraps_multimodal_processor`. Any new code that pads or
  collates Gemma 4 batches must use the inner tokenizer too.

### G3. `torch.cuda.empty_cache()` hits `captures_underway.empty() INTERNAL ASSERT` after generate (fixed)

- **Cause:** Unsloth captures decode steps as CUDA graphs (`unsloth/models/_generic_decode_graphs.py`) and leaves a
  capture open. `UNSLOTH_DECODE_GENERIC_GRAPHS_KEEP=0` does not help.
- **Fix:** `UNSLOTH_DECODE_CUDA_GRAPHS=0` for Gemma 4 (main `3669ccd`). Generated text is unchanged.
- **Check:** a full smoke run passes eval (tuned + baseline). Affects anything that generates with Unsloth and then
  frees GPU memory, e.g. a playground.

### G4. llama-server adds about 100 tokens of English "thinking" after a tool result (fix in the agent: open)

- **Symptom:** after a tool response, the reply has `reasoning_content` in English and takes ~120 tokens instead of
  ~24. The visible text is fine, but voice latency goes up.
- **Cause:** llama.cpp's Gemma 4 template defaults to thinking and appends `<|channel>thought\n` to the generation
  prompt, so the prompt no longer matches training. `reasoning_budget: 0` per request does not change it.
- **Fix:** send `chat_template_kwargs: {"enable_thinking": false}` on every request, or start llama-server with
  `--chat-template-kwargs '{"enable_thinking":false}'`. With it, the prompt is identical to training and the reply
  matches HF generation.
- **Where:** the voice agent's llama-server command or its chat request (not changed yet).
- **Check:** `POST /apply-template` with a tool conversation must not end with `<|channel>thought`; replies carry no
  `reasoning_content`.

### G5. The platform eval does not pass tool definitions (fixed)

- **Cause:** `_make_generate` in `llm.py` calls `apply_chat_template(prompt, ...)` without `tools`, so eval prompts
  differ from training prompts for tool rows.
- **Fix (2026-12-09, branch `feat/tool-eval`):** `_make_generate` returns `generate_raw(prompt, tools)`, which passes
  `tools`, sets `enable_thinking=False`, keeps special tokens so calls can be parsed, and stops at `<turn|>` or
  `<|tool_response>` (both are in Gemma 4's `eos_token_id` [1, 106, 50] anyway). Eval rows with `tools` go to
  `run_llm_tool_eval` (section 7 metrics). The eval also strips `<|channel>...<channel|>` thoughts from text replies.

### G6. The voice agent's speech filter strips `<think>` but not Gemma's thought channel (open)

- **Cause:** Gemma 4 thinking is `<|channel>thought ... <channel|>`. With G4 fixed and `--jinja`, llama-server moves it
  into `reasoning_content`, so it should not reach TTS. Still add a filter for raw output paths.

### G7. The voice agent's system prompt tells the model to write English words in Bangla script (open)

- **Cause:** rule 3 of `DEFAULT_SYSTEM_PROMPT_BN` (`voice-agent/server/voicebot/config.py`) dates from when the TTS
  could not read Latin. The fine-tuned model is trained on the seller's Banglish (Latin words kept).
- **Fix:** replace rule 3 with "English product names and common English words stay in English letters". Remove the
  Latin check in `bn/llm_check.py`. Check that `bn_normalize` leaves Latin text intact. Train and serve with the same
  system prompt.

### G8. The platform's `bangla_script_share` metric counts Banglish against the model (open)

- Seller-style replies are ~42% Latin letters, so a falling Bangla-script score is expected, not a regression. The
  platform's ingest also warns `low_bangla_share` (~40%) on every `seller-ecommerce` row for the same reason. Replace
  it or add a code-mix-aware metric before comparing experiments.

### G9. Each run's export uses about 37 GB (open, cosmetic)

- Unsloth's GGUF export writes a second 16 GB merged copy into `export/gguf/` next to the GGUF. Delete
  `export/gguf/model*.safetensors` after export, or teach `export.py` to clean it up.

### G10. `scripts/smoke_backends.sh` was broken for every backend (fixed)

- Dataset refs need `name@vN`, and the 16-row fixture needs a 70/15/15 split so val is not empty (main `26a75f1`).
  The audio fixture builder still needs numpy in the backend venv on the VM; for an LLM-only smoke, skip it.

### G11. `seller-ecommerce` v1 calls a tool with an ID it has not seen yet (fixed in v2)

- **Symptom:** in 1,237 of 1,282 v1 rows an exchange's calls are all in one step, e.g.
  `search_products{query: backpack}` and `get_product_details{product_id: P-CITY14}` together, although P-CITY14
  only appears in the search result. Training on it teaches the model to invent product IDs.
- **Cause:** `sellerds` rendered all calls of an exchange as one assistant message with parallel `tool_calls`.
- **Fix (2026-12-09):** a call whose arguments use a value first seen in an earlier call's result goes in a later
  step (assistant tool_calls -> tool results -> next tool_calls). Gemma 4 renders the steps inside one model turn
  (`<|tool_call>...<|tool_response>...<tool_response|><|tool_call>...`); the chat prep stays prefix-stable and labels
  each step. `sellerds restage` made v2 from v1 without re-annotation; token counts are unchanged.
- **Check:** in v2 every `get_product_details` product_id appears earlier in the conversation.

### G12. Experiment B overfits after about one epoch (open)

- **Symptom:** `r-48218d8d` val loss is lowest at step 100 (0.238) and rises to 0.365 at step 306 while train loss
  falls to 0.03. The run keeps the last checkpoint.
- **Cause:** 1,219 rows that repeat a small set of stock lines (58% of test replies appear verbatim in train), lr 2e-4.
- **Fix to try:** 1 epoch (~150 steps) or lr 1e-4, or keep the best-val checkpoint. Compare on the same eval.

### G13. `tool/ungrounded_number_rate` ignores text answers on turns that needed a tool (open)

- **Cause:** numbers are only checked on gold-text turns. When a model answers in text where it should have called a
  tool (base model: 75% of those turns), any price it gives is invented, but it is not counted.
- **Fix:** check numbers on every text reply and report `missed_call_with_number_rate`.

### G14. Unsupported shop facts survived annotation (open, data)

- **Symptom:** "আমরা প্রায় ৪ বছর ধরে আছি" (we've been around ~4 years) is in 88 train rows; the model says it on test.
- **Fix:** add a shop-info topic to `get_shop_policy` (about: years in business, outlets, own photos) so such facts come
  from a tool, or drop the lines; make v3.

### G15. `r-48218d8d` invents product IDs and ignores tool errors (open, data)

- **Symptom (llm-compare B2):** after a text-only first reply it calls `get_product_details(product_id="PANJABI-001")`,
  gets `product not found`, and still answers with colours, "ছবি পাঠাচ্ছি", "সাদা লার্জ আছে". Also never calls
  `create_order` (B5), says "১৬২০০০" for hotline 16200, and leaks Hindi/Sinhala letters ("दिया", "පොකেটে").
- **Cause:** training has almost no failed tool results; search is skipped when the product name is clear.
- **Fix:** add failure cases (not found, out of stock, rejected order) and order-completion conversations to v3.

### G16. `r-3fce2683` does not use the knowledge-base notes (open, data)

- **Symptom (llm-compare A):** with the price in the RAG notes it answers "price যাচাই করে জানাচ্ছি" (A02, A04, A09);
  37% expected facts vs base 96%.
- **Cause:** `sellora-ecommerce@v1` has no context in the prompt and trains deferral ("store-specific তথ্য বানাবে
  না"); only 902 distinct replies.
- **Fix:** add rows whose system prompt carries store notes and whose replies state those facts.

## 9. Production checklist

1. Train on the final dataset with the section 3 settings; pick the run by the section 7 metrics, not by loss.
2. Serve `export/gguf_gguf/gemma-4-E4B-it.Q4_K_M.gguf` with llama-server `--jinja --no-mmproj` and thinking off (G4).
3. Send the exact tool definitions from section 5 in every request; map them to the shop backend in the agent.
4. Return tool results as JSON strings in `role: tool` messages.
5. Use the same system prompt in serving as in training, with G7 applied.
6. Add the thought-channel filter (G6).
7. Any script loading the model with Unsloth sets `UNSLOTH_COMPILE_DISABLE=1` and `UNSLOTH_DECODE_CUDA_GRAPHS=0`.
8. After an Unsloth, transformers or llama.cpp upgrade, re-run the smoke (`scripts/smoke_backends.sh` with the
   Gemma spec) and the tool-format test, and re-check G1, G3 and G4.
