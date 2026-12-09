# Seller e-commerce dataset for Gemma 4 E4B (seller-ecommerce v1): design

Date: 2026-12-09. Status: approved direction (user, 2026-12-09); pilot on 20 conversations before the full run.
Related: `model-specification/LLM/gemma-4-e4b-it/gemma-4-e4b-it-specs.md` (sections 5-7).

## Goal

Turn the user's 500 Bangla/Banglish buyer-seller conversations into tool-calling training data for Gemma 4 E4B, so
the fine-tuned model:
- talks like the seller (বিক্রেতা): short, polite, practical, Banglish words kept in Latin letters;
- takes every shop fact (product, price, stock, delivery, policy, discount, order number) from a tool result, never
  from memory;
- uses the v1 tool set (12 tools, spec section 5) exactly as the voice agent will offer it.

## Non-goals (v1)

- Generated conversations for tools the source lacks (order status, cancel, return, handoff) and failure cases: a
  later step (`generate` stage), added as `seller-ecommerce` v2.
- Swapping product or brand names during augmentation (prices, charges and order numbers only in v1).
- Tool-definition variation for experiment D.

## Source

`Ecommerce_Conversations/NNN_<Product>.xlsx` (500 files, 011-510): one sheet, header `ক্রেতা | বিক্রেতা`, then one
buyer turn and the seller reply per row, 10-18 rows. `bikreta.txt` and `kreta.txt` are ignored (misaligned copies).
The xlsx folder is copied to the VM once (`/srv/mlops/import/seller-ecommerce-src/`); it is not committed.

## Where the code lives

New sub-project `llm-dataset/` (uv project, Python 3.12, pytest), package `sellerds`, run on the VM because the
annotator is the VM's Ollama. Modules:

| Module | Job |
|---|---|
| `source.py` | read xlsx into `Conversation(id, product, turns=[(buyer, seller)])`; drop empty rows |
| `split.py` | choose held-out (`test`) and `val` conversations, deterministic by seed |
| `tools.py` | the 12 tool definitions (OpenAI format), canonical result shapes, enum and alias tables |
| `annotate.py` | prompt `gemma4:26b`, parse JSON, retry with error feedback |
| `normalize.py` | map argument and result aliases to the canonical names, merge repeated detail calls, drop empty optionals |
| `validate.py` | schema checks, number grounding, order-flow checks; returns a list of problems per conversation |
| `customer.py` | insert the "ask for name, phone, address" exchange before `create_order`; fill its arguments |
| `augment.py` | value shuffling for train conversations |
| `render.py` | build OpenAI-style `messages` + `tools` rows; style-only variant for experiment A |
| `cli.py` | `sellerds build --src ... --out ... [--limit 20] [--only ID...]` |

## Pipeline

1. **Read and split.** Held-out `test`: 40 conversations chosen by seed (default 20261209). Training conversations
   whose product shares a head word with a held-out product (e.g. `Pressure_Cooker` vs `Pressure_Cooker_3L`) are
   moved to `test` too, ignoring generic words (Mens, Womens, Kids, Baby, Smart, Electric, Digital, Wireless,
   Portable, Car, Set, Pack, ...). `val`: 25 of the remaining conversations. Splits are fixed before any augmentation.
2. **Annotate** each conversation with `gemma4:26b` (Ollama `/api/chat`, `format: json`, `think: false`,
   temperature 0.2, `num_ctx` 8192). The prompt gives the tool list, the canonical result shape of each tool, the
   rules, and one hand-checked example (the backpack conversation). Output: for each seller turn, the tool calls
   (name, arguments, result) needed before that reply.
3. **Normalize** (code): alias maps (`quantity`→`qty`, `total_amount`→`grand_total`, `delivery_charge`→`charge`,
   `COD`→`cod`, `delivery days`→`delivery_days`, ...); drop null or empty optional arguments; merge all
   `get_product_details` results for one product into its first call and remove the later calls; ids made consistent.
4. **Validate** (code); each failure is a readable problem string:
   - unknown tool, unknown or missing required argument, enum value not allowed, result missing a canonical field;
   - **number grounding**: every number in a seller reply (Bangla or ASCII digits) appears in a tool result or buyer
     text earlier in the conversation, or is a sum of 2-3 such numbers (totals), or is at most 10 (quantities);
   - the final order confirmation's order number equals `create_order.order_id`, and its total equals
     `grand_total`;
   - `grand_total` = `item_total` + `delivery_charge`.
   Failures go back to the annotator with the problem list (at most 2 retries). Conversations that still fail are
   written to `rejected.jsonl` with their problems.
5. **Grounding judge** (second `gemma4:26b` call per conversation): for each seller turn, list shop facts in the
   reply that no tool result so far covers (policies, specs, stock statements). Uncovered facts count as validation
   problems (same retry loop). Small talk and advice are not shop facts.
6. **Customer details.** If the conversation has `create_order` and the chat lacks name, phone or address, insert one
   exchange before it: the seller asks (one of several Banglish phrasings, chosen by seed) and the buyer answers
   with a synthetic Bangladeshi name, an `01XXXXXXXXX` phone and an address in the conversation's area.
   `create_order` gets those values and `payment_method` from the chat (default `cod`).
7. **Augment** (train only): 2 extra copies per conversation. One factor f in [0.75, 1.35] per copy scales every money
   value (price, sale price, delivery charge, buyer budgets: numbers next to "টাকা"), rounded to 10 (to 50 above
   1000). Totals are recomputed from the scaled parts, not scaled. Order numbers get new random values. Replies and
   buyer text are rewritten with the same map, keeping each number's digit style (Bangla or ASCII). The copy is
   re-validated; a copy that fails is dropped.
8. **Render** rows:
   `{"sample_id", "split", "source_id", "copy", "messages", "tools"}`. `messages` start with the seller system prompt
   (below); assistant tool turns use `tool_calls` with `arguments` as an object; tool messages carry `tool_call_id`,
   `name` and the result as a JSON string. `tools` is always the full v1 list in fixed order.
   A second file `style_only.jsonl` holds the same conversations without tools (experiment A).
9. **Report**: `DATASET.md` (counts per split, rejects with reasons, tool-call counts per tool, number of inserted
   customer-detail turns, augmentation stats, annotator model and prompt hash, code commit) and `review.md` (30
   conversations rendered for reading: buyer, seller, tool calls and results inline).

## System prompt (v1, also used by the voice agent)

A short Bangla prompt: you are the seller of an online shop; reply in one or two short sentences, polite, Banglish
product words may stay in English letters; every product, price, stock, delivery, payment, discount or order fact
must come from a tool; if a tool has no answer, say so and offer an alternative; ask for missing details. The exact
text lives in `sellerds/prompt.py` and is copied into the dataset folder.

## Output

`model-specification/LLM/gemma-4-e4b-it/datasets/seller-ecommerce/v1/`: `data.jsonl`, `style_only.jsonl`,
`rejected.jsonl`, `review.md`, `DATASET.md`, `annotate_prompt.txt`, `system_prompt.txt`, `tools_v1.json`.
The pilot writes to `.../seller-ecommerce/pilot-20/` and is deleted once v1 exists.

## Testing

Unit tests (no LLM): reading, splitting and the head-word guard, alias normalization, detail merging, every validator
rule, digit conversion, customer-detail insertion, augmentation maps (totals recomputed, digit style kept), row
rendering (the platform's `prepare/chat.py` accepts the rows; a test renders a row with the Gemma 4 tokenizer where
available, as a heavy test). The annotator is tested against a fake Ollama returning recorded output.

## Acceptance

- Pilot: 20 conversations, at most 3 rejected, and the user reads `review.md` and accepts the tool calls.
- Full: at least 90% of conversations pass validation; every row ingests on the platform with no skipped rows in
  prepare.
