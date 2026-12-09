# seller-ecommerce v1

- **What:** the user's 500 buyer-seller xlsx conversations (`Ecommerce_Conversations_510 (2)/Ecommerce_Conversations/`
  on the PC; copy on the VM at `/srv/mlops/import/seller-ecommerce-src/`, not committed) turned into tool-calling
  conversations with the v1 tool set (spec section 5). The assistant is a **Sales Assistant** (system prompt in
  `system_prompt.txt`).
- **Made by:** `llm-dataset/` (`sellerds build`), code commit `568a54b`, then `sellerds reprompt` (commit `5db5811`)
  to switch the system prompt from "বিক্রেতা" to "Sales Assistant". Annotator and judges: `gemma4:26b` on the VM's
  Ollama, prompt hash `541f0e579b10` (`annotate_prompt.txt`), seed 20261209, 2 augmented copies per train
  conversation. Build time 41 min on the 5090.
- **Platform:** `seller-ecommerce@v1`, dataset hash `d407ebb4d7928244`, 1,282 rows. Rows carry their own `split`, so
  recipes must keep `use_dataset_splits: true` (the default).

| Split | Conversations | Rows |
|---|---|---|
| train | 409 | 1,219 (409 originals + 810 augmented) |
| val | 25 | 25 |
| test (held out, whole product groups) | 38 | 38 |
| rejected | 28 | - (`rejected.jsonl`, best attempt included) |

- **Processing stats** (`summary.json`): 310 conversations passed on the first attempt, 88 on the second, 74 on the
  third (repair retries). 39 conversations had off-topic copy-paste exchanges (50 dropped); 68 kept their other
  exchanges after 77 unsupported ones were dropped. 472 customer-detail exchanges inserted. 94 conversations involve
  bargaining, so 94 decline copies (get_offers empty, polite refusal). 8 augmented copies failed re-validation and
  were dropped.
- **Tool calls in kept originals:** get_shop_policy 904, search_products 478, get_delivery_quote 473,
  get_product_details 472, create_order 472, send_product_media 268, get_offers 247, check_availability 94. Not covered
  at all: get_order_status, cancel_order, request_return_or_exchange, handoff_to_human (planned for v2's generated
  conversations, with failure cases).
- **Rejects:** mostly unsupported promises in exchanges the retries could not ground, e.g. "আজকে order দিলে কালকেই
  পাঠিয়ে দিব" (ship tomorrow if ordered today), "আমাদের নিজেদের তোলা ছবি" (our own photos).
- **Prep check:** every row passes the platform's `prepare/chat.py` with the Gemma 4 tokenizer, none skipped;
  1,906-2,567 tokens per row (mean 2,177), within `max_seq_len` 4096. About 2.65 M training tokens per epoch.
- **Ingest warnings:** `low_bangla_share` on every row (~40%): expected for Banglish plus tool JSON (see G8).
- **Files:** `data.jsonl` (exactly as ingested), `style_only.jsonl` (experiment A, same conversations without tools),
  `rejected.jsonl`, `review.md` (30 conversations, rendered before the prompt swap; turns unchanged),
  `annotation_log.jsonl`, `summary.json`, `annotate_prompt.txt`, `system_prompt.txt`, `tools_v1.json`.
- **Runs:** none yet.
