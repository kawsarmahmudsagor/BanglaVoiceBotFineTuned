# seller-ecommerce pilot-20 (not for training)

- **What:** 20 of the 500 seller conversations (seeded sample) run through `llm-dataset/` (`sellerds build --limit 20`),
  code commit `a396f3b`, annotator `gemma4:26b` on the VM's Ollama, prompt hash `541f0e579b10`.
- **Purpose:** check annotation quality before the full 500-conversation build. Delete this folder once `v1` exists.
- **Result:** 19 of 20 kept (18 train, 1 val), 55 rows (36 augmented copies, 6 of them discount declines), 1 rejected
  (`362_Color_Pencil_Set`: an unsupported bulk-price promise). 3 off-topic exchanges dropped in 2 conversations,
  5 exchanges with unsupported facts dropped from 5 conversations. 19 customer-detail exchanges inserted.
- **Platform prep check:** all 55 rows pass `prepare/chat.py` with the Gemma 4 tokenizer, none skipped; 2,039-2,395
  tokens per row (mean 2,174), within `max_seq_len` 4096.
- **Files:** `data.jsonl` (tool rows), `style_only.jsonl` (experiment A), `rejected.jsonl`, `review.md` (read this),
  `annotation_log.jsonl`, `summary.json`, prompts and `tools_v1.json`.
- **Known gap:** augmented copies reuse the original copy's customer name, phone and address.
