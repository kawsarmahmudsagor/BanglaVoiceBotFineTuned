# seller-ecommerce v2

- **What:** `seller-ecommerce` v1 (see `../v1/DATASET.md` for source, annotation, splits and stats) with dependent
  tool calls moved to later steps (spec G11). Same 1,282 rows, same splits, same turns, same system prompt.
- **Made by:** `sellerds restage --src <v1 dir> --out <v2 dir>` (llm-dataset commit `5231c29`). 1,237 rows changed.
- **Platform:** `seller-ecommerce@v2`, dataset hash `b495f5fb2c472e75`. Rows carry their own `split`
  (train 1,219 / val 25 / test 38).
- **Prep check:** all rows pass the Gemma 4 chat prep, none skipped; 1,906-2,567 tokens (mean 2,177), same as v1.
- **Files:** `data.jsonl` (as ingested); the other files are copied from v1 (`style_only.jsonl` has no tool calls, so
  it is the same; `review.md` shows v1's one-step layout).
- **Runs:** `r-28af04b6` (check, cancelled), `r-48218d8d` (Experiment B; spec section 2). Found G12-G14.
