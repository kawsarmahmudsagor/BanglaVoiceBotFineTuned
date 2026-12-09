# smoke-chat v1

- **What:** 16 single-turn Bangla chat rows (general questions, no tools). The platform's LLM smoke fixture, copied
  from `scripts/smoke/fixtures/llm.jsonl`.
- **Purpose:** infrastructure smoke only (train, eval, export, warm start). Not for model quality.
- **Platform:** ingested as `smoke-llm-sft-1796798693@v1` (and earlier `smoke-llm-sft-*` copies of the same file);
  dataset hash `efcf87eadc5fbc42`. Split 70/15/15 gives 12 train, 2 val.
- **Runs:** `r-2905e70c`, `r-98940898` (warm start); failed runs `r-9c42e324` (G1), `r-eead2f0f` (G2), `r-7c70cce2` (G3).
- **Outcome:** exposed G1, G2 and G3; passes since main `3669ccd`.
