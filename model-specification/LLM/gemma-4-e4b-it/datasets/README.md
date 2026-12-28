# Gemma 4 E4B training datasets

Every dataset used to train or test `google/gemma-4-E4B-it` is copied here, one folder per version:

```
datasets/<dataset>/v<N>/
  data.jsonl      exactly the file uploaded to the platform
  DATASET.md      what it is, how it was made, platform name@version and hash, runs that used it, outcome
  (scripts)       the generator or converter that produced data.jsonl, when there is one
```

Rules:
- Never edit a version in place. Any change to the rows makes a new version folder (v2, v3, ...).
- `DATASET.md` records the platform dataset ref (`name@vN`) and the dataset hash from the run's
  `prepared_refs.json`, so a run can be traced back to these exact rows.
- Large source files (for example the 500 seller xlsx files) are not copied; `DATASET.md` says where they are.
- The spec (`../gemma-4-e4b-it-specs.md`, section 2a) lists each version with the runs, problems and improvements it
  brought.

| Dataset | Version | Rows | Purpose | Runs |
|---|---|---|---|---|
| `smoke-chat` | v1 | 16 | infrastructure smoke | `r-2905e70c`, `r-98940898` |
| `toolfmt-synthetic` | v1 | 20 | tool-call format test | `r-9ee46006` |
| `seller-ecommerce` | v1 | 1,282 | Sales Assistant style + tool calls; superseded (G11) | none |
| `seller-ecommerce` | v2 | 1,282 | v1 with dependent calls in later steps (experiments A-D) | `r-28af04b6`, `r-48218d8d` |
| `seller-ecommerce` | v4 | 1,406 | v2 + 124 rows where the customer asks for তুমি and the assistant keeps আপনি | none |
| `seller-ecommerce` | v4-chat | 1,406 | the same without tool calls (v3-chat + 124 rows) | none |
| `sellora-ecommerce` | v2 | 18,507 | v1 + 852 rows of the same kind | none |
