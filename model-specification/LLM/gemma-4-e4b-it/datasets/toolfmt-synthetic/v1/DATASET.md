# toolfmt-synthetic v1

- **What:** 20 template-generated Bangla/Banglish e-commerce conversations with tool calls. 16 full flows (search →
  chit-chat → delivery quote → payment policy → collect name and phone → create order) and 4 out-of-stock flows
  (empty search result). Tools: `search_products`, `get_delivery_quote`, `get_shop_policy`, `create_order`
  (a subset of the v1 tool set, with simplified arguments).
- **Made by:** `make_tooldata.py` in this folder (seed 7): `python make_tooldata.py data.jsonl` reproduces `data.jsonl`.
- **Purpose:** tool-call format test only: prep masking, HF generation, llama-server `--jinja` parsing. Rows are
  near-identical templates, so a model trained on them is overfit on purpose and says nothing about real quality.
- **Platform:** ingested as `g4-toolfmt-1796804411@v1`, dataset hash `5019ccbd8d9bea89`. Split 80/10/10 gives
  14 train, 4 val.
- **Runs:** `r-9ee46006` (LoRA r16/a32, lr 2e-4, 40 steps).
- **Outcome:** format works end to end. Found G4 (llama.cpp thinking default) and G5 (eval does not pass tools).
