# seller-ecommerce v3-chat (no tool calling)

- **What:** seller-ecommerce v2 (`../v2/data.jsonl`, 1,282 rows) rewritten in the format of
  `sellora_bangla_ecommerce_4000_batch3.jsonl`: one JSON object per line, `{"metadata": {...}, "messages": [...]}`,
  messages are only `system` / `user` / `assistant` with `role` and `content`.
- **Changes from v2:** assistant tool-call steps and `tool` messages removed (the spoken reply after each tool step is
  kept; turns still alternate user/assistant). The system prompt drops the tool lines and says not to guess prices,
  stock, delivery, offers or rules. Turn texts are unchanged. v1 and v2 are untouched.
- **metadata:** the sample's keys (`category`, `language` bn-BD, `tone` professional_friendly, `scenario_type`,
  `batch` 1, `store_independent` false) plus `topics` (what the removed tool calls were about), `product`,
  `source`, `source_id`, `copy` (0 = original, 1-2 = augmented) and `split`.
- **Rows:** 1,282 (train 1,219 / val 25 / test 38), all multi-turn (10-19 buyer turns).
- **Caveat:** assistant replies still quote product names, prices and delivery charges that came from tool results in
  v2. Without the tools, the model learns to state such facts with no source.
- **Made by:** session script `to_chat.py` (2026-12-10). Not ingested on the platform.
