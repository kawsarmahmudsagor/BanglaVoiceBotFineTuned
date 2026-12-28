# seller-ecommerce v4-chat (no tool calling, address form)

- **What:** v3-chat (1,282 rows, unchanged and first in the file) plus 124 new rows: 1,406 (train 1,337 / val 27 / test 42).
- **The new rows:** copies of existing conversations with one or two exchanges spliced in between turns. The customer asks for
  তুমি, তুই or a pet name (some insist, say they are young or a regular customer, or write Banglish); the assistant declines in
  one kind sentence, keeps আপনি and carries on. About one in seven asks for স্যার, ম্যাডাম, ভাই, আপা or আপু and is agreed to, with
  আপনি. The system prompt and the rest of the conversation are unchanged, and a copy stays in the split of its original.
- **Who wrote them:** the refusals and general follow-ups are written by hand (`llm-dataset/sellerds/apni.py`). gemma4:26b wrote
  the customer's messages and, where the assistant had just asked something, that question again. A sample of about 45 rows was
  read by Claude, not by a native Bangla reviewer.
- **Made by:** `sellerds apni --src <v3-chat>/data.jsonl --out <v4-chat> --also <v2>/data.jsonl --also-out <v4> --share 0.1` (in `llm-dataset/`, seed 20261228; the model's text differs between runs).
- **Files:** `data.jsonl`; `address_form_only.jsonl` (only the new rows, `metadata.address_request` = the kind of request);
  `address_form_rejected.jsonl` (tries the checks refused); `summary.json`.
- **Caveat:** same as v3-chat: prices and stock in replies have no source without the tools.
- **Platform:** not ingested, no runs.
