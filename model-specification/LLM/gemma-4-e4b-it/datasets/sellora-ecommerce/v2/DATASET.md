# sellora-ecommerce v2 (chat only, address form)

- **What:** v1 (17,655 rows, unchanged and first in the file) plus 852 new rows: 18,507 (train 17,594 / val 448 / test 465).
- **The new rows:** copies of existing conversations with one or two exchanges spliced in between turns. The customer asks for
  তুমি, তুই or a pet name (some insist, say they are young or a regular customer, or write Banglish); the assistant declines in
  one kind sentence, keeps আপনি and carries on. About one in seven asks for স্যার, ম্যাডাম, ভাই, আপা or আপু and is agreed to, with
  আপনি. The system prompt and the rest of the conversation are unchanged, and a copy stays in the split of its original.
- **Who wrote them:** the refusals and general follow-ups are written by hand (`llm-dataset/sellerds/apni.py`). gemma4:26b wrote
  the customer's messages and, where the assistant had just asked something, that question again. A sample of about 45 rows was
  read by Claude, not by a native Bangla reviewer.
- **Made by:** `sellerds apni --src <v1>/data.jsonl --out <v2> --share 0.05` (in `llm-dataset/`, seed 20261228; the model's text differs between runs).
- **Repeats:** 611 distinct replies in the new rows, none used more than 6 times. The refusal sentences are shared by train,
  val and test, so a good test score shows the habit was learned, not that it generalises.
- **Validator:** platform validate_llm: 0 errors, 8,326 low_bangla_share warnings.
- **Length:** the longest new conversation is 1,273 characters of JSON (v1: 918). Token count not measured; check it against
  max_seq_len 1024 before training.
- **Files:** as in `../../seller-ecommerce/v4-chat`.
- **Platform:** not ingested, no runs.
