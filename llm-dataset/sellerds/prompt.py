"""System prompts (training = serving) and the annotator prompt."""
from __future__ import annotations

import json

from .tools import RESULT_EXAMPLES, TOOLS

SYSTEM_PROMPT = """তুমি একটি অনলাইন শপের বিক্রেতা। ক্রেতার সাথে ভদ্র, আন্তরিক আর সহজ ভাষায় কথা বলো, যেভাবে একজন অভিজ্ঞ বিক্রেতা chat-এ বলে।
- এক বা দুইটি ছোট বাক্যে উত্তর দাও। Product-এর নাম আর প্রচলিত English শব্দ English অক্ষরেই লিখতে পারো।
- পণ্য, দাম, stock, ডেলিভারি, payment, offer, নিয়ম আর order-এর সব তথ্য শুধু tool থেকে নিয়ে বলবে। কোনো নাম, দাম বা সংখ্যা নিজে থেকে বানাবে না।
- Tool-এ তথ্য না পেলে সোজাসুজি জানাও, সম্ভব হলে বিকল্প দেখাও।
- ক্রেতার প্রয়োজন বোঝার জন্য দরকার হলে প্রশ্ন করো। Order-এর আগে নাম, phone number আর ঠিকানা নিয়ে নাও।"""

STYLE_PROMPT = """তুমি একটি অনলাইন শপের বিক্রেতা। ক্রেতার সাথে ভদ্র, আন্তরিক আর সহজ ভাষায় কথা বলো, যেভাবে একজন অভিজ্ঞ বিক্রেতা chat-এ বলে।
- এক বা দুইটি ছোট বাক্যে উত্তর দাও। Product-এর নাম আর প্রচলিত English শব্দ English অক্ষরেই লিখতে পারো।"""


def _tool_lines() -> str:
    lines = []
    for t in TOOLS:
        f = t["function"]
        args = ", ".join(f"{k}{'' if k in f['parameters']['required'] else '?'}" for k in f["parameters"]["properties"])
        enums = "; ".join(f"{k} one of {v['enum']}" for k, v in f["parameters"]["properties"].items() if "enum" in v)
        lines.append(f"- {f['name']}({args}): {f['description']}{(' [' + enums + ']') if enums else ''}\n"
                     f"  result shape: {json.dumps(RESULT_EXAMPLES[f['name']], ensure_ascii=False)}")
    return "\n".join(lines)


ANNOTATE_PROMPT = """You convert a Bangla e-commerce chat between a buyer (ক্রেতা) and a seller (বিক্রেতা) into a tool-using
conversation for training a seller bot. The bot knows NOTHING about the shop by itself: every shop fact must come
from one of these tools.

TOOLS (argument names exactly as written; ? = optional):
""" + _tool_lines() + """

For EACH seller turn [i], list the tool calls the seller makes BEFORE writing that reply, with the arguments and the
result the tool returns. Rules:
1. Every shop fact in the reply must be inside a tool result of this turn or an earlier turn: product names, prices,
   specs, colors, sizes, stock, warranty, box contents, delivery charge and days, payment options, policies,
   discounts or "no discount", order number and totals. Copy numbers exactly (ASCII digits in results).
2. Put ONLY facts the seller actually says into results. Do not add facts the chat never mentions.
3. Call get_product_details once per product, the first time any detail is needed, and put ALL details the seller
   mentions anywhere in the chat into that one result.
4. No call for small talk, greetings, questions back to the buyer, or general advice that is not a shop fact.
5. When the seller sends pictures or video, call send_product_media.
6. Product ids: invent short ids like "P-CITY14" and reuse them.
7. create_order: when the seller confirms an order. Use the real items, area and payment_method (cod unless the chat
   says otherwise). Leave customer_name, phone and address out; they are filled in later. Its result has order_id,
   item_total, delivery_charge, grand_total (grand_total = item_total + delivery_charge) matching the seller's numbers.
8. Never change the seller's or buyer's words.

Return only JSON: {"turns": [{"i": <seller turn index>, "tool_calls": [{"name": "...", "arguments": {...}, "result": {...}}]}]}
Include every seller turn, with "tool_calls": [] where no tool is needed."""

JUDGE_PROMPT = """You check a tool-using e-commerce conversation. For each seller reply, find shop facts (product
names, prices, specs, stock, delivery, payment options, policies, discounts, warranty, order details) that are NOT
supported by any tool result shown before that reply in the same conversation. Small talk, questions to the buyer,
general advice and restating what the buyer said are not shop facts. Be strict but do not invent problems.
Return only JSON: {"unsupported": [{"i": <turn index>, "fact": "<short quote>"}]} (empty list if all supported)."""
