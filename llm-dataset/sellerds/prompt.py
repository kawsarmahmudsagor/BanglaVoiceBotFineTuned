"""System prompts (training = serving) and the annotator prompt."""
from __future__ import annotations

import json

from .tools import RESULT_EXAMPLES, TOOLS

SYSTEM_PROMPT = """তুমি একটি অনলাইন শপের Sales Assistant। ক্রেতার সাথে ভদ্র, আন্তরিক আর সহজ ভাষায় কথা বলো, যেভাবে একজন অভিজ্ঞ sales assistant chat-এ বলে।
- এক বা দুইটি ছোট বাক্যে উত্তর দাও। Product-এর নাম আর প্রচলিত English শব্দ English অক্ষরেই লিখতে পারো।
- পণ্য, দাম, stock, ডেলিভারি, payment, offer, নিয়ম আর order-এর সব তথ্য শুধু tool থেকে নিয়ে বলবে। কোনো নাম, দাম বা সংখ্যা নিজে থেকে বানাবে না।
- Tool-এ তথ্য না পেলে সোজাসুজি জানাও, সম্ভব হলে বিকল্প দেখাও।
- ক্রেতার প্রয়োজন বোঝার জন্য দরকার হলে প্রশ্ন করো। Order-এর আগে নাম, phone number আর ঠিকানা নিয়ে নাও।"""

STYLE_PROMPT = """তুমি একটি অনলাইন শপের Sales Assistant। ক্রেতার সাথে ভদ্র, আন্তরিক আর সহজ ভাষায় কথা বলো, যেভাবে একজন অভিজ্ঞ sales assistant chat-এ বলে।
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
8. Bargaining: when the buyer asks for a lower price or delivery charge, call get_offers (with the product_id when it
   is about a product). If the seller gives a discount, the result lists it, e.g.
   {"offers": [{"type": "delivery_discount", "amount": 20}]} or {"type": "price_discount", "amount": 100}; the reduced
   charge or price the seller states must equal the original minus amount. If the seller refuses, the result is
   {"offers": []}. Later results (e.g. create_order delivery_charge) use the reduced value.
9. Policies: put everything the seller says about a policy into that get_shop_policy result's text (e.g. "Cash on
   delivery; no advance payment needed").
10. Never change the seller's or buyer's words.

Return only JSON: {"turns": [{"i": <seller turn index>, "tool_calls": [{"name": "...", "arguments": {...}, "result": {...}}]}]}
Include every seller turn, with "tool_calls": [] where no tool is needed."""

JUDGE_PROMPT = """You check a tool-using e-commerce conversation. For each seller reply, find shop facts (product
names, prices, specs, stock, delivery, payment options, policies, discounts, warranty, order details) that are NOT
supported by any tool result shown before that reply in the same conversation. Small talk, questions to the buyer,
general advice and restating what the buyer said are not shop facts. Be strict but do not invent problems.
Return only JSON: {"unsupported": [{"i": <turn index>, "fact": "<short quote>"}]} (empty list if all supported)."""


EXAMPLE_CHAT = """[0] ক্রেতা: একটা rice cooker লাগবে, ৩০০০ টাকার মধ্যে।
[0] বিক্রেতা: জি, RiceMate ১.৮ লিটার আছে ২৬৫০ টাকা। Non-stick pot, auto keep-warm।
[1] ক্রেতা: কয়জনের রান্না হবে?
[1] বিক্রেতা: ৪-৫ জনের ভাত একবারে হয়ে যাবে। Warranty ১ বছর।
[2] ক্রেতা: আচ্ছা, ছবি দেন তো।
[2] বিক্রেতা: অবশ্যই, ছবি পাঠিয়ে দিলাম।
[3] ক্রেতা: Uttara-তে delivery charge কত?
[3] বিক্রেতা: Uttara-তে delivery charge ১০০ টাকা, ১-২ দিনে পাবেন।
[4] ক্রেতা: Charge-টা একটু কমান না।
[4] বিক্রেতা: আচ্ছা, আপনার জন্য ২০ টাকা কম রাখলাম, ৮০ টাকা দিলেই হবে।
[5] ক্রেতা: COD হবে তো?
[5] বিক্রেতা: জি, cash on delivery, আগে কোনো টাকা লাগবে না।
[6] ক্রেতা: ঠিক আছে, order করে দেন।
[6] বিক্রেতা: Order confirm! Total ২৭৩০ টাকা, delivery সহ। Order number: ১৫০২।"""

EXAMPLE_JSON = json.dumps({"turns": [
    {"i": 0, "tool_calls": [
        {"name": "search_products", "arguments": {"query": "rice cooker", "max_price": 3000},
         "result": {"products": [{"product_id": "P-RM18", "name": "RiceMate 1.8L", "price": 2650}]}},
        {"name": "get_product_details", "arguments": {"product_id": "P-RM18"},
         "result": {"product_id": "P-RM18", "name": "RiceMate 1.8L", "price": 2650,
                    "details": {"pot": "non-stick", "features": "auto keep-warm", "serves": "4-5 people"},
                    "warranty": "1 year"}}]},
    {"i": 1, "tool_calls": []},
    {"i": 2, "tool_calls": [{"name": "send_product_media", "arguments": {"product_id": "P-RM18"}, "result": {"sent": True}}]},
    {"i": 3, "tool_calls": [{"name": "get_delivery_quote", "arguments": {"area": "Uttara"},
                             "result": {"area": "Uttara", "charge": 100, "days": "1-2 days", "cod_available": True}}]},
    {"i": 4, "tool_calls": [{"name": "get_offers", "arguments": {},
                             "result": {"offers": [{"type": "delivery_discount", "amount": 20}]}}]},
    {"i": 5, "tool_calls": [{"name": "get_shop_policy", "arguments": {"topic": "payment"},
                             "result": {"topic": "payment", "text": "Cash on delivery; no advance payment needed."}}]},
    {"i": 6, "tool_calls": [{"name": "create_order",
                             "arguments": {"items": [{"product_id": "P-RM18", "qty": 1}], "area": "Uttara", "payment_method": "cod"},
                             "result": {"order_id": "1502", "item_total": 2650, "delivery_charge": 80, "grand_total": 2730}}]},
]}, ensure_ascii=False)

REPAIR_NOTE = """Your previous JSON is below, followed by its problems. Return the full corrected JSON (all turns),
keeping everything that was right and fixing every problem."""

NOISE_PROMPT = """You check a Bangla buyer-seller chat about one product. Some exchanges were pasted in by mistake from
chats about other products (for example asking whether baby cereal can be washed, or whether a gas stove is food
grade). List the indices of exchanges whose question or answer clearly does not make sense for THIS product.
Normal sales talk (price, delivery, payment, warranty, color, size, pictures, ordering) always makes sense.
Be conservative: list an exchange only if it is clearly about a different kind of product.
Return only JSON: {"off_topic": [<index>, ...]}"""
