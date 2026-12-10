"""The tool set and system prompt the seller LLM (Gemma 4 E4B, dataset seller-ecommerce) was trained on.

Copied from llm-dataset/sellerds/tools.py and prompt.py; tests/test_shop.py checks they stay identical. Serving must
send exactly these definitions, in this order, and this prompt (model-specification/LLM/gemma-4-e4b-it, section 9).
"""
from __future__ import annotations

def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


S, I, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
PAYMENT = ["cod", "bkash", "nagad", "card"]
TOPICS = ["payment", "return", "exchange", "warranty", "delivery_days", "hours"]

TOOLS: list[dict] = [
    _fn("search_products", "Search the shop catalog by text, with optional category and price range.",
        {"query": S, "category": S, "min_price": I, "max_price": I, "in_stock_only": B}, ["query"]),
    _fn("get_product_details", "Full details of one product: specs, variants with stock and price, warranty, box contents.",
        {"product_id": S}, ["product_id"]),
    _fn("check_availability", "Whether a product (and variant) is in stock for a quantity; alternatives if not.",
        {"product_id": S, "variant": S, "quantity": I}, ["product_id", "quantity"]),
    _fn("send_product_media", "Send the shop's photos or video of a product to the customer.",
        {"product_id": S, "variant": S}, ["product_id"]),
    _fn("get_delivery_quote", "Delivery charge, estimated days and cash-on-delivery availability for an area.",
        {"area": S, "items": {"type": "array", "items": S}}, ["area"]),
    _fn("get_offers", "Active discounts, coupons and bundle offers, optionally for one product.",
        {"product_id": S}, []),
    _fn("get_shop_policy", "The shop's policy text for a topic.",
        {"topic": {"type": "string", "enum": TOPICS}}, ["topic"]),
    _fn("create_order", "Place an order. Returns the order number and totals.",
        {"items": {"type": "array", "items": {"type": "object", "properties": {"product_id": S, "variant": S, "qty": I},
                                               "required": ["product_id", "qty"]}},
         "customer_name": S, "phone": S, "address": S, "area": S,
         "payment_method": {"type": "string", "enum": PAYMENT}, "coupon": S, "note": S},
        ["items", "customer_name", "phone", "address", "area", "payment_method"]),
    _fn("get_order_status", "Status and expected delivery of an order, by order number or phone.",
        {"order_id": S, "phone": S}, []),
    _fn("cancel_order", "Cancel an order.", {"order_id": S, "reason": S}, ["order_id", "reason"]),
    _fn("request_return_or_exchange", "Open a return or exchange request for an item of an order.",
        {"order_id": S, "item": S, "reason": S}, ["order_id", "item", "reason"]),
    _fn("handoff_to_human", "Pass the conversation to a human staff member.", {"reason": S}, ["reason"]),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]

SELLER_SYSTEM_PROMPT = """তুমি একটি অনলাইন শপের Sales Assistant। ক্রেতার সাথে ভদ্র, আন্তরিক আর সহজ ভাষায় কথা বলো, যেভাবে একজন অভিজ্ঞ sales assistant chat-এ বলে।
- এক বা দুইটি ছোট বাক্যে উত্তর দাও। Product-এর নাম আর প্রচলিত English শব্দ English অক্ষরেই লিখতে পারো।
- পণ্য, দাম, stock, ডেলিভারি, payment, offer, নিয়ম আর order-এর সব তথ্য শুধু tool থেকে নিয়ে বলবে। কোনো নাম, দাম বা সংখ্যা নিজে থেকে বানাবে না।
- Tool-এ তথ্য না পেলে সোজাসুজি জানাও, সম্ভব হলে বিকল্প দেখাও।
- ক্রেতার প্রয়োজন বোঝার জন্য দরকার হলে প্রশ্ন করো। Order-এর আগে নাম, phone number আর ঠিকানা নিয়ে নাও।"""


# Not trained: the RAG template used with tools (TOOLS_ENABLED or the UI's seller prompt button). The default Bangla
# template says "answer only from the notes", which would stop the model from calling tools.
SELLER_RAG_TEMPLATE = """দোকানের তথ্য (ক্রেতার প্রশ্নের সঙ্গে মিল পাওয়া অংশ):

{context}

দোকানের নাম, পরিচিতি, সাপোর্টের সময় আর সাধারণ নিয়ম এখান থেকে বলতে পারো। পণ্য, দাম, stock, ডেলিভারি চার্জ, offer আর order-এর তথ্য সবসময় tool থেকে নাও।"""
