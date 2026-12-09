"""The v1 tool set (model-specification/LLM/gemma-4-e4b-it/gemma-4-e4b-it-specs.md, section 5),
canonical result shapes and the alias tables used to normalize annotator output."""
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
BY_NAME = {t["function"]["name"]: t["function"] for t in TOOLS}

# Required fields of each tool's result (canonical shape). Extra fields are allowed.
RESULT_FIELDS: dict[str, list[str]] = {
    "search_products": ["products"],
    "get_product_details": ["product_id", "name"],
    "check_availability": ["product_id", "in_stock"],
    "send_product_media": ["sent"],
    "get_delivery_quote": ["area", "charge", "days", "cod_available"],
    "get_offers": ["offers"],
    "get_shop_policy": ["topic", "text"],
    "create_order": ["order_id", "item_total", "delivery_charge", "grand_total"],
    "get_order_status": ["order_id", "status"],
    "cancel_order": ["order_id", "cancelled"],
    "request_return_or_exchange": ["ticket_id"],
    "handoff_to_human": ["handed_off"],
}

# Shapes shown to the annotator.
RESULT_EXAMPLES: dict[str, dict] = {
    "search_products": {"products": [{"product_id": "P-CITY14", "name": "CityPack 14", "price": 2200, "summary": "padded laptop compartment"}]},
    "get_product_details": {"product_id": "P-CITY14", "name": "CityPack 14", "price": 2200,
                            "details": {"colors": "black, dark blue", "strap": "padded"}, "warranty": "none", "in_box": "bag"},
    "check_availability": {"product_id": "P-CITY14", "variant": "black", "in_stock": True, "alternatives": []},
    "send_product_media": {"sent": True},
    "get_delivery_quote": {"area": "Mirpur", "charge": 80, "days": "1-2 working days", "cod_available": True},
    "get_offers": {"offers": []},
    "get_shop_policy": {"topic": "payment", "text": "Cash on delivery; pay the delivery person after checking the product."},
    "create_order": {"order_id": "1241", "item_total": 2450, "delivery_charge": 80, "grand_total": 2530},
    "get_order_status": {"order_id": "1241", "status": "shipped", "expected_delivery": "tomorrow"},
    "cancel_order": {"order_id": "1241", "cancelled": True},
    "request_return_or_exchange": {"ticket_id": "R-311", "next_steps": "courier picks up within 2 days"},
    "handoff_to_human": {"handed_off": True},
}

# Argument aliases per tool (annotator name -> canonical name). "*" applies to every tool.
ARG_ALIASES: dict[str, dict[str, str]] = {
    "*": {"productId": "product_id", "id": "product_id"},
    "search_products": {"q": "query", "budget": "max_price", "price_max": "max_price", "price_min": "min_price"},
    "check_availability": {"qty": "quantity"},
    "get_delivery_quote": {"location": "area", "city": "area"},
    "create_order": {"name": "customer_name", "payment": "payment_method", "customer_phone": "phone"},
}
ITEM_ALIASES = {"quantity": "qty", "productId": "product_id", "id": "product_id"}

ENUM_ALIASES: dict[str, dict[str, str]] = {
    "payment_method": {"cash on delivery": "cod", "cash_on_delivery": "cod", "cash": "cod", "bkash": "bkash",
                       "nagad": "nagad", "card": "card", "cod": "cod"},
    "topic": {"delivery days": "delivery_days", "delivery": "delivery_days", "delivery_day": "delivery_days",
              "returns": "return", "refund": "return", "return policy": "return", "payment methods": "payment",
              "payment_methods": "payment", "payment": "payment", "exchange": "exchange", "warranty": "warranty",
              "hours": "hours", "opening hours": "hours", "return": "return"},
}

RESULT_ALIASES: dict[str, dict[str, str]] = {
    "get_delivery_quote": {"delivery_charge": "charge", "fee": "charge", "delivery_days": "days", "eta": "days",
                           "cod": "cod_available"},
    "create_order": {"order_number": "order_id", "total_amount": "grand_total", "total": "grand_total",
                     "subtotal": "item_total", "items_total": "item_total", "delivery": "delivery_charge",
                     "charge": "delivery_charge"},
    "get_shop_policy": {"policy": "text", "description": "text", "details": "text"},
    "check_availability": {"available": "in_stock", "status": "in_stock"},
    "send_product_media": {"media_sent": "sent", "status": "sent"},
}
