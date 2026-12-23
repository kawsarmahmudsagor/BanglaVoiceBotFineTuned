"""The online shop's part of the Jev pipeline, for the seller tools (voicebot.shop.tools_v1)."""

from voicebot.jev.intent import Profile

SHOP = Profile(
    role="online shop's sales assistant",
    # Only what needs no product id, order or phone number: a lookup started early must not guess one.
    lookups={
        "search_products": "They want products found or a search changed: a kind of product, colour, price range, more "
                           "options, cheaper ones, or whether the shop has something. Not a question about a product "
                           "already found, whose details are in last_lookup.",
        "get_offers": "They ask about offers, discounts, coupons or bundles.",
        "get_delivery_quote": "They ask what delivery to a place costs or how long it takes.",
        "get_shop_policy": "They ask about the shop's rules: payment, returns, exchange, warranty, delivery days, opening hours.",
    },
    steps={
        "product_details": (("get_product_details", "check_availability", "send_product_media"),
                            "They ask about one product already named: its details, sizes, colours, stock or photos."),
        "order": (("create_order", "get_order_status", "cancel_order", "request_return_or_exchange", "handoff_to_human"),
                  "They want to place, follow, cancel, return or change an order, or a person to talk to, or they are "
                  "giving or confirming an order's details: name, address, phone number, size, quantity."),
    },
    small_talk="Greeting, thanks, goodbye, a pause, asking to repeat, or anything answered from what was already said.",
    several="Two or more requests that need separate steps, such as a search and an order.",
    argument_rules="""You write the arguments of a lookup for an online shop's sales assistant in Bangladesh.
Reply with JSON only: {"<tool name>": {arguments}} for the ONE tool that fits latest_message. Use only what the customer \
said in this conversation and leave everything else out. A short follow-up changes the last search in last_tools: keep \
its other arguments that still hold. "এক হাজার" is 1000, "পনেরোশো" is 1500. Write product names and areas in Bengali script.

Tools:
""",
    line_rules="""- Make it fit latest_message and the conversation: the product, colour, size or area they just gave, in their own words.
- For products, stock, offers, delivery or rules say you are looking: "দেখছি", "খুঁজে দেখছি", "মিলিয়ে দেখছি". For order \
details they gave say you are noting them, naming the detail latest_message really gives: "ঠিকানাটা লিখে নিচ্ছি" only for \
an address, "নম্বরটা নিচ্ছি" only for a phone number. When latest_message only agrees or confirms: "জি, এক মুহূর্ত", \
"জি, একটু সময় দিন".""")
