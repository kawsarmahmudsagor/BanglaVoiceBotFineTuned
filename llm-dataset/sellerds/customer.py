"""Insert the "ask for name, phone and address" exchange before create_order and fill its arguments."""
from __future__ import annotations

import copy
import random
import re

from .model import Conversation, Turn

ASK = [
    "অর্ডার করার জন্য আপনার নাম, phone number আর পুরো ঠিকানাটা দিন।",
    "জি, অর্ডারটা করে দিচ্ছি। আপনার নাম, phone number আর delivery address-টা বলবেন?",
    "অবশ্যই। Order confirm করতে আপনার নাম, mobile number আর ঠিকানা লাগবে।",
    "ঠিক আছে। আপনার নাম, phone number আর বাসার ঠিকানাটা দিলে order place করে দিচ্ছি।",
]
NAMES = ["রাহাত হোসেন", "নুসরাত জাহান", "তানভীর আহমেদ", "সুমাইয়া আক্তার", "মাহমুদুল হাসান", "ফারজানা ইসলাম",
         "আরিফ রহমান", "সাবরিনা খান", "রাকিবুল ইসলাম", "জান্নাতুল ফেরদৌস", "সাকিব আল হাসান", "তাসলিমা বেগম"]
AREAS = ["Mirpur", "Uttara", "Dhanmondi", "Mohammadpur", "Gulshan", "Banani", "Badda", "Rampura", "Motijheel",
         "Bashundhara R/A", "Khilgaon", "Jatrabari"]
PHONE_RE = re.compile(r"01[3-9][0-9]{8}")
TO_BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def _area(conv: Conversation) -> str | None:
    for t in conv.turns:
        for c in t.calls:
            if c.name in ("get_delivery_quote", "create_order") and c.arguments.get("area"):
                return c.arguments["area"]
    return None


def add_customer_details(conv: Conversation, rng: random.Random) -> tuple[Conversation, bool]:
    """Returns (conversation, inserted). Fills create_order customer fields in every case."""
    conv = copy.deepcopy(conv)
    k = next((i for i, t in enumerate(conv.turns) if any(c.name == "create_order" for c in t.calls)), None)
    if k is None:
        return conv, False
    area = _area(conv) or rng.choice(AREAS)
    name = rng.choice(NAMES)
    phone = "01" + str(rng.choice([3, 4, 5, 6, 7, 8, 9])) + "".join(str(rng.randint(0, 9)) for _ in range(8))
    house, road = rng.randint(1, 120), rng.randint(1, 30)
    address = f"বাসা {str(house).translate(TO_BN)}, রোড {str(road).translate(TO_BN)}, {area}"
    already = any(PHONE_RE.search(t.buyer) for t in conv.turns[: k + 1])
    inserted = False
    if not already:
        ask = Turn(buyer=conv.turns[k].buyer, seller=rng.choice(ASK), calls=[])
        details = Turn(buyer=f"{name}, {phone}, {address}", seller=conv.turns[k].seller, calls=conv.turns[k].calls)
        conv.turns[k: k + 1] = [ask, details]
        k += 1
        inserted = True
    for c in conv.turns[k].calls:
        if c.name == "create_order":
            a = c.arguments
            if inserted:
                a["customer_name"], a["phone"], a["address"] = name, phone, address
            else:  # the chat already has details: keep the annotator's, fill only what is missing
                found = next((m.group() for t in conv.turns[: k + 1] for m in [PHONE_RE.search(t.buyer)] if m), phone)
                a.setdefault("customer_name", name)
                a.setdefault("phone", found)
                a.setdefault("address", address)
            a.setdefault("area", area)
            a.setdefault("payment_method", "cod")
    return conv, inserted


def reroll_customer(conv: Conversation, rng: random.Random) -> Conversation:
    """New name, phone and house/road for an augmented copy; the area stays. Replaces the old values everywhere."""
    conv = copy.deepcopy(conv)
    order = next((c for t in conv.turns for c in t.calls if c.name == "create_order"), None)
    if order is None or not all(order.arguments.get(k) for k in ("customer_name", "phone", "address")):
        return conv
    old = {k: order.arguments[k] for k in ("customer_name", "phone", "address")}
    area = old["address"].rsplit(", ", 1)[-1]
    house, road = rng.randint(1, 120), rng.randint(1, 30)
    new = {"customer_name": rng.choice([n for n in NAMES if n != old["customer_name"]]),
           "phone": "01" + str(rng.choice([3, 4, 5, 6, 7, 8, 9])) + "".join(str(rng.randint(0, 9)) for _ in range(8)),
           "address": f"বাসা {str(house).translate(TO_BN)}, রোড {str(road).translate(TO_BN)}, {area}"}
    def sub(s: str) -> str:
        for k in ("address", "customer_name", "phone"):  # address first: it may contain the area only
            s = s.replace(old[k], new[k])
        return s
    for t in conv.turns:
        t.buyer, t.seller = sub(t.buyer), sub(t.seller)
        for c in t.calls:
            if c.name == "create_order":
                for k in new:
                    if c.arguments.get(k) == old[k]:
                        c.arguments[k] = new[k]
    return conv
