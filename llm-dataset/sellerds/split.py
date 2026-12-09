"""Held-out test and val selection, fixed before any augmentation."""
from __future__ import annotations

import random
from collections import defaultdict

from .model import Conversation

GENERIC = {
    "mens", "men", "womens", "women", "ladies", "kids", "kid", "baby", "smart", "electric", "digital", "wireless",
    "portable", "car", "bike", "set", "pack", "box", "mini", "pro", "inch", "the", "and", "with", "for", "of", "led",
    "usb", "home", "kitchen", "pet", "school", "office", "travel", "bangla", "single", "double", "combo",
}


def head_words(product: str) -> set[str]:
    words = [w.lower() for w in product.replace("-", " ").split()]
    return {w for w in words if w not in GENERIC and not any(ch.isdigit() for ch in w) and len(w) > 2}


def assign_splits(convs: list[Conversation], *, seed: int = 20261209, n_test: int = 40, n_val: int = 25) -> dict[str, str]:
    """conversation id -> "train" | "val" | "test". Products whose names match apart from sizes and generic words
    (Pressure Cooker / Pressure Cooker 3L) form one group, and a group goes to one split as a whole."""
    groups: dict[frozenset, list[str]] = defaultdict(list)
    for c in convs:
        groups[frozenset(head_words(c.product)) or frozenset([c.id])].append(c.id)
    keys = sorted(groups, key=lambda k: sorted(k))
    random.Random(seed).shuffle(keys)
    out: dict[str, str] = {}
    n = {"test": 0, "val": 0}
    for k in keys:
        split = "test" if n["test"] < n_test else "val" if n["val"] < n_val else "train"
        if split in n:
            n[split] += len(groups[k])
        for cid in groups[k]:
            out[cid] = split
    return out
