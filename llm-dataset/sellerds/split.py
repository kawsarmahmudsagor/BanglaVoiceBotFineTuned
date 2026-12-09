"""Held-out test and val selection, fixed before any augmentation."""
from __future__ import annotations

import random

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
    """conversation id -> "train" | "val" | "test". Training conversations sharing a head word with a test
    product move to test too, so near-duplicate products never straddle train and test."""
    rng = random.Random(seed)
    ids = [c.id for c in convs]
    test = set(rng.sample(ids, min(n_test, len(ids))))
    test_words = set().union(*(head_words(c.product) for c in convs if c.id in test)) if test else set()
    for c in convs:
        if c.id not in test and head_words(c.product) & test_words:
            test.add(c.id)
    rest = [i for i in ids if i not in test]
    val = set(rng.sample(rest, min(n_val, len(rest))))
    return {i: ("test" if i in test else "val" if i in val else "train") for i in ids}
