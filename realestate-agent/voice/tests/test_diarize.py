import threading
import time
from types import SimpleNamespace as NS

import pytest

from revoice.diarize import SharedModel, switch_on


def test_the_slots_share_one_model_loaded_once():
    made = []

    class Model:
        def __init__(self): made.append(self)
        def load(self): time.sleep(0.05)
        def open(self, mode): return (self, mode)

    shared = SharedModel(Model)
    assert not shared.ready
    threads = [threading.Thread(target=shared.load) for _ in range(3)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert shared.ready and len(made) == 1 and shared.open("ultra_low_latency") == (made[0], "ultra_low_latency")


def test_a_failed_load_is_tried_again():
    def broken(): raise ImportError("no transformers")
    shared = SharedModel(broken)
    with pytest.raises(ImportError):
        shared.load()
    assert not shared.ready


def test_switch_on_only_when_wanted_and_off():
    sent = []
    for wanted, running in ((True, False), (True, True), (False, False)):
        switch_on(NS(diarize_calls=wanted, diarization=running, handle=sent.append))
    switch_on(NS())   # a session never built with it
    assert sent == [{"type": "update_settings", "diarization": True}]
