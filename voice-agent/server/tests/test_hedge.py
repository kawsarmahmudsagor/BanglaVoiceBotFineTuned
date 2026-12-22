import threading
import time
from types import SimpleNamespace as NS

import pytest

from voicebot.llm.hedge import hedged


def chunk(text): return NS(choices=[NS(delta=NS(content=text, tool_calls=None), finish_reason=None)])


class Stream:
    def __init__(self, delay, *texts, error=None):
        self.delay, self.texts, self.error, self.closed = delay, texts, error, threading.Event()
    def __iter__(self):
        yield chunk("")   # the role-only first chunk is not output
        time.sleep(self.delay)
        if self.error: raise self.error
        for t in self.texts: yield chunk(t)
    def close(self): self.closed.set()


def run(*streams, after=0.1, stop=None):
    opened = []
    def open_stream():
        opened.append(streams[len(opened)])
        return opened[-1]
    texts = [c.choices[0].delta.content for c in hedged(open_stream, after, stop or threading.Event())]
    return "".join(texts), opened


def test_a_quick_request_is_asked_once():
    text, opened = run(Stream(0, "a", "b"))
    assert text == "ab" and len(opened) == 1


def test_a_stalled_request_is_overtaken_and_closed():
    slow = Stream(0.6, "slow")
    start = time.monotonic()
    text, opened = run(slow, Stream(0, "fast"))
    assert text == "fast" and len(opened) == 2 and time.monotonic() - start < 0.5
    assert slow.closed.wait(2)


def test_the_first_request_may_still_win():
    text, opened = run(Stream(0.2, "first"), Stream(0.8, "second"))
    assert text == "first" and len(opened) == 2


def test_errors_only_count_when_no_request_is_left():
    assert run(Stream(0.2, error=RuntimeError("x")), Stream(0.3, "ok"))[0] == "ok"
    with pytest.raises(RuntimeError):
        run(Stream(0, error=RuntimeError("x")))


def test_stop_ends_the_wait():
    stop = threading.Event()
    threading.Timer(0.1, stop.set).start()
    start = time.monotonic()
    assert run(Stream(1.0, "late"), after=5, stop=stop)[0] == "" and time.monotonic() - start < 0.5
