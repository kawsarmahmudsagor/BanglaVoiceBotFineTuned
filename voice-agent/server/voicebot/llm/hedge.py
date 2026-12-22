"""A second identical request when the first one stalls: a cloud LLM's time to first token has a long tail (0.7 s median,
3-4 s for one turn in ten), and a stalled request seldom predicts the next one."""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable, Iterator

log = logging.getLogger(__name__)
_POLL_S = 0.05


def _has_output(chunk) -> bool:
    for choice in getattr(chunk, "choices", None) or []:
        delta = getattr(choice, "delta", None)
        if getattr(delta, "content", None) or getattr(delta, "tool_calls", None) or getattr(choice, "finish_reason", None):
            return True
    return False


class _Attempt:
    def __init__(self, open_stream: Callable, out: queue.Queue) -> None:
        self.held: list = []          # chunks before the first with output
        self.cancelled = threading.Event()
        threading.Thread(target=self._run, args=(open_stream, out), name="llm-request", daemon=True).start()

    def _run(self, open_stream, out) -> None:
        try:
            response = open_stream()
            try:
                for chunk in response:
                    if self.cancelled.is_set():
                        return
                    out.put((self, "chunk", chunk))
            finally:
                response.close()
            out.put((self, "end", None))
        except Exception as e:   # raised again by the reader
            out.put((self, "error", e))


def hedged(open_stream: Callable, after_s: float, stop_event: threading.Event,
           on_second: Callable[[], None] | None = None) -> Iterator:
    """The chunks of open_stream(); when it has produced no output after after_s, a second one is opened and the first of
    the two to produce any is used. The other is dropped. An error is raised once no request is left. Ends early when
    stop_event is set, also while still waiting. on_second is told when the second one is asked."""
    out: queue.Queue = queue.Queue()
    started = time.monotonic()
    live = [_Attempt(open_stream, out)]
    attempts, winner, second = list(live), None, False
    try:
        while not stop_event.is_set():
            if winner is None and not second and time.monotonic() - started >= after_s:
                second = True
                log.info("no LLM output after %.1f s: asking a second time", after_s)
                if on_second is not None:
                    on_second()
                attempts.append(_Attempt(open_stream, out))
                live.append(attempts[-1])
            try:
                attempt, kind, value = out.get(timeout=_POLL_S)
            except queue.Empty:
                continue
            if attempt not in live:
                continue
            if kind == "error":
                live.remove(attempt)
                if not live:
                    raise value
                continue
            if winner is None:
                if kind == "chunk" and not _has_output(value):
                    attempt.held.append(value)
                    continue
                winner, live = attempt, [attempt]
                for other in attempts:
                    if other is not winner:
                        other.cancelled.set()
                yield from attempt.held
            if kind == "end":
                return
            yield value
    finally:
        for attempt in attempts:
            attempt.cancelled.set()
