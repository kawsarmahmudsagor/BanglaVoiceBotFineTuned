"""Call slots: a fixed pool of voice sessions, one live call per slot (spec §4.2)."""

import threading
from dataclasses import dataclass
from typing import Any, Callable, Literal

SlotState = Literal["idle", "in_call", "loading", "failed"]


@dataclass
class Slot:
    id: int
    session: Any
    version: int
    state: SlotState
    call: Any = None


class SlotPool:
    def __init__(self, build: Callable[[int, int], Any], size: int) -> None:
        self._lock = threading.Lock()
        self.draining = False
        self.on_release: Callable[[Slot], None] | None = None
        self.slots = [Slot(id=i, session=build(i, 1), version=1, state="idle") for i in range(size)]

    def acquire(self) -> Slot | None:
        """Atomically takes an idle slot (marking it in_call); None when none is idle or the pool is draining."""
        with self._lock:
            if self.draining:
                return None
            for slot in self.slots:
                if slot.state == "idle":
                    slot.state = "in_call"
                    return slot
        return None

    def release(self, slot: Slot) -> None:
        with self._lock:
            slot.call = None
            if slot.state == "in_call":
                slot.state = "idle"
        if self.on_release is not None:
            self.on_release(slot)

    def status(self) -> dict:
        with self._lock:
            return {
                "slots": [{"id": s.id, "state": s.state, "version": s.version} for s in self.slots],
                "draining": self.draining,
                "limit": len(self.slots),
            }
