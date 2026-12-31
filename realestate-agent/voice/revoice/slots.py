"""Call slots: a pool of voice sessions, one live call per slot (spec §4.2). The settings applier (revoice.settings_apply)
rebuilds, adds and retires slots; every state change goes through the pool's lock."""

import threading
from dataclasses import dataclass
from typing import Any, Callable, Literal

# preview: lent to a TTS preview (internal API); loading: being (re)built; failed: built never, nothing to run.
SlotState = Literal["idle", "in_call", "loading", "failed", "preview"]


@dataclass(eq=False)   # compared by identity: the pool finds and removes the slot object itself
class Slot:
    id: int
    session: Any
    version: int
    state: SlotState
    call: Any = None
    # Set by a call whose session did not settle after it (revoice.call): released as failed and rebuilt, never reused.
    needs_rebuild: bool = False


class SlotPool:
    def __init__(self, build: Callable[[int, int], Any], size: int) -> None:
        """Builds the slots one at a time (the voicebot GPU sampler's start is not thread-safe)."""
        self._lock = threading.Lock()
        self.draining = False
        self.on_release: Callable[[Slot], None] | None = None
        self.slots = [Slot(id=i, session=build(i, 1), version=1, state="idle") for i in range(size)]

    def acquire(self) -> Slot | None:
        """Atomically takes an idle slot (marking it in_call); None when none is idle or the pool is draining."""
        with self._lock:
            if self.draining:
                return None
            return self._take("in_call")

    def take_for_preview(self) -> Slot | None:
        """An idle slot lent to a preview (even while draining: a preview does not use the LLM); None when none is
        idle. Give it back with release()."""
        with self._lock:
            return self._take("preview")

    def _take(self, state: SlotState) -> Slot | None:
        for slot in self.slots:
            if slot.state == "idle":
                slot.state = state
                return slot
        return None

    def loading(self) -> bool:
        """A slot will be free soon: one is being (re)built, or an LLM switch is under way."""
        with self._lock:
            return self.draining or any(s.state == "loading" for s in self.slots)

    def in_use(self) -> bool:
        with self._lock:
            return any(s.state in ("in_call", "preview") for s in self.slots)

    def release(self, slot: Slot) -> None:
        """Gives a slot back: idle, or failed when it needs a rebuild (the settings applier rebuilds it)."""
        with self._lock:
            slot.call = None
            if slot.state in ("in_call", "preview"):
                slot.state = "failed" if slot.needs_rebuild else "idle"
        if self.on_release is not None:
            self.on_release(slot)

    # ---------- the settings applier's side ----------

    def reserve(self, slot: Slot) -> bool:
        """Marks an idle or failed slot loading (no call can take it); False if it is busy or gone."""
        with self._lock:
            if slot in self.slots and slot.state in ("idle", "failed"):
                slot.state = "loading"
                return True
            return False

    def install(self, slot: Slot, session: Any, version: int) -> Any:
        """A loading slot's new session: the slot is idle on version. Returns the session it replaced."""
        with self._lock:
            old, slot.session, slot.version, slot.state = slot.session, session, version, "idle"
            slot.needs_rebuild = False
            return old

    def unload(self, slot: Slot) -> Any:
        """Takes a loading slot's session out (the caller closes it) so its VRAM is free before the new one loads."""
        with self._lock:
            old, slot.session = slot.session, None
            return old

    def restore(self, slot: Slot) -> None:
        """A loading slot whose rebuild failed: idle on its old session, failed if it never had one or that session needs
        a rebuild."""
        with self._lock:
            slot.state = "idle" if slot.session is not None and not slot.needs_rebuild else "failed"

    def add(self) -> Slot:
        """A new slot, loading, with no session yet (install or restore it), on the lowest free id."""
        with self._lock:
            used = {s.id for s in self.slots}
            slot = Slot(id=next(i for i in range(len(used) + 1) if i not in used), session=None, version=0,
                        state="loading")
            self.slots.append(slot)
            self.slots.sort(key=lambda s: s.id)
            return slot

    def retire(self, slot: Slot) -> bool:
        """Removes a slot nobody is using (idle, failed, or loading by the caller); False if it is in a call or a
        preview. The caller closes its session."""
        with self._lock:
            if slot in self.slots and slot.state in ("idle", "failed", "loading"):
                self.slots.remove(slot)
                return True
            return False

    def retire_idle(self) -> Slot | None:
        """Removes the highest-numbered idle or failed slot, if any (the caller closes its session)."""
        with self._lock:
            for slot in reversed(self.slots):
                if slot.state in ("idle", "failed"):
                    self.slots.remove(slot)
                    return slot
            return None

    def status(self) -> dict:
        with self._lock:
            return {
                "slots": [{"id": s.id, "state": s.state, "version": s.version} for s in self.slots],
                "draining": self.draining,
                "limit": len(self.slots),
            }
