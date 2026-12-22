"""Speaker diarization for the call slots: one Nemotron model (about 1 GB of VRAM), shared by every slot's stream.

A call answers the customer only: other voices in the room neither get a reply nor interrupt the agent
(voicebot.session). A model that cannot be loaded leaves the calls working without it.
"""

import threading
from typing import Any, Callable

# Consecutive utterances by one other speaker after which the agent answers them (the phone was handed over).
TAKEOVER_TURNS = 3


class SharedModel:
    """The model interface voicebot.diarizer.Diarizer uses, over one model loaded once, by the first slot that needs
    it. Every slot runs the same streaming mode, so the streams can share the processor."""

    def __init__(self, make: Callable[[], Any] | None = None) -> None:
        self._make = make or _nemotron
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is None:
                model = self._make()
                model.load()
                self._model = model

    def open(self, mode: str):
        return self._model.open(mode)

    def diarizer(self, on_error: Callable[[str, str], None]):
        """A slot session's diarizer_factory."""
        from voicebot.diarizer import Diarizer
        return Diarizer(self, on_error=on_error)


def _nemotron():
    from voicebot.diarizer import NemotronModel
    return NemotronModel(device="cuda")


def switch_on(session) -> None:
    """Starts the speaker filter (diarization or isolation) on a slot's session, off this thread; also after an error in an earlier call stopped it."""
    if getattr(session, "diarize_calls", False) and not session.diarization:
        session.handle({"type": "update_settings", "diarization": True})
