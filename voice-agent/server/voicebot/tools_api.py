"""The tool set a voice session drives: anything that lists tool schemas and runs a call by name.

MockShop (the seller mock) is one executor; the real-estate agent brings another. An executor may also take the
session's event emitter (bind_emit) to push UI events of its own (e.g. a shortlist) next to the tool result.
"""
from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable


@runtime_checkable
class ToolExecutor(Protocol):
    def schemas(self) -> list[dict]:
        """OpenAI-style tool schemas offered to the model."""

    def call(self, name: str, args: dict) -> dict:
        """Run one tool call; a failure is returned as {"error": "..."}."""

    # Optional: bind_emit(self, emit: Callable[[dict], None] | None) -> None. The session calls it with its emit on
    # attach and with None on detach, only if the executor has it.


BindEmit = Callable[[dict], None]
