"""Pipeline stages, in execution order (spec section 4.1)."""
from __future__ import annotations

from ytds.store import Stage

STAGES: tuple[Stage, ...] = (
    "download",
    "cut",
    "separate",
    "pieces",
    "transcribe_a",
    "transcribe_b",
    "punctuate_pieces",
    "group",
    "quality",
    "select",
    "punctuate",
)
# ElevenLabs TTS batches (spec 2026-12-08)
EL_STAGES: tuple[Stage, ...] = ("parse", "generate", "prepare", "check", "transliterate")


def stages_of(video: dict) -> tuple[Stage, ...]:
    """The stages a video (or batch) runs, by its origin."""
    return EL_STAGES if video.get("origin") == "elevenlabs" else STAGES
