import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

SpeakerFilterLiteral = Literal["off", "diarization", "isolation"]
# The voice service knows how to ask each of these (voicebot.jev.small_models.QUICK_MODELS).
QuickLineModelLiteral = Literal[
    "google/gemini-3.5-flash-lite", "google/gemini-2.5-flash-lite", "anthropic/claude-haiku-5.5"
]
ReasoningEffortLiteral = Literal["none", "minimal", "low", "medium", "high"]


class AgentConfigOut(BaseModel):
    """Effective values (saved value, else the env/code default) plus flags
    saying which ones are still on their default."""

    assistant_name: str
    agency_name: str
    agency_phone: str
    agency_address: str
    # Template text; *_is_default = nothing saved, the code default is shown.
    prompt_identity_rules: str
    prompt_is_default: bool
    greeting_inbound: str
    greeting_inbound_is_default: bool
    greeting_coldcall: str
    greeting_coldcall_is_default: bool
    greeting_followup: str
    greeting_followup_is_default: bool

    # Voice catalog slugs; null = the voice service's default.
    llm_model: str | None
    temperature: float | None
    max_output_tokens: int | None
    # The saved value; null = the server default (reasoning_effort_default).
    reasoning_effort: ReasoningEffortLiteral | None
    reasoning_effort_default: ReasoningEffortLiteral
    # The key itself is never returned.
    has_api_key: bool
    # False when SETTINGS_ENCRYPTION_KEY is unset -> saving a key returns 400.
    encryption_available: bool

    rag_enabled: bool
    rag_top_k: int
    rag_similarity_threshold: float
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    embedding_migration_status: str | None
    embedding_migration_target: str | None
    embedding_migration_error: str | None
    # Sources the agent may search; empty = all ready sources.
    rag_source_ids: list[uuid.UUID]
    # False = no OpenRouter key for embeddings (OPENROUTER_API_KEY, or a saved
    # key with OpenRouter as the LLM provider): the knowledge base can't work.
    embedding_ready: bool

    stt_model: str | None
    tts_model: str | None
    tts_ref: str | None
    tts_fast: bool | None
    tts_nfe_step: int | None
    tts_sh_voices: str | None
    barge_in_enabled: bool
    speaker_filter: SpeakerFilterLiteral
    jev_enabled: bool
    quick_replies_enabled: bool
    # null = the voice service's default.
    quick_line_model: QuickLineModelLiteral | None

    updated_at: datetime | None
    # Set when the save went through but couldn't be fully checked (voice service down).
    warning: str | None = None


class AgentConfigUpdate(BaseModel):
    """Only the fields sent are changed. null resets a field to its default.
    api_key is write-only: omitted/null keeps the saved key, "" clears it."""

    assistant_name: str | None = Field(default=None, max_length=100)
    agency_name: str | None = Field(default=None, max_length=255)
    agency_phone: str | None = Field(default=None, max_length=50)
    agency_address: str | None = Field(default=None, max_length=255)
    prompt_identity_rules: str | None = Field(default=None, max_length=20000)
    greeting_inbound: str | None = Field(default=None, max_length=2000)
    greeting_coldcall: str | None = Field(default=None, max_length=2000)
    greeting_followup: str | None = Field(default=None, max_length=2000)

    llm_model: str | None = Field(default=None, max_length=255)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_output_tokens: int | None = Field(default=None, ge=1, le=32768)
    reasoning_effort: ReasoningEffortLiteral | None = None
    api_key: str | None = Field(default=None, max_length=500)

    # Voice catalog slugs; null resets to the voice service default.
    stt_model: str | None = Field(default=None, max_length=120)
    tts_model: str | None = Field(default=None, max_length=120)
    tts_ref: str | None = Field(default=None, max_length=255)
    tts_fast: bool | None = None
    tts_nfe_step: int | None = Field(default=None, ge=1, le=64)
    tts_sh_voices: str | None = Field(default=None, max_length=255)

    barge_in_enabled: bool | None = None
    speaker_filter: SpeakerFilterLiteral | None = None
    jev_enabled: bool | None = None
    quick_replies_enabled: bool | None = None
    quick_line_model: QuickLineModelLiteral | None = None

    rag_enabled: bool | None = None
    rag_top_k: int | None = Field(default=None, ge=1, le=20)
    rag_similarity_threshold: float | None = Field(default=None, ge=0, le=1)
    chunk_size: int | None = Field(default=None, ge=64, le=4096)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1024)
    # Replaces the source scope; [] = all sources.
    rag_source_ids: list[uuid.UUID] | None = None


class ModelOption(BaseModel):
    id: str
    label: str


class AgentConfigOptions(BaseModel):
    """Suggestions for the dashboard pickers. Voice models come from
    /api/voice/catalog."""

    embedding_models: list[ModelOption]
    # Allowed {placeholders} per template field.
    placeholders: dict[str, list[str]]
