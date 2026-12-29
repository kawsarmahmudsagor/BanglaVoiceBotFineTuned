import enum
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from reapp.db.base import TimestampedBase

if TYPE_CHECKING:
    from reapp.models.rag import RagSource


class EmbeddingMigrationStatus(str, enum.Enum):
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


DEFAULT_EMBEDDING_MODEL = "google/gemini-embedding-2"


class AgentConfig(TimestampedBase):
    """Dashboard-configurable agent settings the agent worker reads per call.

    Singleton table: the migration inserts the one row and a unique index on a
    constant stops a second one, so the API and the agent worker never race to
    create it. Always go through reapp.repositories.agent_config_repo.get.

    Nullable fields mean "use the default": the env Settings for identity, LLM
    and voice, and the code defaults (reapp.agent.prompt_defaults) for the prompt
    and greetings -- so later improvements to a default still reach installs
    that never customised it. See reapp.services.agent_config_service.resolve.
    """

    __tablename__ = "agent_config"

    # Identity
    assistant_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    agency_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # Where the agent sends customers for details it doesn't have.
    agency_phone: Mapped[str | None] = mapped_column(String(50), nullable=True)
    agency_address: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # Prompt templates (str.format placeholders, validated on save)
    prompt_identity_rules: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Instructions passed to generate_reply, not text spoken verbatim.
    greeting_inbound: Mapped[str | None] = mapped_column(Text, nullable=True)
    greeting_coldcall: Mapped[str | None] = mapped_column(Text, nullable=True)
    # A scheduled call to a lead with a booked viewing; greeting_coldcall is the rest.
    greeting_followup: Mapped[str | None] = mapped_column(Text, nullable=True)

    # LLM
    llm_model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # OpenRouter only; NULL = LLM_REASONING_EFFORT.
    reasoning_effort: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # Fernet token (reapp.services.secrets) for the OpenRouter API key. Never
    # returned by the API -- only has_api_key.
    api_key_encrypted: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Voice models, slugs from the voice service catalog. NULL = the voice service's
    # .env default (STT_FINAL, TTS_MODEL, TTS_REF, ...).
    stt_model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    tts_model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    # Reference voice clip of tts_model.
    tts_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    tts_fast: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    tts_nfe_step: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Voices whose স is respelled শ for the TTS.
    tts_sh_voices: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # Call behaviour: whether the caller may interrupt the agent, and how the customer is
    # told from other voices in the room: off (everyone is answered), diarization (by the
    # sound of the voice) or isolation (the voice nearest the mic).
    barge_in_enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    speaker_filter: Mapped[str] = mapped_column(
        String(20), default="diarization", server_default="diarization"
    )
    # The Jev pipeline: a small model starts sure searches early, and a lightweight OpenRouter
    # model (NULL = the voice service's default) writes the short line said meanwhile. Off = the
    # main LLM alone, with fixed "one moment" clips.
    jev_enabled: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    # A short line before the answer while a tool runs: Jev's written one or the fixed clip.
    # Off = silence until the answer; Jev's early searches stay.
    quick_replies_enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true"
    )
    quick_line_model: Mapped[str | None] = mapped_column(String(120), nullable=True)

    # Knowledge base (RAG)
    rag_enabled: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    rag_top_k: Mapped[int] = mapped_column(Integer, default=5, server_default="5")
    rag_similarity_threshold: Mapped[float] = mapped_column(
        Float, default=0.45, server_default="0.45"
    )
    embedding_model: Mapped[str] = mapped_column(
        String(128), default=DEFAULT_EMBEDDING_MODEL, server_default=DEFAULT_EMBEDDING_MODEL
    )
    chunk_size: Mapped[int] = mapped_column(Integer, default=512, server_default="512")
    chunk_overlap: Mapped[int] = mapped_column(Integer, default=50, server_default="50")

    # An in-progress/last "change embedding model" run. NULL status = none ran.
    embedding_migration_status: Mapped[str | None] = mapped_column(String(16), nullable=True)
    embedding_migration_target: Mapped[str | None] = mapped_column(String(128), nullable=True)
    embedding_migration_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Sources the agent may search (agent_config_rag_sources). Empty = all.
    rag_sources: Mapped[list["RagSource"]] = relationship(
        secondary="agent_config_rag_sources", lazy="selectin"
    )
