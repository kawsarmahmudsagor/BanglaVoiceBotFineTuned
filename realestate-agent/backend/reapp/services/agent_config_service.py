"""Resolves the agent_config row into the values a call actually uses.

NULL fields fall back to the env Settings (identity, LLM) or the code
defaults in reapp.agent.prompt_defaults (prompt, greetings), so a fresh database
behaves exactly like the env-only setup did."""

import logging
import string
from dataclasses import dataclass, field

from sqlalchemy import update
from sqlalchemy.orm import Session

from reapp.agent.prompt_defaults import DEFAULTS, PLACEHOLDERS
from reapp.config import Settings, get_settings
from reapp.models.agent_config import DEFAULT_EMBEDDING_MODEL, AgentConfig
from reapp.models.rag import RagSource, RagSourceStatus
from reapp.services.secrets import decrypt_secret

logger = logging.getLogger("agent_config")

_RETIRED_LANGUAGE_PLACEHOLDER = "{default_language}"


class TemplateError(ValueError):
    """A prompt/greeting template uses a placeholder it isn't allowed to."""


def validate_template(template: str, allowed: frozenset[str]) -> None:
    """Rejects anything but plain {name} placeholders from `allowed`: dotted or
    indexed fields, !r/!s conversions, format specs, positional {} and stray
    single braces. Raises TemplateError naming the problem."""
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as exc:
        raise TemplateError(f"{exc}. Literal braces must be doubled: {{{{ and }}}}") from exc

    for _literal, field, format_spec, conversion in parsed:
        if field is None:
            continue
        if field == "" or field.isdigit():
            raise TemplateError(
                "Empty or positional placeholder {} isn't allowed. Literal braces must be "
                "doubled: {{ and }}"
            )
        if "." in field or "[" in field:
            raise TemplateError(f"Placeholder {{{field}}} can't use attribute or index access")
        if conversion:
            raise TemplateError(f"Placeholder {{{field}!{conversion}}} can't use a conversion")
        if format_spec:
            raise TemplateError(f"Placeholder {{{field}:{format_spec}}} can't use a format spec")
        if field not in allowed:
            names = ", ".join(f"{{{name}}}" for name in sorted(allowed))
            raise TemplateError(f"Unknown placeholder {{{field}}}. Allowed: {names}")


def render_template(field: str, template: str | None, values: dict[str, str]) -> str:
    """Formats a stored template, falling back to the code default (and logging
    an error) when the stored text is invalid -- a bad row must never break a call."""
    default = DEFAULTS[field]
    if template is not None:
        # Templates saved before the language setting went away may still hold it.
        template = template.replace(_RETIRED_LANGUAGE_PLACEHOLDER, "Bangla")
        try:
            validate_template(template, PLACEHOLDERS[field])
            return template.format(**values)
        except (TemplateError, KeyError, ValueError, IndexError):
            logger.error("stored %s template is invalid, using the default", field, exc_info=True)
    return default.format(**values)


@dataclass
class ResolvedAgentConfig:
    assistant_name: str
    agency_name: str
    # Raw templates (None = code default); render with render_template.
    prompt_identity_rules: str | None
    greeting_inbound: str | None
    greeting_coldcall: str | None
    # Voice catalog slug; None = the voice service's default LLM.
    llm_model: str | None
    temperature: float | None
    max_output_tokens: int | None
    # Decrypted dashboard OpenRouter key, else OPENROUTER_API_KEY.
    api_key: str
    rag_enabled: bool = False
    rag_top_k: int = 5
    rag_similarity_threshold: float = 0.45
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size: int = 512
    chunk_overlap: int = 50
    # Sources the agent may search; empty = every searchable source.
    rag_source_ids: list[str] = field(default_factory=list)
    # OpenRouter reasoning effort (none/minimal/low/medium/high).
    reasoning_effort: str = "minimal"
    agency_phone: str = ""
    agency_address: str = ""
    # Raw template like the greetings above: a call to a lead with a booked viewing.
    greeting_followup: str | None = None
    # Voice settings; None = the voice service's .env default.
    stt_model: str | None = None
    tts_model: str | None = None
    tts_ref: str | None = None
    tts_fast: bool | None = None
    tts_nfe_step: int | None = None
    tts_sh_voices: str | None = None
    # The caller may interrupt the agent; how other voices are told from the customer (off, diarization, isolation).
    barge_in_enabled: bool = True
    speaker_filter: str = "diarization"
    # The Jev pipeline and the lightweight model it uses; None = the voice service's.
    jev_enabled: bool = False
    quick_replies_enabled: bool = True
    quick_line_model: str | None = None


def resolve(row: AgentConfig | None, settings: Settings | None = None) -> ResolvedAgentConfig:
    settings = settings or get_settings()
    if row is None:
        row = AgentConfig()

    api_key = settings.openrouter_api_key
    if row.api_key_encrypted:
        decrypted = decrypt_secret(row.api_key_encrypted)
        if decrypted:
            api_key = decrypted
        else:
            logger.warning(
                "could not decrypt the saved OpenRouter API key (SETTINGS_ENCRYPTION_KEY unset or "
                "changed?), falling back to the env key"
            )

    return ResolvedAgentConfig(
        assistant_name=row.assistant_name or settings.agent_display_name,
        agency_name=row.agency_name or settings.agency_name,
        prompt_identity_rules=row.prompt_identity_rules,
        greeting_inbound=row.greeting_inbound,
        greeting_coldcall=row.greeting_coldcall,
        greeting_followup=row.greeting_followup,
        llm_model=row.llm_model,
        temperature=row.temperature,
        max_output_tokens=row.max_output_tokens,
        api_key=api_key,
        rag_enabled=bool(row.rag_enabled),
        rag_top_k=row.rag_top_k if row.rag_top_k is not None else 5,
        rag_similarity_threshold=(
            row.rag_similarity_threshold if row.rag_similarity_threshold is not None else 0.45
        ),
        embedding_model=row.embedding_model or DEFAULT_EMBEDDING_MODEL,
        chunk_size=row.chunk_size if row.chunk_size is not None else 512,
        chunk_overlap=row.chunk_overlap if row.chunk_overlap is not None else 50,
        rag_source_ids=[str(source.id) for source in (row.rag_sources or [])],
        reasoning_effort=row.reasoning_effort or settings.llm_reasoning_effort,
        agency_phone=row.agency_phone or settings.agency_phone,
        agency_address=row.agency_address or settings.agency_address,
        stt_model=row.stt_model,
        tts_model=row.tts_model,
        tts_ref=row.tts_ref,
        tts_fast=row.tts_fast,
        tts_nfe_step=row.tts_nfe_step,
        tts_sh_voices=row.tts_sh_voices,
        barge_in_enabled=row.barge_in_enabled is not False,
        speaker_filter=row.speaker_filter or "diarization",
        jev_enabled=bool(row.jev_enabled),
        quick_replies_enabled=row.quick_replies_enabled is not False,
        quick_line_model=row.quick_line_model,
    )


def embedding_api_key(config: ResolvedAgentConfig, settings: Settings | None = None) -> str:
    """The OpenRouter key embeddings use: the dashboard-saved key, else
    OPENROUTER_API_KEY (resolve() already falls back to it). Empty = embeddings
    can't run."""
    settings = settings or get_settings()
    return config.api_key or settings.openrouter_api_key


def chunking_changed(row: AgentConfig, values: dict) -> bool:
    """True if a PATCH's values change chunk_size or chunk_overlap."""
    return any(
        key in values and values[key] != getattr(row, key)
        for key in ("chunk_size", "chunk_overlap")
    )


def mark_sources_stale(db: Session) -> int:
    """Chunk settings changed: every ready source was embedded with the old
    ones. They stay searchable; "Reindex all" re-embeds them. Doesn't commit."""
    result = db.execute(
        update(RagSource)
        .where(RagSource.status == RagSourceStatus.ready.value)
        .values(status=RagSourceStatus.stale.value)
    )
    return result.rowcount or 0


def load() -> ResolvedAgentConfig:
    """Reads the config fresh (call it once per call, so dashboard edits apply to
    the next call without restarting the voice service). Falls back to env/code
    defaults if the database can't be read."""
    from reapp.db.session import SessionLocal
    from reapp.repositories import agent_config_repo

    db = SessionLocal()
    try:
        return resolve(agent_config_repo.get(db))
    except Exception:
        logger.exception("could not load agent_config, using env defaults")
        return resolve(None)
    finally:
        db.close()
