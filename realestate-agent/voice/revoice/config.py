"""Voice service settings: DB/JWT come from the backend's settings, the rest from VOICE_* env vars."""

import os
from dataclasses import dataclass
from pathlib import Path

from reapp.config import get_settings
from revoice.phone_reader import DEFAULT_MODELS

_OFF = ("0", "off", "false", "no")


def _on(value: str | None) -> bool:
    """An on/off switch: on unless set to 0, off, false or no."""
    return (value or "").strip().lower() not in _OFF


def _models(value: str | None) -> tuple[str, ...]:
    if not (value or "").strip():
        return DEFAULT_MODELS
    return tuple(m.strip() for m in value.split(",") if m.strip()) if _on(value) else ()


@dataclass(frozen=True)
class VoiceConfig:
    internal_token: str
    jwt_secret: str
    port: int = 8030
    host: str = "127.0.0.1"   # VOICE_HOST: the internal API must stay on localhost unless set
    slots: int = 3
    logs_dir: Path = Path("logs")
    log_customer_text: bool = True   # VOICE_LOG_CUSTOMER_TEXT: off keeps what was said out of every log and saves no audio
    save_audio: bool = True         # VOICE_SAVE_AUDIO: each call's sound beside its transcript in logs/conversations/
    log_retention_days: int = 14     # VOICE_LOG_RETENTION_DAYS: older call logs are removed; 0 = keep all
    heartbeat_s: float = 30
    drain_timeout_s: float = 300
    # Call features. Interruptions and speaker diarization are switched in the dashboard (agent_config).
    barge_in_ms: int = 400         # VOICE_BARGE_IN_MS: speech this long interrupts (a short "হুম" does not)
    fillers: bool = True           # VOICE_FILLERS: "one moment" clips while a tool runs
    llm_hedge_ms: int = 1300       # VOICE_LLM_HEDGE_MS: ask a stalled cloud LLM a second time; 0 = off
    phone_stt: tuple[str, ...] = DEFAULT_MODELS   # VOICE_PHONE_STT: the models that read phone numbers; off = none

    @property
    def conversations_dir(self) -> Path | None:
        """Where each conversation's readable copy goes; None when what was said must stay out of the files."""
        return self.logs_dir / "conversations" if self.log_customer_text else None

    @classmethod
    def load(cls) -> "VoiceConfig":
        settings = get_settings()
        env = os.environ
        return cls(
            internal_token=settings.internal_token,
            jwt_secret=settings.jwt_secret,
            port=int(env.get("VOICE_PORT", cls.port)),
            host=env.get("VOICE_HOST") or cls.host,
            slots=int(env.get("VOICE_SLOTS", cls.slots)),
            logs_dir=settings.logs_path,
            log_customer_text=_on(env.get("VOICE_LOG_CUSTOMER_TEXT")),
            save_audio=_on(env.get("VOICE_SAVE_AUDIO")),
            log_retention_days=int(env.get("VOICE_LOG_RETENTION_DAYS") or cls.log_retention_days),
            heartbeat_s=float(env.get("VOICE_HEARTBEAT_S", cls.heartbeat_s)),
            drain_timeout_s=float(env.get("VOICE_DRAIN_TIMEOUT_S", cls.drain_timeout_s)),
            barge_in_ms=int(env.get("VOICE_BARGE_IN_MS") or cls.barge_in_ms),
            fillers=_on(env.get("VOICE_FILLERS")),
            llm_hedge_ms=int(env.get("VOICE_LLM_HEDGE_MS") or cls.llm_hedge_ms),
            phone_stt=_models(env.get("VOICE_PHONE_STT")),
        )
