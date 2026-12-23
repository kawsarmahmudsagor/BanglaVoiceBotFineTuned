from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# .env lives at the repo root (one level above backend/), shared by the API,
# voice service, and scheduler processes regardless of which directory they're launched from.
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT_ENV = _BACKEND_ROOT.parent / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", _REPO_ROOT_ENV), extra="ignore")

    # Postgres
    database_url: str = "postgresql+psycopg://realestate:realestate@localhost:5432/realestate"

    # OpenRouter (OpenAI-compatible API)
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # Reasoning effort sent to OpenRouter models (its unified `reasoning.effort`).
    # A voice agent has no use for long hidden reasoning: every reasoning token
    # delays the first spoken word. The dashboard can override it per agent.
    llm_reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] = "minimal"

    # Admin / auth
    admin_username: str = "ceo"
    admin_password_hash: str = ""
    jwt_secret: str = "dev-secret-change-me"
    jwt_expire_minutes: int = 480
    # Fernet key that encrypts secrets saved from the dashboard (the agent's LLM
    # API key). Unset -> saving a key is refused; there's no insecure fallback.
    settings_encryption_key: str = ""

    # Agency identity
    agency_name: str = "Horizon Realty"
    # Mock contact details: the agent points customers here for anything it
    # can't answer. Dashboard-editable (agent_config). One unbroken digit run:
    # speech_numbers only reads a number as a phone number in that form.
    agency_phone: str = "01711234567"
    agency_address: str = "House 12, Road 7, Gulshan 1, Dhaka 1212"
    agent_display_name: str = "Anika"
    ceo_email: str = "ceo@example.com"
    # IANA zone the agent resolves spoken times in -- "tomorrow at 3pm" means
    # 3pm here, not UTC. Shown to the LLM as "now" and attached to any naive
    # datetime a tool receives.
    agency_timezone: str = "Asia/Dhaka"
    # Live viewings run from VIEWING_START_HOUR to VIEWING_END_HOUR (agency local
    # time, any day). A viewing must start within them; the end hour itself is
    # the last start time accepted (18 = 6 PM is fine, 6:15 PM isn't).
    viewing_start_hour: int = Field(8, ge=0, le=23)
    viewing_end_hour: int = Field(18, ge=1, le=24)

    # Outbound cold calls: how long a dispatched call may go unanswered before
    # the scheduler's sweep marks it "missed". The dashboard's incoming-call
    # screen rings for up to 60 s and then retries a busy line for up to ~64 s
    # more, so keep this well above 124 s or the sweep wins that race.
    coldcall_ring_timeout_s: float = 180.0

    # Knowledge base: Chroma server (chromadb/chroma, HTTP only -- the embedded
    # client must never be shared between processes) and where uploaded
    # documents are stored. Empty upload_dir = backend/storage/uploads.
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    upload_dir: str = ""

    # Where every service writes its logs (README, "Logs"); a relative path is taken from realestate-agent/.
    voice_logs_dir: str = "logs"

    # Voice service: its /internal/* API (localhost only) and the shared token the backend
    # sends in X-Internal-Token.
    voice_internal_url: str = "http://127.0.0.1:8030"
    internal_token: str = ""

    # CORS
    backend_cors_origins: str = "http://localhost:3000"

    @property
    def logs_path(self) -> Path:
        return _BACKEND_ROOT.parent / (self.voice_logs_dir or "logs")

    @property
    def conversations_path(self) -> Path:
        """Readable copies of the conversations, written by the voice service."""
        return self.logs_path / "conversations"

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_dir) if self.upload_dir else _BACKEND_ROOT / "storage" / "uploads"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.backend_cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
