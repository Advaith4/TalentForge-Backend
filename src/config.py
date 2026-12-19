from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="allow")

    # --- App ---
    APP_NAME: str = "TalentForge AI"
    DEBUG: bool = False

    # --- AI Keys ---
    # Models are chosen in src/services/llm_router.py from one shared list. AI_MODELS overrides it
    # ("provider:model,provider:model"); MODEL_NAME and NVIDIA_NIM_MODEL are older settings, still tried last.
    AI_MODELS: str = ""
    TENANT_AI_MONTHLY_TOKEN_LIMIT: int = 0
    TENANT_AI_CREDENTIALS: dict[str, dict[Literal["groq", "nvidia_nim", "openai"], list[SecretStr]]] = Field(
        default_factory=dict,
    )
    GROQ_API_KEY: str = ""
    NVIDIA_NIM_API_KEY: str = ""
    NVIDIA_NIM_BASE_URL: str = "https://integrate.api.nvidia.com/v1"

    # --- Database ---
    DATABASE_URL: str = ""
    SUPABASE_URL: str = ""
    SUPABASE_ANON_KEY: str = ""
    SUPABASE_SERVICE_ROLE_KEY: str = ""
    PGSSLMODE: str = "require"
    DATABASE_CONNECT_TIMEOUT: int = 10
    AUTO_CREATE_DB_SCHEMA: bool = True
    DATABASE_SCHEMA_MODE: Literal["legacy", "migrated"] = "legacy"
    TENANT_ISOLATION_MODE: Literal["compatibility", "enforced"] = "compatibility"
    TENANT_SWITCHING_ENABLED: bool = False
    TENANT_DELETION_REQUESTS_ENABLED: bool = False
    REDIS_URL: str = ""
    DOCUMENT_STORAGE_ROOT: str = "data"

    # --- JWT ---
    SECRET_KEY: str = "change-me-in-production-min-32-chars!!"
    ALGORITHM: str = "HS256"
    JWT_KEY_ID: str = "current"
    JWT_PREVIOUS_KEYS: dict[str, str] = {}
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days
    AUTH_COOKIE_SECURE: bool = True
    AUTH_THROTTLE_ENABLED: bool = True

    # --- CORS ---
    ALLOWED_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]
    # --- DB pool tuning (override via env) ---
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 5
    DB_POOL_TIMEOUT: int = 15
    # Concurrent /api requests admitted at once; 0 derives it from the pool (size + overflow - 4 parallel reads).
    API_MAX_CONCURRENT_REQUESTS: int = 0
    # Connections idle longer than this are tested with a ping before reuse; busier ones are used straight away.
    DB_IDLE_PING_SECONDS: int = 60
    # Log every SQL statement. Separate from DEBUG because the log volume slows every request.
    SQL_ECHO: bool = False

    @field_validator("DEBUG", mode="before")
    @classmethod
    def parse_debug(cls, value):
        if isinstance(value, bool):
            return value
        if value is None:
            return False

        normalized = str(value).strip().lower()
        if normalized in {"1", "true", "yes", "on", "debug", "development", "dev"}:
            return True
        if normalized in {"0", "false", "no", "off", "release", "prod", "production"}:
            return False
        return False

    @model_validator(mode="after")
    def validate_production_secret(self):
        weak_values = {
            "",
            "change-me-in-production-min-32-chars!!",
            "replace-with-a-random-32-plus-character-secret",
        }
        explicit_test_secret = self.SECRET_KEY.startswith("test-secret-key-")
        if not self.DEBUG:
            if not explicit_test_secret and (self.SECRET_KEY in weak_values or len(self.SECRET_KEY.strip()) < 32):
                raise RuntimeError(
                    "SECRET_KEY must be set to a random 32+ character value for non-test deployments."
                )
        return self

settings = Settings()
