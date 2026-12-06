"""Application settings loaded from environment variables, .env, and settings.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    JsonConfigSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


class Settings(BaseSettings):
    """Runtime configuration for SentinelAI-X v2.

    Precedence (highest to lowest): init kwargs -> env vars -> .env -> settings.json -> defaults.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Read-only artifact directory; never copy or mutate files inside it.
    MODEL_DIR: Path = Path("ids_production_model (1)")

    # Hybrid cascade thresholds:
    # SUP_CONF == 0.0 reproduces ids_predict.py exactly (any non-benign RF class -> KNOWN_ATTACK).
    # SUP_CONF > 0.0 routes non-benign RF predictions with confidence < SUP_CONF to the Autoencoder.
    SUP_CONF: float = Field(default=0.0, ge=0.0, le=1.0)
    RF_LOW_CONF_FLAG: float = Field(default=0.5, ge=0.0, le=1.0)

    # Optional SHA-256 pinning map {filename: expected_hex_digest} from settings.json.
    PINNED_SHA256: dict[str, str] = Field(default_factory=dict)

    # Inference & API controls.
    CHUNK_SIZE: int = Field(default=50_000, ge=1)
    AE_BATCH_SIZE: int = Field(default=4096, ge=1)
    MAX_UPLOAD_BYTES: int = Field(default=50 * 1024 * 1024, ge=1024)
    SSE_BATCH_SIZE: int = Field(default=25, ge=1)
    SSE_DELAY_SECONDS: float = Field(default=0.05, ge=0.0)
    API_TOP_ALERTS: int = Field(default=50, ge=1)

    # Database, explainability, and reporting settings.
    DB_URL: str = "sqlite:///./sentinelai.db"
    TOPK_SHAP: int = Field(default=5, ge=1, le=50)
    TOPK_EXPLAIN_FLOWS: int = Field(default=20, ge=1)
    SHAP_TIMEOUT_SECONDS: float = Field(default=10.0, gt=0.0)
    # Applied to 0-100 risk_score: 25 reports all KNOWN_ATTACK (60-100) and SUSPICIOUS_ANOMALY (30-59)
    # while excluding BENIGN (0-20).
    REPORT_THRESHOLD: float = Field(default=25.0, ge=0.0, le=100.0)

    # Agent, RAG, and checkpoint settings.
    CHECKPOINT_DB_PATH: Path | None = None
    MAX_TOOL_CALLS_PER_INCIDENT: int = Field(default=6, ge=1, le=50)
    IP_REPUTATION_LIVE_API: bool = False
    IP_REPUTATION_API_KEY: SecretStr | None = None

    # LLM settings for downstream SOC explanation agents (never used in per-flow scoring).
    LLM_PROVIDER: str = "openai"
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_BASE_URL: str | None = None
    LLM_API_KEY: SecretStr | None = None
    LLM_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0.0)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Include settings.json when present in the current working directory."""
        sources: list[PydanticBaseSettingsSource] = [
            init_settings,
            env_settings,
            dotenv_settings,
        ]
        settings_json = Path("settings.json")
        if settings_json.is_file():
            sources.append(JsonConfigSettingsSource(settings_cls, json_file=settings_json))
        sources.append(file_secret_settings)
        return tuple(sources)


def load_settings(settings_json_path: Path | str | None = None, **overrides: Any) -> Settings:
    """Load Settings, optionally reading overrides from an explicit settings.json path."""
    if settings_json_path is None:
        return Settings(**overrides)

    path = Path(settings_json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Settings file not found: {path}")

    # Load explicit JSON file as base defaults so init overrides and env vars still apply cleanly.
    import json

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    merged = {**raw_data, **overrides}
    return Settings(**merged)
