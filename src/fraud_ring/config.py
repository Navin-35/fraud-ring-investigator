"""Configuration loader combining YAML settings and environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PathsConfig(BaseModel):
    """Filesystem directories used across pipeline stages."""

    raw_data: Path = Path("data/raw")
    processed_data: Path = Path("data/processed")
    synthetic_rings: Path = Path("data/synthetic_rings")
    models: Path = Path("models")
    results: Path = Path("results")
    knowledge_base: Path = Path("knowledge_base")
    figures: Path = Path("docs/figures")


class SplitConfig(BaseModel):
    """Chronological train, validation, and test split proportions."""

    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_sum_is_one(self) -> SplitConfig:
        """Ensure split ratios sum to 1.0 within floating-point tolerance."""
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self


class CascadeConfig(BaseModel):
    """Operating-point thresholds and traffic routing budgets."""

    target_fpr: float = Field(default=0.01, gt=0.0, lt=1.0)
    tier2_fraction: float = Field(default=0.05, gt=0.0, le=1.0)
    tier3_fraction: float = Field(default=0.01, gt=0.0, le=1.0)


class GraphConfig(BaseModel):
    """Graph construction parameters."""

    hub_cap_percentile: float = Field(default=99.5, gt=0.0, le=100.0)


class LoggingConfig(BaseModel):
    """Logging defaults."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


class EnvSettings(BaseSettings):
    """Environment-backed secrets and deployment endpoints loaded from .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    kaggle_api_token: SecretStr | None = None
    llm_provider: Literal["gemini", "ollama", "fake"] = "fake"
    google_api_key: SecretStr | None = None
    ollama_model: str = ""
    langsmith_api_key: SecretStr | None = None
    database_url: SecretStr | None = None
    redis_url: SecretStr | None = None
    qdrant_url: str = ""
    api_key: SecretStr | None = None
    log_level: str | None = None


class AppConfig(BaseModel):
    """Top-level application configuration combining YAML parameters and env secrets."""

    seed: int = Field(default=42, ge=0)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    cascade: CascadeConfig = Field(default_factory=CascadeConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    env: EnvSettings = Field(default_factory=EnvSettings)

    def to_safe_dict(self) -> dict[str, Any]:
        """Return YAML-safe configuration values without any secret environment fields."""
        data = self.model_dump(exclude={"env"}, mode="json")
        return dict(data)


def _load_env_settings(env_file: Path | str | None) -> EnvSettings:
    """Instantiate EnvSettings using a caller-specified env_file path."""

    class _ScopedEnvSettings(EnvSettings):
        model_config = SettingsConfigDict(
            env_file=env_file,
            env_file_encoding="utf-8",
            extra="ignore",
        )

    return _ScopedEnvSettings()


def load_config(
    config_path: Path | str = Path("configs/default.yaml"),
    env_file: Path | str | None = Path(".env"),
) -> AppConfig:
    """Load YAML configuration and overlay environment settings.

    Args:
        config_path: Path to the YAML configuration file.
        env_file: Optional path to a .env file; pass None to skip reading a file.

    Returns:
        Validated ``AppConfig`` instance.
    """
    yaml_path = Path(config_path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Config file not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as handle:
        raw_yaml: Any = yaml.safe_load(handle) or {}

    if not isinstance(raw_yaml, dict):
        raise ValueError(f"Config file must contain a mapping at top level: {yaml_path}")

    env_settings = _load_env_settings(env_file)
    return AppConfig(**raw_yaml, env=env_settings)
