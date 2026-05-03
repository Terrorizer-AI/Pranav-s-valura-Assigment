"""Application configuration loaded from environment variables.

Single source of truth — no module imports os.environ directly except this one.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _bool(env_value: str | None, default: bool = False) -> bool:
    if env_value is None:
        return default
    return env_value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    openai_api_key: str | None = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY"))
    openai_model: str = field(default_factory=lambda: os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    app_env: str = field(default_factory=lambda: os.environ.get("APP_ENV", "development"))

    # Pipeline timeouts (seconds). Defended in README.
    pipeline_total_timeout_s: float = 12.0
    classifier_timeout_s: float = 4.0
    agent_timeout_s: float = 8.0

    # Heuristic confidence threshold. Above this, skip the LLM call.
    heuristic_confidence_threshold: float = 0.85

    # Market data cache TTL.
    market_data_ttl_s: int = 60 * 15  # 15 minutes

    @property
    def llm_available(self) -> bool:
        """LLM is reachable if we have an API key. Tests run without one."""
        return bool(self.openai_api_key) and self.app_env != "test"


_SETTINGS: Settings | None = None


def get_settings() -> Settings:
    """Return cached settings. Tests can override by setting env then calling reload_settings()."""
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings()
    return _SETTINGS


def reload_settings() -> Settings:
    """Force a fresh read of environment variables. Useful in tests."""
    global _SETTINGS
    _SETTINGS = Settings()
    return _SETTINGS
