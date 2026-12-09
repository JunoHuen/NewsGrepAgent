"""Runtime configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_MAX_STEPS = 4
MAX_STEPS_ENV = "NEWSGREP_MAX_STEPS"
PROVIDER_ENV = "NEWSGREP_NEWS_PROVIDER"
TIMEOUT_ENV = "NEWSGREP_AIHOT_TIMEOUT"
ACTOR_ENV = "NEWSGREP_AIHOT_ACTOR_ID"
VALID_PROVIDERS = ("demo", "aihot")


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated process settings."""

    max_steps: int = DEFAULT_MAX_STEPS
    news_provider: str = "aihot"
    aihot_timeout: float = 20.0
    aihot_actor_id: str | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        source = os.environ if environ is None else environ

        return cls(
            max_steps=cls._parse_max_steps(source),
            news_provider=cls._parse_provider(source),
            aihot_timeout=cls._parse_timeout(source, TIMEOUT_ENV, 20.0),
            aihot_actor_id=cls._parse_actor(source),
        )

    @staticmethod
    def _parse_max_steps(source: Mapping[str, str]) -> int:
        raw = source.get(MAX_STEPS_ENV)
        if raw is None or not raw.strip():
            return DEFAULT_MAX_STEPS

        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"{MAX_STEPS_ENV} must be an integer") from exc
        if value < 1:
            raise ValueError(f"{MAX_STEPS_ENV} must be at least 1")
        return value

    @staticmethod
    def _parse_provider(source: Mapping[str, str]) -> str:
        raw = source.get(PROVIDER_ENV)
        value = raw.strip().lower() if raw else ""
        if not value:
            return "aihot"
        if value not in VALID_PROVIDERS:
            choices = ", ".join(VALID_PROVIDERS)
            raise ValueError(f"{PROVIDER_ENV} must be one of: {choices}")
        return value

    @staticmethod
    def _parse_timeout(
        source: Mapping[str, str],
        env_name: str,
        default: float,
    ) -> float:
        raw = source.get(env_name)
        if raw is None or not raw.strip():
            return default

        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"{env_name} must be a number") from exc
        if value <= 0:
            raise ValueError(f"{env_name} must be positive")
        return value

    @staticmethod
    def _parse_actor(source: Mapping[str, str]) -> str | None:
        raw = source.get(ACTOR_ENV)
        if raw is None or not raw.strip():
            return None
        return raw.strip()
