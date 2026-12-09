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

LLM_MODE_ENV = "NEWSGREP_LLM_MODE"
LLM_KEY_ENV = "NEWSGREP_LLM_API_KEY"
OPENAI_KEY_ENV = "OPENAI_API_KEY"
LLM_BASE_URL_ENV = "NEWSGREP_LLM_BASE_URL"
LLM_MODEL_ENV = "NEWSGREP_LLM_MODEL"
LLM_TIMEOUT_ENV = "NEWSGREP_LLM_TIMEOUT"
LLM_MAX_ITEMS_ENV = "NEWSGREP_LLM_MAX_ITEMS"
VALID_LLM_MODES = ("auto", "on", "off")
DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_LLM_TIMEOUT = 30.0
DEFAULT_LLM_MAX_ITEMS = 8


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated process settings."""

    max_steps: int = DEFAULT_MAX_STEPS
    news_provider: str = "aihot"
    aihot_timeout: float = 20.0
    aihot_actor_id: str | None = None
    llm_mode: str = "auto"
    llm_api_key: str | None = None
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_model: str = DEFAULT_LLM_MODEL
    llm_timeout: float = DEFAULT_LLM_TIMEOUT
    llm_max_items: int = DEFAULT_LLM_MAX_ITEMS

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        source = os.environ if environ is None else environ

        max_steps = cls._parse_max_steps(source)
        provider = cls._parse_provider(source)
        timeout = cls._parse_timeout(source, TIMEOUT_ENV, 20.0)
        actor = cls._parse_actor(source)
        llm_mode = cls._parse_llm_mode(source)
        llm_api_key = cls._parse_llm_api_key(source)
        llm_base_url = cls._parse_llm_base_url(source)
        llm_model = cls._parse_llm_model(source)
        llm_timeout = cls._parse_timeout(source, LLM_TIMEOUT_ENV, DEFAULT_LLM_TIMEOUT)
        llm_max_items = cls._parse_llm_max_items(source)

        if llm_mode == "on" and not llm_api_key:
            raise ValueError(f"{LLM_KEY_ENV} is required when {LLM_MODE_ENV}=on")

        return cls(
            max_steps=max_steps,
            news_provider=provider,
            aihot_timeout=timeout,
            aihot_actor_id=actor,
            llm_mode=llm_mode,
            llm_api_key=llm_api_key,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_timeout=llm_timeout,
            llm_max_items=llm_max_items,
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

    @staticmethod
    def _parse_llm_mode(source: Mapping[str, str]) -> str:
        raw = source.get(LLM_MODE_ENV, "").strip().lower()
        if not raw:
            return "auto"
        if raw not in VALID_LLM_MODES:
            choices = ", ".join(VALID_LLM_MODES)
            raise ValueError(f"{LLM_MODE_ENV} must be one of: {choices}")
        return raw

    @staticmethod
    def _parse_llm_api_key(source: Mapping[str, str]) -> str | None:
        configured = source.get(LLM_KEY_ENV, "").strip()
        fallback = source.get(OPENAI_KEY_ENV, "").strip()
        return configured or fallback or None

    @staticmethod
    def _parse_llm_base_url(source: Mapping[str, str]) -> str:
        raw = source.get(LLM_BASE_URL_ENV, "").strip() or DEFAULT_LLM_BASE_URL
        if not raw.startswith(("http://", "https://")):
            raise ValueError(f"{LLM_BASE_URL_ENV} must start with http:// or https://")
        return raw.rstrip("/")

    @staticmethod
    def _parse_llm_model(source: Mapping[str, str]) -> str:
        raw = source.get(LLM_MODEL_ENV, "").strip() or DEFAULT_LLM_MODEL
        if not raw:
            raise ValueError(f"{LLM_MODEL_ENV} must not be empty")
        return raw

    @staticmethod
    def _parse_llm_max_items(source: Mapping[str, str]) -> int:
        raw = source.get(LLM_MAX_ITEMS_ENV)
        if raw is None or not raw.strip():
            return DEFAULT_LLM_MAX_ITEMS

        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"{LLM_MAX_ITEMS_ENV} must be an integer") from exc
        if value < 1 or value > 30:
            raise ValueError(f"{LLM_MAX_ITEMS_ENV} must be between 1 and 30")
        return value
