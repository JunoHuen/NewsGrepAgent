"""Runtime configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_MAX_STEPS = 4
MAX_STEPS_ENV = "NEWSGREP_MAX_STEPS"


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated process settings."""

    max_steps: int = DEFAULT_MAX_STEPS

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        source = os.environ if environ is None else environ
        raw_max_steps = source.get(MAX_STEPS_ENV)

        if raw_max_steps is None or not raw_max_steps.strip():
            return cls()

        try:
            max_steps = int(raw_max_steps)
        except ValueError as exc:
            raise ValueError(f"{MAX_STEPS_ENV} must be an integer") from exc

        if max_steps < 1:
            raise ValueError(f"{MAX_STEPS_ENV} must be at least 1")

        return cls(max_steps=max_steps)
