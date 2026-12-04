"""Prompt text and deterministic response rendering."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from newsgrep_agent.agent.core import Observation

SYSTEM_PROMPT = """You are NewsGrepAgent, a focused news research agent.
Use available tools to gather evidence, distinguish source facts from analysis,
and return a concise answer with clear uncertainty.
"""


def build_answer(task: str, observations: Sequence[Observation]) -> str:
    """Render a deterministic final answer for the offline scaffold."""

    lines = [f"Task: {task}", "Tool observations:"]
    for observation in observations:
        status = "ok" if observation.ok else "error"
        lines.append(f"- {observation.tool_name} ({status}): {observation.content}")
    return "\n".join(lines)
