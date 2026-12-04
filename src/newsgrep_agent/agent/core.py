"""Agent decisions and the minimal news agent implementation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeAlias

from newsgrep_agent.agent.prompts import SYSTEM_PROMPT, build_answer


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A request from the agent to execute a named tool."""

    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class Observation:
    """The harness-owned result of a tool execution."""

    tool_name: str
    content: str
    ok: bool


@dataclass(frozen=True, slots=True)
class FinalAnswer:
    """A terminal agent response."""

    content: str


AgentAction: TypeAlias = ToolCall | FinalAnswer


class Agent(Protocol):
    """Decision interface used by the harness."""

    system_prompt: str

    def next_action(self, task: str, observations: Sequence[Observation]) -> AgentAction:
        """Choose the next tool call or return a final answer."""
        ...


class NewsGrepAgent:
    """Offline agent that gathers one tool result before answering."""

    system_prompt = SYSTEM_PROMPT

    def __init__(self, tool_name: str = "demo_news_search") -> None:
        if not tool_name.strip():
            raise ValueError("tool_name must not be empty")
        self._tool_name = tool_name

    def next_action(self, task: str, observations: Sequence[Observation]) -> AgentAction:
        if not task.strip():
            raise ValueError("task must not be empty")

        if not observations:
            return ToolCall(name=self._tool_name, arguments=task)

        successful = tuple(observation for observation in observations if observation.ok)
        if not successful:
            return FinalAnswer("The requested search could not be completed.")

        return FinalAnswer(build_answer(task, successful))
