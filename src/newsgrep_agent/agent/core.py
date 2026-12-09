"""Agent decisions and the minimal news agent implementation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeAlias

from newsgrep_agent.agent.prompts import SYSTEM_PROMPT, build_answer
from newsgrep_agent.summary import Summarizer, SummaryError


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


class AIHotAgent:
    """Offline-decision agent that picks an AIHOT tool from the task."""

    system_prompt = SYSTEM_PROMPT

    _TOOL_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
        (("日报", "daily"), "aihot_daily"),
        (("热点", "最热", "hot"), "aihot_hot"),
        (("一周", "7天", "7d", "week"), "aihot_week"),
        (("24小时", "最新", "精选", "latest"), "aihot_latest"),
    )

    def __init__(self, summarizer: Summarizer | None = None) -> None:
        self._summarizer = summarizer

    @classmethod
    def select_tool(cls, task: str) -> str:
        """Map a natural-language task to one of the AIHOT tool names."""

        normalized = task.strip().lower()
        for keywords, tool_name in cls._TOOL_HINTS:
            if any(keyword in normalized for keyword in keywords):
                return tool_name
        return "aihot_search"

    def next_action(self, task: str, observations: Sequence[Observation]) -> AgentAction:
        if not task.strip():
            raise ValueError("task must not be empty")

        if not observations:
            return ToolCall(name=self.select_tool(task), arguments=task)

        successful = tuple(observation for observation in observations if observation.ok)
        if not successful:
            detail = observations[-1].content.strip() or "unknown error"
            return FinalAnswer(f"AIHOT news lookup failed: {detail}")

        if self._summarizer is None:
            return FinalAnswer(build_answer(task, successful))

        try:
            return FinalAnswer(self._summarizer(task, successful[0].content))
        except SummaryError as exc:
            fallback = build_answer(task, successful)
            return FinalAnswer(f"> LLM 摘要不可用：{exc}\n\n以下为 AIHOT 原文：\n\n{fallback}")
