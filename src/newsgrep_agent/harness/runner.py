"""Bounded agent execution loop."""

from __future__ import annotations

from dataclasses import dataclass

from newsgrep_agent.agent.core import Agent, FinalAnswer, Observation, ToolCall
from newsgrep_agent.harness.tool_executor import ToolExecutor


@dataclass(frozen=True, slots=True)
class RunResult:
    """Terminal output and execution trace for one run."""

    answer: str
    steps: int
    observations: tuple[Observation, ...]


class MaxStepsExceededError(RuntimeError):
    """Raised when the agent does not finish within its decision budget."""


class AgentRunner:
    """Execute an agent until it returns an answer or exhausts its step budget."""

    def __init__(self, agent: Agent, tool_executor: ToolExecutor, max_steps: int = 4) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self._agent = agent
        self._tool_executor = tool_executor
        self._max_steps = max_steps

    def run(self, task: str) -> RunResult:
        normalized_task = task.strip()
        if not normalized_task:
            raise ValueError("task must not be empty")

        observations: list[Observation] = []
        for step in range(1, self._max_steps + 1):
            action = self._agent.next_action(normalized_task, tuple(observations))
            if isinstance(action, FinalAnswer):
                return RunResult(
                    answer=action.content,
                    steps=step,
                    observations=tuple(observations),
                )
            if not isinstance(action, ToolCall):
                raise TypeError(f"unsupported agent action: {type(action).__name__}")

            observations.append(self._tool_executor.execute(action))

        raise MaxStepsExceededError(
            f"agent exceeded max_steps={self._max_steps} without a final answer"
        )
