"""Smoke tests for the minimal agent and harness."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from newsgrep_agent.agent.core import AgentAction, FinalAnswer, Observation, ToolCall
from newsgrep_agent.agent.tools import ToolResult
from newsgrep_agent.cli import main
from newsgrep_agent.harness.runner import AgentRunner
from newsgrep_agent.harness.tool_executor import ToolExecutor


class EchoTool:
    name = "echo"
    description = "Echo the input."

    def run(self, query: str) -> ToolResult:
        return ToolResult(content=f"found: {query}")


class ToolThenAnswerAgent:
    system_prompt = "test"

    def next_action(self, task: str, observations: Sequence[Observation]) -> AgentAction:
        if not observations:
            return ToolCall(name="echo", arguments=task)
        return FinalAnswer(content=observations[0].content)


def test_runner_executes_tool_and_returns_answer() -> None:
    runner = AgentRunner(
        agent=ToolThenAnswerAgent(),
        tool_executor=ToolExecutor({"echo": EchoTool()}),
        max_steps=2,
    )

    result = runner.run("agent harness")

    assert result.answer == "found: agent harness"
    assert result.steps == 2
    assert result.observations[0].ok is True


def test_tool_executor_reports_unregistered_tool() -> None:
    observation = ToolExecutor({}).execute(ToolCall(name="missing", arguments="query"))

    assert observation.ok is False
    assert "not registered" in observation.content


def test_cli_runs_offline_demo(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NEWSGREP_MAX_STEPS", raising=False)

    exit_code = main(["--provider", "demo", "artificial intelligence regulation"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Tool observations:" in captured.out
    assert "Offline demo result" in captured.out
