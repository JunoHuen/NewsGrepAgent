"""Tests for the live AIHOT news provider."""

from __future__ import annotations

from pathlib import Path

import pytest

from newsgrep_agent.agent import tools as tools_module
from newsgrep_agent.agent.core import AIHotAgent, FinalAnswer, Observation
from newsgrep_agent.agent.tools import ACTOR_ENV, AIHotTool, ToolResult, default_tools
from newsgrep_agent.cli import main
from newsgrep_agent.config import PROVIDER_ENV, Settings

VALID_ACTOR = "123e4567-e89b-42d3-a456-426614174000"


class FakeFetch:
    def __init__(self, content: str = "# AIHOT 精选\n- 条目") -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    def __call__(
        self,
        path: str,
        *,
        query: str | None = None,
        timeout: float = 20.0,
        retry_delay: float = 1.0,
        environ: object = None,
    ) -> str:
        self.calls.append({"path": path, "query": query, "timeout": timeout})
        return self.content


def test_aihot_search_tool_encodes_query(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeFetch()
    monkeypatch.setattr(tools_module, "fetch_aihot", fake)

    tool = AIHotTool("aihot_search", "search", "/search", use_query=True)
    result = tool.run("  OpenAI   发布  ")

    assert isinstance(result, ToolResult)
    assert result.content == fake.content
    assert fake.calls == [{"path": "/search", "query": "OpenAI 发布", "timeout": 20.0}]


def test_aihot_latest_tool_ignores_query(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeFetch()
    monkeypatch.setattr(tools_module, "fetch_aihot", fake)

    AIHotTool("aihot_latest", "latest", "/latest").run("过去 24 小时精选")

    assert fake.calls[0]["query"] is None


def test_resolve_actor_id_prefers_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools_module, "ACTOR_ID_FILE", Path("/nonexistent/newsgrep-actor-id"))
    assert tools_module.resolve_actor_id({ACTOR_ENV: VALID_ACTOR.upper()}) == VALID_ACTOR
    assert tools_module.resolve_actor_id({ACTOR_ENV: "not-a-uuid"}) is None


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("给我一份 AI 日报", "aihot_daily"),
        ("现在最热的事件", "aihot_hot"),
        ("最近一周有什么动态", "aihot_week"),
        ("过去 24 小时的中文 AI 精选", "aihot_latest"),
        ("MiniMax Code 是什么", "aihot_search"),
    ],
)
def test_aihot_agent_selects_tool(task: str, expected: str) -> None:
    assert AIHotAgent.select_tool(task) == expected


def test_aihot_agent_reports_failed_lookup() -> None:
    agent = AIHotAgent()
    failed = Observation(tool_name="aihot_latest", content="AIHOT HTTP 500", ok=False)

    action = agent.next_action("过去 24 小时精选", (failed,))

    assert isinstance(action, FinalAnswer)
    assert action.content == "AIHOT news lookup failed: AIHOT HTTP 500"


def test_cli_uses_aihot_provider(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeFetch()
    monkeypatch.setattr(tools_module, "fetch_aihot", fake)
    monkeypatch.delenv(PROVIDER_ENV, raising=False)

    exit_code = main(["--provider", "aihot", "过去 24 小时精选"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "AIHOT 精选" in captured.out
    assert fake.calls[0]["path"] == "/latest"


def test_settings_defaults_and_validation() -> None:
    settings = Settings.from_env({})
    assert settings.news_provider == "aihot"
    assert settings.max_steps == 4

    with pytest.raises(ValueError, match="NEWSGREP_NEWS_PROVIDER"):
        Settings.from_env({PROVIDER_ENV: "bogus"})


def test_default_tools_registries() -> None:
    assert set(default_tools("demo")) == {"demo_news_search"}
    assert set(default_tools("aihot")) == {
        "aihot_latest",
        "aihot_week",
        "aihot_daily",
        "aihot_hot",
        "aihot_search",
    }
    with pytest.raises(ValueError, match="unknown news provider"):
        default_tools("bogus")
