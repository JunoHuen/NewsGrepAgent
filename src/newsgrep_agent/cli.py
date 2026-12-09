"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from newsgrep_agent.agent.core import AIHotAgent, NewsGrepAgent
from newsgrep_agent.agent.tools import default_tools
from newsgrep_agent.config import ACTOR_ENV, Settings
from newsgrep_agent.harness.runner import AgentRunner, MaxStepsExceededError
from newsgrep_agent.harness.tool_executor import ToolExecutor
from newsgrep_agent.summary import summarizer_from_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="newsgrep-agent",
        description="Run the NewsGrepAgent scaffold.",
    )
    parser.add_argument("query", nargs="+", help="News research task to run")
    parser.add_argument(
        "--provider",
        choices=("demo", "aihot"),
        default=None,
        help="News provider (default: NEWSGREP_NEWS_PROVIDER or aihot)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    task = " ".join(args.query).strip()

    try:
        settings = Settings.from_env()
        provider = args.provider or settings.news_provider
        summarizer = summarizer_from_settings(settings)

        if provider == "aihot":
            if summarizer is None and settings.llm_mode == "auto":
                print(
                    "warning: NEWSGREP_LLM_API_KEY not set; showing raw AIHOT output",
                    file=sys.stderr,
                )
            actor_environ = (
                {ACTOR_ENV: settings.aihot_actor_id} if settings.aihot_actor_id else None
            )
            agent: AIHotAgent | NewsGrepAgent = AIHotAgent(summarizer=summarizer)
            tools = default_tools(
                "aihot",
                timeout=settings.aihot_timeout,
                environ=actor_environ,
            )
        else:
            agent = NewsGrepAgent()
            tools = default_tools("demo")

        runner = AgentRunner(
            agent=agent,
            tool_executor=ToolExecutor(tools),
            max_steps=settings.max_steps,
        )
        result = runner.run(task)
    except (MaxStepsExceededError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(result.answer)
    return 0
