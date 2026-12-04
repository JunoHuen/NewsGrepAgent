"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from newsgrep_agent.agent.core import NewsGrepAgent
from newsgrep_agent.agent.tools import default_tools
from newsgrep_agent.config import Settings
from newsgrep_agent.harness.runner import AgentRunner, MaxStepsExceededError
from newsgrep_agent.harness.tool_executor import ToolExecutor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="newsgrep-agent",
        description="Run the NewsGrepAgent scaffold.",
    )
    parser.add_argument("query", nargs="+", help="News research task to run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    task = " ".join(args.query).strip()

    try:
        settings = Settings.from_env()
        runner = AgentRunner(
            agent=NewsGrepAgent(),
            tool_executor=ToolExecutor(default_tools()),
            max_steps=settings.max_steps,
        )
        result = runner.run(task)
    except (MaxStepsExceededError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(result.answer)
    return 0
