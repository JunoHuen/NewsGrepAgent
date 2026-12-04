"""Tool contracts and the offline demo implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Successful tool output."""

    content: str


class Tool(Protocol):
    """Interface for tools callable by the harness."""

    name: str
    description: str

    def run(self, query: str) -> ToolResult:
        """Execute the tool with a plain-text query."""
        ...


class DemoNewsTool:
    """Offline placeholder that makes the scaffold runnable."""

    name = "demo_news_search"
    description = "Returns an offline placeholder instead of live news."

    def run(self, query: str) -> ToolResult:
        normalized_query = " ".join(query.split())
        if not normalized_query:
            raise ValueError("query must not be empty")

        return ToolResult(
            content=(
                f"Offline demo result for '{normalized_query}'. "
                "No live news source is configured; replace DemoNewsTool "
                "with a production provider."
            )
        )


def default_tools() -> dict[str, Tool]:
    """Build the default tool registry."""

    demo_tool = DemoNewsTool()
    return {demo_tool.name: demo_tool}
