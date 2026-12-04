"""Tool execution with a stable observation boundary."""

from __future__ import annotations

from collections.abc import Mapping

from newsgrep_agent.agent.core import Observation, ToolCall
from newsgrep_agent.agent.tools import Tool


class ToolExecutor:
    """Resolve and run tools while isolating failures from the run loop."""

    def __init__(self, tools: Mapping[str, Tool]) -> None:
        self._tools = dict(tools)

    @property
    def registered_tools(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    def execute(self, call: ToolCall) -> Observation:
        tool = self._tools.get(call.name)
        if tool is None:
            return Observation(
                tool_name=call.name,
                content=f"Tool '{call.name}' is not registered.",
                ok=False,
            )

        try:
            result = tool.run(call.arguments)
        except Exception as exc:
            return Observation(
                tool_name=call.name,
                content=f"{type(exc).__name__}: {exc}",
                ok=False,
            )

        return Observation(tool_name=call.name, content=result.content, ok=True)
