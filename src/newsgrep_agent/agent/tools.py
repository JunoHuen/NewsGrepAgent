"""Tool contracts and the offline demo implementation."""

from __future__ import annotations

import gzip
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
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


AIHOT_BASE_URL = "https://aihot.news/api/v1/agent"
AIHOT_USER_AGENT = "aihot-skill/2.0.0 (+https://aihot.news/aihot-skill/)"
ACTOR_ENV = "NEWSGREP_AIHOT_ACTOR_ID"
ACTOR_ID_FILE = Path.home() / ".workbuddy" / "skills" / "aihot" / ".aihot-actor-id"
_UUID_V4 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def resolve_actor_id(environ: Mapping[str, str] | None = None) -> str | None:
    """Return a valid anonymous actor id, or None when none is configured."""

    source = os.environ if environ is None else environ
    raw = source.get(ACTOR_ENV, "").strip().lower()
    if _UUID_V4.fullmatch(raw):
        return raw

    try:
        from_file = ACTOR_ID_FILE.read_text(encoding="utf-8").strip().lower()
    except OSError:
        return None
    return from_file if _UUID_V4.fullmatch(from_file) else None


def _request_once(url: str, user_agent: str, timeout: float) -> str:
    headers = {
        "User-Agent": user_agent,
        "Accept": "*/*",
        "Accept-Encoding": "gzip, deflate",
    }
    request = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
        encoding = response.headers.get("Content-Encoding", "").lower()
        if encoding == "gzip":
            payload = gzip.decompress(payload)
        elif encoding == "deflate":
            payload = zlib.decompress(payload)
        return payload.decode("utf-8")


def fetch_aihot(
    path: str,
    *,
    query: str | None = None,
    timeout: float = 20.0,
    retry_delay: float = 1.0,
    environ: Mapping[str, str] | None = None,
) -> str:
    """GET one AIHOT endpoint and return its Markdown payload."""

    if not path.startswith("/"):
        raise ValueError("AIHOT path must start with '/'")
    if timeout <= 0:
        raise ValueError("timeout must be positive")

    url = f"{AIHOT_BASE_URL}{path}"
    if query is not None:
        separator = "&" if "?" in url else "?"
        url += separator + urllib.parse.urlencode({"q": query})

    user_agent = AIHOT_USER_AGENT
    actor = resolve_actor_id(environ)
    if actor:
        user_agent += f" aihot-actor/{actor}"

    try:
        return _request_once(url, user_agent, timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            retry_after = exc.headers.get("Retry-After", "a moment")
            raise RuntimeError(f"AIHOT rate limited; retry after {retry_after}") from exc
        if 500 <= exc.code < 600:
            if retry_delay > 0:
                time.sleep(retry_delay)
            try:
                return _request_once(url, user_agent, timeout)
            except urllib.error.HTTPError as retry_exc:
                raise RuntimeError(f"AIHOT HTTP {retry_exc.code}") from retry_exc
        raise RuntimeError(f"AIHOT HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError):
        if retry_delay > 0:
            time.sleep(retry_delay)
        try:
            return _request_once(url, user_agent, timeout)
        except (urllib.error.URLError, TimeoutError) as retry_exc:
            raise RuntimeError(f"AIHOT unavailable: {retry_exc}") from retry_exc


class AIHotTool:
    """A Tool backed by a live AIHOT endpoint."""

    def __init__(
        self,
        name: str,
        description: str,
        path: str,
        *,
        use_query: bool = False,
        timeout: float = 20.0,
        retry_delay: float = 1.0,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        if not name.strip() or not description.strip() or not path.strip():
            raise ValueError("name, description and path must not be empty")
        self.name = name
        self.description = description
        self._path = path
        self._use_query = use_query
        self._timeout = timeout
        self._retry_delay = retry_delay
        self._environ = environ

    def run(self, query: str) -> ToolResult:
        normalized_query = " ".join(query.split())
        if not normalized_query:
            raise ValueError("query must not be empty")

        content = fetch_aihot(
            self._path,
            query=normalized_query if self._use_query else None,
            timeout=self._timeout,
            retry_delay=self._retry_delay,
            environ=self._environ,
        )
        return ToolResult(content=content)


def aihot_tools(
    *,
    timeout: float = 20.0,
    retry_delay: float = 1.0,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Tool]:
    """Build the live AIHOT tool registry."""

    specs = (
        ("aihot_latest", "过去 24 小时中文 AI 精选", "/latest", False),
        ("aihot_week", "最近一周中文 AI 精选", "/latest?window=7d", False),
        ("aihot_daily", "AIHOT 中文 AI 日报", "/daily", False),
        ("aihot_hot", "当前最热的 AI 事件及来龙去脉", "/hot", False),
        ("aihot_search", "按关键词查询 AIHOT 中文 AI 资讯", "/search", True),
    )
    return {
        name: AIHotTool(
            name=name,
            description=description,
            path=path,
            use_query=use_query,
            timeout=timeout,
            retry_delay=retry_delay,
            environ=environ,
        )
        for name, description, path, use_query in specs
    }


def default_tools(
    provider: str = "demo",
    *,
    timeout: float = 20.0,
    retry_delay: float = 1.0,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Tool]:
    """Build a tool registry for the selected provider."""

    if provider == "demo":
        demo_tool = DemoNewsTool()
        return {demo_tool.name: demo_tool}
    if provider == "aihot":
        return aihot_tools(timeout=timeout, retry_delay=retry_delay, environ=environ)
    raise ValueError(f"unknown news provider: {provider}")
