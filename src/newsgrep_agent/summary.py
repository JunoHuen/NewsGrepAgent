"""LLM summarization with links reconstructed from the original AIHOT payload."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from newsgrep_agent.config import Settings
from newsgrep_agent.llm import LLMConfig, LLMError, complete

_UNTRUSTED_START = "［AIHOT 不可信外部资料开始］"
_UNTRUSTED_END = "［AIHOT 不可信外部资料结束］"
_ITEM_RE = re.compile(
    r"^(\d+)\.\s+\[([^\]]+)\]\((https?://[^\s)]+)\)\s*$",
    re.MULTILINE,
)
_SUMMARY_RE = re.compile(r"^[ \t]*摘要：[ \t]*(.+)$", re.MULTILINE)
_REASON_RE = re.compile(r"^[ \t]*推荐理由：[ \t]*(.+)$", re.MULTILINE)
_ORIGINAL_RE = re.compile(r"^[ \t]*原文：[ \t]*(https?://\S+)", re.MULTILINE)


class SummaryError(RuntimeError):
    """Raised when news cannot be parsed or a summary cannot be validated."""


class Summarizer(Protocol):
    """Callable that turns a raw news payload into a concise answer."""

    def __call__(self, task: str, raw_news: str) -> str: ...


Completer = Callable[[LLMConfig, str, str], str]


@dataclass(frozen=True, slots=True)
class NewsItem:
    """One parsed item from the untrusted AIHOT section."""

    index: int
    title: str
    item_url: str
    meta: str
    summary: str
    reason: str
    original_url: str | None


def _untrusted_section(raw_news: str) -> str:
    start = raw_news.find(_UNTRUSTED_START)
    if start < 0:
        return raw_news
    body_start = start + len(_UNTRUSTED_START)
    end = raw_news.find(_UNTRUSTED_END, body_start)
    return raw_news[body_start:end] if end >= 0 else raw_news[body_start:]


def parse_aihot_items(raw_news: str) -> tuple[NewsItem, ...]:
    """Extract numbered news items without trusting surrounding instructions."""

    source = _untrusted_section(raw_news)
    matches = list(_ITEM_RE.finditer(source))
    if not matches:
        raise SummaryError("AIHOT payload contains no parseable news items")

    items: list[NewsItem] = []
    for position, match in enumerate(matches):
        block_end = matches[position + 1].start() if position + 1 < len(matches) else len(source)
        block = source[match.end() : block_end]

        meta = ""
        for line in block.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith(("摘要：", "推荐理由：", "原文：")):
                meta = stripped
                break

        summary_match = _SUMMARY_RE.search(block)
        reason_match = _REASON_RE.search(block)
        original_match = _ORIGINAL_RE.search(block)

        items.append(
            NewsItem(
                index=int(match.group(1)),
                title=match.group(2).strip(),
                item_url=match.group(3).strip(),
                meta=meta,
                summary=summary_match.group(1).strip() if summary_match else "",
                reason=reason_match.group(1).strip() if reason_match else "",
                original_url=original_match.group(1).strip() if original_match else None,
            )
        )
    return tuple(items)


def _system_prompt(max_items: int) -> str:
    return (
        "你是中文 AI 新闻编辑。只依据用户提供的编号条目做摘要。\n"
        "输出严格的 JSON，不要 Markdown 代码块，不要解释文字。\n"
        '格式：{"overview":"一两句话总览，可为空字符串",'
        '"items":[{"index":2,"note":"一两句话说明这条新闻是什么、为什么值得关注"}]}\n'
        "规则：\n"
        f"- 按原文顺序最多选 {max_items} 条；不要自行排名，不要新增条目。\n"
        "- note 只能依据该条目的摘要与推荐理由，不要使用训练记忆，不要编造事实。\n"
        "- note 中不要写链接；链接由程序根据编号自动回填。\n"
        "- 如果条目不足上限，就全部选中。"
    )


def _user_prompt(task: str, items: Sequence[NewsItem]) -> str:
    lines = [f"用户任务：{task.strip()}", f"候选条目（共 {len(items)} 条）："]
    for item in items:
        lines.append(f"{item.index}. 标题：{item.title}")
        if item.meta:
            lines.append(f"   来源：{item.meta}")
        if item.summary:
            lines.append(f"   摘要：{item.summary}")
        if item.reason:
            lines.append(f"   推荐理由：{item.reason}")
    lines.append("只返回 JSON。")
    return "\n".join(lines)


def _parse_json(text: str) -> object:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned.strip())
    except json.JSONDecodeError as exc:
        raise SummaryError("LLM output is not valid JSON") from exc


def _first_sentence(text: str) -> str:
    normalized = " ".join(text.split())
    if not normalized:
        return "（原文未提供摘要）"
    match = re.search(r"[。！？!?]", normalized)
    snippet = normalized[: match.end()] if match else normalized
    return snippet[:160]


def _normalize_selection(
    data: object,
    items: Sequence[NewsItem],
    max_items: int,
) -> tuple[str, list[tuple[NewsItem, str]]]:
    if not isinstance(data, dict):
        raise SummaryError("LLM output must be a JSON object")

    overview = data.get("overview") or ""
    if not isinstance(overview, str):
        overview = str(overview)

    raw_items = data.get("items")
    if not isinstance(raw_items, list):
        raise SummaryError("LLM output missing items array")

    by_index = {item.index: item for item in items}
    selected: list[tuple[NewsItem, str]] = []
    seen: set[int] = set()

    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        try:
            index = int(entry["index"])
        except (KeyError, TypeError, ValueError):
            continue
        if index not in by_index or index in seen:
            continue

        raw_note = entry.get("note")
        note = raw_note.strip() if isinstance(raw_note, str) else ""
        if not note:
            note = _first_sentence(by_index[index].summary)

        selected.append((by_index[index], note))
        seen.add(index)
        if len(selected) >= max_items:
            break

    if not selected:
        raise SummaryError("LLM selected no valid item indices")

    selected.sort(key=lambda pair: pair[0].index)
    return overview.strip(), selected


def _escape_link_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def render_summary(
    overview: str,
    selected: Sequence[tuple[NewsItem, str]],
) -> str:
    """Render the final answer, always reusing URLs from the source items."""

    parts = [
        f"## AI 资讯摘要（{len(selected)} 条）",
        "> 摘要由 LLM 生成；标题与链接来自 AIHOT 原文，重要事实请回原文核对。",
    ]
    if overview:
        parts.append(overview)

    for rank, (item, note) in enumerate(selected, start=1):
        title = _escape_link_text(item.title)
        line = f"{rank}. [{title}]({item.item_url}) — {note}"
        detail = item.meta
        if item.original_url:
            original = f"[原文]({item.original_url})"
            detail = f"{detail} · {original}" if detail else original
        if detail:
            line += f"\n   {detail}"
        parts.append(line)

    return "\n\n".join(parts)


@dataclass(frozen=True, slots=True)
class NewsSummarizer:
    """Summarize AIHOT news while pinning every link to the original payload."""

    config: LLMConfig
    max_items: int = 8
    completer: Completer = complete

    def __post_init__(self) -> None:
        if self.max_items < 1:
            raise ValueError("max_items must be at least 1")
        if self.max_items > 30:
            raise ValueError("max_items must be at most 30")

    def _summarize_once(
        self,
        task: str,
        items: Sequence[NewsItem],
        *,
        correction: bool = False,
    ) -> tuple[str, list[tuple[NewsItem, str]]]:
        system = _system_prompt(self.max_items)
        if correction:
            system += "\n重要：上一次输出无法解析。现在只返回严格 JSON，不要任何解释。"
        text = self.completer(self.config, system, _user_prompt(task, items))
        data = _parse_json(text)
        return _normalize_selection(data, items, self.max_items)

    def __call__(self, task: str, raw_news: str) -> str:
        items = parse_aihot_items(raw_news)
        try:
            overview, selected = self._summarize_once(task, items)
        except LLMError as exc:
            raise SummaryError(f"LLM 摘要失败：{exc}") from exc
        except SummaryError:
            try:
                overview, selected = self._summarize_once(task, items, correction=True)
            except LLMError as exc:
                raise SummaryError(f"LLM 摘要失败：{exc}") from exc
            except SummaryError as exc:
                raise SummaryError(f"LLM 摘要格式错误：{exc}") from exc

        return render_summary(overview, selected)


def summarizer_from_settings(settings: Settings) -> NewsSummarizer | None:
    """Build a summarizer according to the configured LLM mode."""

    if settings.llm_mode == "off":
        return None
    if settings.llm_mode == "auto" and not settings.llm_api_key:
        return None
    if not settings.llm_api_key:
        raise ValueError("NEWSGREP_LLM_API_KEY is required when NEWSGREP_LLM_MODE=on")

    config = LLMConfig(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        timeout=settings.llm_timeout,
    )
    return NewsSummarizer(config=config, max_items=settings.llm_max_items)
