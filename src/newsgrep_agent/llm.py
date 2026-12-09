"""Minimal OpenAI-compatible LLM client using only the standard library."""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass


class LLMError(RuntimeError):
    """Raised when an LLM request or response cannot be used."""


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Connection settings for a chat-completions compatible endpoint."""

    api_key: str
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    timeout: float = 30.0
    retry_delay: float = 1.0
    user_agent: str = "newsgrep-agent/0.2.0"

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ValueError("LLM API key must not be empty")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("LLM base_url must start with http:// or https://")
        if not self.model.strip():
            raise ValueError("LLM model must not be empty")
        if self.timeout <= 0:
            raise ValueError("LLM timeout must be positive")
        if self.retry_delay < 0:
            raise ValueError("LLM retry_delay must not be negative")

    @property
    def endpoint(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"


def _decode_payload(raw: bytes, encoding: str) -> str:
    normalized = encoding.lower()
    if normalized == "gzip":
        raw = gzip.decompress(raw)
    elif normalized == "deflate":
        raw = zlib.decompress(raw)
    return raw.decode("utf-8")


def _post_json(config: LLMConfig, payload: dict[str, object]) -> str:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Accept-Encoding": "gzip, deflate",
        "User-Agent": config.user_agent,
    }

    def send() -> str:
        request = urllib.request.Request(
            config.endpoint,
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=config.timeout) as response:
            return _decode_payload(
                response.read(),
                response.headers.get("Content-Encoding", ""),
            )

    try:
        return send()
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise LLMError(f"LLM authentication failed (HTTP {exc.code})") from exc
        if exc.code == 429:
            retry_after = exc.headers.get("Retry-After", "a moment")
            raise LLMError(f"LLM rate limited; retry after {retry_after}") from exc
        if 500 <= exc.code < 600:
            if config.retry_delay > 0:
                time.sleep(config.retry_delay)
            try:
                return send()
            except urllib.error.HTTPError as retry_exc:
                raise LLMError(f"LLM HTTP {retry_exc.code}") from retry_exc
            except (urllib.error.URLError, TimeoutError) as retry_exc:
                raise LLMError(f"LLM unavailable: {retry_exc}") from retry_exc
        raise LLMError(f"LLM HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        if config.retry_delay > 0:
            time.sleep(config.retry_delay)
        try:
            return send()
        except (urllib.error.URLError, TimeoutError) as retry_exc:
            raise LLMError(f"LLM unavailable: {exc} (retry: {retry_exc})") from retry_exc


def complete(config: LLMConfig, system_prompt: str, user_prompt: str) -> str:
    """Return the assistant message text from one chat-completions request."""

    if not system_prompt.strip() or not user_prompt.strip():
        raise ValueError("LLM prompts must not be empty")

    payload: dict[str, object] = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
    }

    raw = _post_json(config, payload)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMError("LLM returned invalid JSON") from exc

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("LLM response missing message content") from exc

    if not isinstance(content, str) or not content.strip():
        raise LLMError("LLM response content is empty")
    return content
