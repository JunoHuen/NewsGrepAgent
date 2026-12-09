"""Tests for the dependency-free OpenAI-compatible LLM client."""

from __future__ import annotations

import gzip
import json
import urllib.error

import pytest

from newsgrep_agent import llm as llm_module
from newsgrep_agent.llm import LLMConfig, LLMError, complete


class FakeResponse:
    def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
        self._body = body
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def _response(content: str = "摘要") -> FakeResponse:
    payload = {"choices": [{"message": {"content": content}}]}
    return FakeResponse(json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def test_complete_posts_expected_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(request: object, timeout: float) -> FakeResponse:
        captured["request"] = request
        captured["timeout"] = timeout
        return _response()

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", fake_urlopen)

    config = LLMConfig(
        api_key="secret",
        base_url="https://example.com/v1/",
        model="fake-model",
        timeout=7,
    )
    assert complete(config, "system text", "user text") == "摘要"

    request = captured["request"]
    assert request.full_url == "https://example.com/v1/chat/completions"  # type: ignore[attr-defined]
    assert captured["timeout"] == 7
    assert request.get_method() == "POST"  # type: ignore[attr-defined]
    assert request.get_header("Authorization") == "Bearer secret"  # type: ignore[attr-defined]
    body = json.loads(request.data)  # type: ignore[attr-defined]
    assert body["model"] == "fake-model"
    assert body["messages"][0] == {"role": "system", "content": "system text"}
    assert body["messages"][1] == {"role": "user", "content": "user text"}


def test_complete_decodes_gzip_response(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"choices": [{"message": {"content": "压缩摘要"}}]}
    response = FakeResponse(
        gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8")),
        {"Content-Encoding": "gzip"},
    )
    monkeypatch.setattr(llm_module.urllib.request, "urlopen", lambda *_, **__: response)

    assert complete(LLMConfig(api_key="k"), "sys", "user") == "压缩摘要"


def test_auth_error_does_not_leak_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(*args: object, **kwargs: object) -> FakeResponse:
        raise urllib.error.HTTPError("url", 401, "Unauthorized", {}, None)

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(LLMError) as exc:
        complete(LLMConfig(api_key="super-secret"), "sys", "user")

    assert "401" in str(exc.value)
    assert "super-secret" not in str(exc.value)


def test_server_error_is_retried_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def fake_urlopen(*args: object, **kwargs: object) -> FakeResponse:
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError("url", 503, "Unavailable", {}, None)
        return _response("重试成功")

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", fake_urlopen)

    config = LLMConfig(api_key="k", retry_delay=0.0)
    assert complete(config, "sys", "user") == "重试成功"
    assert len(calls) == 2


def test_llm_config_validation() -> None:
    with pytest.raises(ValueError, match="API key"):
        LLMConfig(api_key="  ")
    with pytest.raises(ValueError, match="base_url"):
        LLMConfig(api_key="k", base_url="ftp://example.com")
    with pytest.raises(ValueError, match="timeout"):
        LLMConfig(api_key="k", timeout=0)
