"""
backend/tests/test_groq_provider.py
DataLens Stage 17.5 — Groq provider, settings, and fallback wrapper tests.

All HTTP is mocked via an injected requests.Session; no network access.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
import requests

from backend.src.agents.llm import (
    FallbackLLMProvider,
    GroqLLMProvider,
    LLMCompletion,
    LLMConfigurationError,
    LLMResponseError,
    LLMSettings,
    LLMTimeoutError,
    LLMUnavailableError,
    create_llm_provider,
)


def _settings(provider="groq", **kw) -> LLMSettings:
    base = dict(
        provider=provider,
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        timeout_seconds=30.0,
        temperature=0.0,
        max_tokens=800,
        max_attempts=3,
    )
    base.update(kw)
    return LLMSettings(**base)


def _session_returning(status=200, body=None):
    session = MagicMock(spec=requests.Session)
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status
    resp.json.return_value = (
        body
        if body is not None
        else {
            "choices": [
                {"message": {"role": "assistant", "content": '{"sql": "SELECT 1"}'}}
            ]
        }
    )
    session.post.return_value = resp
    return session


class TestGroqProvider:
    def test_requires_api_key(self):
        with pytest.raises(LLMConfigurationError):
            GroqLLMProvider(_settings(), api_key="  ")

    def test_rejects_non_groq_settings(self):
        with pytest.raises(LLMConfigurationError):
            GroqLLMProvider(_settings(provider="ollama"), api_key="k")

    def test_generate_payload_and_completion(self):
        session = _session_returning()
        llm = GroqLLMProvider(_settings(), api_key="secret", session=session)
        out = llm.generate(system_prompt="sys", user_prompt="usr")
        assert out.provider == "groq"
        assert out.model == "openai/gpt-oss-120b"
        assert out.text == '{"sql": "SELECT 1"}'

        args, kwargs = session.post.call_args
        assert args[0] == "https://api.groq.com/openai/v1/chat/completions"
        assert kwargs["headers"]["Authorization"] == "Bearer secret"
        body = kwargs["json"]
        assert body["model"] == "openai/gpt-oss-120b"
        assert body["temperature"] == 0.0
        assert body["max_tokens"] == 800
        assert body["response_format"] == {"type": "json_object"}
        assert body["messages"][0] == {"role": "system", "content": "sys"}
        assert body["messages"][1] == {"role": "user", "content": "usr"}
        # Key must never appear in the request payload body.
        assert "secret" not in json.dumps(body)

    @pytest.mark.parametrize(
        "status,exc",
        [
            (401, LLMConfigurationError),
            (403, LLMConfigurationError),
            (404, LLMUnavailableError),
            (429, LLMUnavailableError),
            (500, LLMUnavailableError),
            (503, LLMUnavailableError),
            (400, LLMResponseError),
        ],
    )
    def test_status_mapping(self, status, exc):
        session = _session_returning(status=status, body={})
        llm = GroqLLMProvider(_settings(), api_key="k", session=session)
        with pytest.raises(exc):
            llm.generate(system_prompt="s", user_prompt="u")

    def test_timeout_maps_recoverable(self):
        session = MagicMock(spec=requests.Session)
        session.post.side_effect = requests.Timeout("slow")
        llm = GroqLLMProvider(_settings(), api_key="k", session=session)
        with pytest.raises(LLMTimeoutError):
            llm.generate(system_prompt="s", user_prompt="u")

    def test_empty_content_is_response_error(self):
        session = _session_returning(body={"choices": [{"message": {"content": "  "}}]})
        llm = GroqLLMProvider(_settings(), api_key="k", session=session)
        with pytest.raises(LLMResponseError):
            llm.generate(system_prompt="s", user_prompt="u")


class TestFallbackProvider:
    def _primary(self, outcome):
        p = MagicMock()
        p.provider_name = "groq"
        p.model = "m"
        if isinstance(outcome, type) and issubclass(outcome, Exception):
            p.generate.side_effect = outcome("x")
        elif isinstance(outcome, Exception):
            p.generate.side_effect = outcome
        else:
            p.generate.return_value = outcome
        return p

    def _fallback(self):
        f = MagicMock()
        f.provider_name = "ollama"
        f.model = "llama"
        f.generate.return_value = LLMCompletion(
            text="ok", provider="ollama", model="llama"
        )
        return f

    def test_primary_success_no_fallback(self):
        primary = self._primary(
            LLMCompletion(text="g", provider="groq", model="m")
        )
        fallback = self._fallback()
        fb = FallbackLLMProvider(primary, fallback)
        out = fb.generate(system_prompt="s", user_prompt="u")
        assert out.provider == "groq"
        assert fb.fallback_count == 0
        fallback.generate.assert_not_called()

    @pytest.mark.parametrize("exc", [LLMTimeoutError("t"), LLMUnavailableError("u")])
    def test_recoverable_error_falls_back(self, exc):
        primary = self._primary(exc)
        fallback = self._fallback()
        fb = FallbackLLMProvider(primary, fallback)
        out = fb.generate(system_prompt="s", user_prompt="u")
        assert out.provider == "ollama"
        assert fb.fallback_count == 1

    def test_non_recoverable_error_propagates(self):
        primary = self._primary(LLMResponseError("bad"))
        fallback = self._fallback()
        fb = FallbackLLMProvider(primary, fallback)
        with pytest.raises(LLMResponseError):
            fb.generate(system_prompt="s", user_prompt="u")
        assert fb.fallback_count == 0
        fallback.generate.assert_not_called()


class TestSettingsAndFactory:
    def test_groq_settings_from_env(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
        monkeypatch.setenv("GROQ_API_KEY", "test-key")
        # OLLAMA_* must not leak into Groq settings.
        monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:latest")
        s = LLMSettings.from_env()
        assert s.provider == "groq"
        assert s.model == "openai/gpt-oss-120b"
        assert s.base_url == "https://api.groq.com/openai/v1"

    def test_ollama_remains_default(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        s = LLMSettings.from_env()
        assert s.provider == "ollama"

    def test_create_provider_groq_returns_fallback_wrapper(
        self, monkeypatch
    ):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("GROQ_API_KEY", "test-key")
        provider = create_llm_provider()
        assert isinstance(provider, FallbackLLMProvider)
        assert provider.provider_name == "groq"
        assert provider.model == "openai/gpt-oss-120b"

    def test_create_provider_ollama_unchanged(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        provider = create_llm_provider()
        assert not isinstance(provider, FallbackLLMProvider)
        assert provider.provider_name == "ollama"
