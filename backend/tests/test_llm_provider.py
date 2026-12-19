"""
backend/tests/test_llm_provider.py
DataLens Stage 7, Wave 2 — LLM provider configuration and Ollama client.

All tests mock HTTP. Nothing contacts a live model service.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from backend.src.agents.llm import (
    LLMConfigurationError,
    LLMResponseError,
    LLMSettings,
    LLMTimeoutError,
    LLMUnavailableError,
    create_llm_provider,
)
from backend.src.agents.llm.ollama import OllamaLLMProvider
from backend.src.agents.text_to_sql import SQLGenerator
from backend.src.db.sql_validator import SQLValidator


def _settings(**overrides) -> LLMSettings:
    base = dict(
        provider="ollama",
        base_url="http://localhost:11434",
        model="llama3.2:1b",
        timeout_seconds=30.0,
        temperature=0.0,
        max_tokens=800,
    )
    base.update(overrides)
    return LLMSettings(**base)


def _response(status_code: int, payload=None, json_error: Exception | None = None) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    if json_error is not None:
        response.json.side_effect = json_error
    else:
        response.json.return_value = payload
    return response


class TestSettingsAndFactory:
    def test_from_env_reads_overrides_without_storing_secrets(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "ollama")
        monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434/")
        monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:1b")
        monkeypatch.setenv("SQL_LLM_MODEL", "sql-model")
        monkeypatch.setenv("SQL_LLM_TEMPERATURE", "0.2")
        monkeypatch.setenv("SQL_LLM_MAX_TOKENS", "400")
        monkeypatch.setenv("SQL_LLM_TIMEOUT_SECONDS", "15")
        monkeypatch.setenv("GROQ_API_KEY", "super-secret-key")

        settings = LLMSettings.from_env()
        rendered = repr(settings)
        assert settings.provider == "ollama"
        assert settings.base_url == "http://127.0.0.1:11434"
        assert settings.model == "sql-model"
        assert settings.temperature == 0.2
        assert settings.max_tokens == 400
        assert settings.timeout_seconds == 15
        assert "super-secret-key" not in rendered
        assert not hasattr(settings, "api_key")

    def test_invalid_numeric_settings_fall_back(self, monkeypatch):
        monkeypatch.setenv("SQL_LLM_TEMPERATURE", "hot")
        monkeypatch.setenv("SQL_LLM_MAX_TOKENS", "many")
        settings = LLMSettings.from_env()
        assert settings.temperature == 0.0
        assert settings.max_tokens == 800

    def test_unknown_provider_is_rejected(self):
        with pytest.raises(LLMConfigurationError):
            create_llm_provider(_settings(provider="groq"))

    def test_credential_in_url_is_rejected(self):
        with pytest.raises(LLMConfigurationError):
            OllamaLLMProvider(_settings(base_url="http://user:secret@localhost:11434"))

    def test_dependency_injection_uses_the_supplied_provider(self):
        class Stub:
            provider_name = "ollama"
            model = "injected-model"

            def generate(self, *, system_prompt: str, user_prompt: str):
                from backend.src.agents.llm.base import LLMCompletion

                return LLMCompletion(
                    text='{"sql": "SELECT a.name AS artist_name FROM artist AS a LIMIT 5", "explanation": "Names."}',
                    provider=self.provider_name,
                    model=self.model,
                )

        generator = SQLGenerator(
            llm=Stub(),
            validator=SQLValidator(known_tables={"artist"}),
        )
        from backend.src.agents.text_to_sql.schemas import (
            QuestionUnderstandingResult,
            RelevantColumn,
            RelevantTable,
            SchemaSupportStatus,
        )

        result = generator.generate(
            "List artists",
            QuestionUnderstandingResult(
                question="List artists",
                relevant_tables=[RelevantTable(table_name="artist", score=1, reason="artist")],
                relevant_columns=[
                    RelevantColumn(table_name="artist", column_name="name", data_type="text", score=1, reason="name")
                ],
                support_status=SchemaSupportStatus.SUPPORTED,
                reasoning_summary="artist",
            ),
        )
        assert result.status.value == "success"
        assert result.model == "injected-model"
        assert result.provider == "ollama"


class TestOllamaClient:
    def test_successful_chat_response(self):
        session = MagicMock()
        session.post.return_value = _response(
            200,
            {"message": {"role": "assistant", "content": '{"sql": "SELECT 1"}'}},
        )
        provider = OllamaLLMProvider(_settings(temperature=0.0, max_tokens=128), session=session)
        completion = provider.generate(system_prompt="sys", user_prompt="user")
        assert completion.provider == "ollama"
        assert completion.model == "llama3.2:1b"
        assert "SELECT 1" in completion.text
        args, kwargs = session.post.call_args
        assert args[0] == "http://localhost:11434/api/chat"
        assert kwargs["json"]["model"] == "llama3.2:1b"
        assert kwargs["json"]["options"]["temperature"] == 0.0
        assert kwargs["json"]["options"]["num_predict"] == 128
        assert kwargs["timeout"] == 30.0
        assert "api_key" not in kwargs["json"]

    def test_timeout(self):
        session = MagicMock()
        session.post.side_effect = requests.Timeout("timed out")
        provider = OllamaLLMProvider(_settings(), session=session)
        with pytest.raises(LLMTimeoutError):
            provider.generate(system_prompt="sys", user_prompt="user")

    def test_connection_error_is_unavailable(self):
        session = MagicMock()
        session.post.side_effect = requests.ConnectionError("refused")
        provider = OllamaLLMProvider(_settings(), session=session)
        with pytest.raises(LLMUnavailableError):
            provider.generate(system_prompt="sys", user_prompt="user")

    def test_http_503_is_unavailable(self):
        session = MagicMock()
        session.post.return_value = _response(503, {"error": "down"})
        provider = OllamaLLMProvider(_settings(), session=session)
        with pytest.raises(LLMUnavailableError):
            provider.generate(system_prompt="sys", user_prompt="user")

    def test_malformed_and_empty_payloads(self):
        session = MagicMock()
        session.post.return_value = _response(200, json_error=ValueError("not json"))
        provider = OllamaLLMProvider(_settings(), session=session)
        with pytest.raises(LLMResponseError):
            provider.generate(system_prompt="sys", user_prompt="user")

        session.post.return_value = _response(200, {"message": {"content": "  "}})
        with pytest.raises(LLMResponseError):
            provider.generate(system_prompt="sys", user_prompt="user")

    def test_factory_returns_configured_ollama_provider(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "ollama")
        monkeypatch.delenv("SQL_LLM_MODEL", raising=False)
        monkeypatch.setenv("OLLAMA_MODEL", "configured-model")
        session = MagicMock()
        provider = create_llm_provider(session=session)
        assert isinstance(provider, OllamaLLMProvider)
        assert provider.model == "configured-model"
