"""
backend/src/agents/llm/ollama.py
DataLens Stage 7 — Ollama chat provider.

Uses the local Ollama `/api/chat` endpoint. API keys are not used.
Transport failures become sanitized LLMError subclasses.
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from urllib.parse import urlparse

import requests

from backend.src.agents.llm.base import LLMCompletion
from backend.src.agents.llm.errors import (
    LLMConfigurationError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from backend.src.agents.llm.settings import LLMSettings

logger = logging.getLogger(__name__)


class OllamaLLMProvider:
    """Ollama-backed LLMProvider. Swap the class via `create_llm_provider`."""

    provider_name = "ollama"

    def __init__(
        self,
        settings: LLMSettings,
        *,
        session: Optional[requests.Session] = None,
    ) -> None:
        if settings.provider != "ollama":
            raise LLMConfigurationError("This provider only serves the Ollama backend.")
        _validate_base_url(settings.base_url)
        self._settings = settings
        self._session = session or requests.Session()
        self.model = settings.model

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMCompletion:
        url = f"{self._settings.base_url}/api/chat"
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": self._settings.temperature,
                "num_predict": self._settings.max_tokens,
            },
        }
        try:
            response = self._session.post(
                url,
                json=payload,
                timeout=self._settings.timeout_seconds,
            )
        except requests.Timeout as exc:
            logger.warning("Ollama request timed out (%s)", type(exc).__name__)
            raise LLMTimeoutError("The language model timed out.") from exc
        except requests.ConnectionError as exc:
            logger.warning("Ollama is unreachable (%s)", type(exc).__name__)
            raise LLMUnavailableError("The language model service is unavailable.") from exc
        except requests.RequestException as exc:
            logger.warning("Ollama request failed (%s)", type(exc).__name__)
            raise LLMUnavailableError("The language model request failed.") from exc

        if response.status_code == 404:
            logger.warning("Ollama model is not available (HTTP 404)")
            raise LLMResponseError("The configured language model is not available.")
        if response.status_code >= 500:
            logger.warning("Ollama unavailable (HTTP %s)", response.status_code)
            raise LLMUnavailableError("The language model service is unavailable.")
        if response.status_code != 200:
            logger.warning("Ollama returned HTTP %s", response.status_code)
            raise LLMResponseError("The language model returned an unexpected response.")

        try:
            body: Any = response.json()
        except ValueError as exc:
            logger.warning("Ollama response was not JSON")
            raise LLMResponseError("The language model returned a malformed response.") from exc

        text = _extract_text(body)
        if not text:
            logger.warning("Ollama response did not contain text")
            raise LLMResponseError("The language model returned an empty response.")
        return LLMCompletion(text=text, provider=self.provider_name, model=self.model)


def _validate_base_url(base_url: str) -> None:
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise LLMConfigurationError("The language model URL is not valid.")
    if parsed.username or parsed.password:
        raise LLMConfigurationError("The language model URL must not include credentials.")


def _extract_text(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    message = body.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
    # Compatibility with Ollama's /api/generate payload shape.
    content = body.get("response")
    if isinstance(content, str) and content.strip():
        return content.strip()
    return ""
