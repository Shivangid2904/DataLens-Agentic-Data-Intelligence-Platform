"""
backend/src/agents/llm/groq.py
DataLens Stage 17.5 — Groq chat provider (OpenAI-compatible API).

Uses the GroqCloud `/openai/v1/chat/completions` endpoint over plain
`requests` — no SDK dependency. The API key is read from the environment
(`GROQ_API_KEY`) and is never stored on settings, logged, or returned in
payloads. Transport failures become sanitized LLMError subclasses;
recoverable ones (timeout, unreachable, 429, 5xx, unknown model) map to
LLMTimeoutError/LLMUnavailableError so `FallbackLLMProvider` can degrade
to Ollama.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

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

_DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
_ENV_API_KEY = "GROQ_API_KEY"


class GroqLLMProvider:
    """Groq-backed LLMProvider. Selected via LLM_PROVIDER=groq."""

    provider_name = "groq"

    def __init__(
        self,
        settings: LLMSettings,
        *,
        api_key: Optional[str] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        if settings.provider != "groq":
            raise LLMConfigurationError("This provider only serves the Groq backend.")
        key = api_key if api_key is not None else os.getenv(_ENV_API_KEY, "")
        if not key.strip():
            raise LLMConfigurationError(
                "GROQ_API_KEY is not set; the Groq provider cannot authenticate."
            )
        self._api_key = key.strip()
        self._settings = settings
        self._session = session or requests.Session()
        self.model = settings.model

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMCompletion:
        url = f"{self._settings.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self._settings.temperature,
            "max_tokens": self._settings.max_tokens,
            # Prompts already demand a single JSON object; JSON mode keeps
            # the contract identical to Ollama's format="json".
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = self._session.post(
                url,
                json=payload,
                headers=headers,
                timeout=self._settings.timeout_seconds,
            )
        except requests.Timeout as exc:
            logger.warning("Groq request timed out (%s)", type(exc).__name__)
            raise LLMTimeoutError("The language model timed out.") from exc
        except requests.ConnectionError as exc:
            logger.warning("Groq is unreachable (%s)", type(exc).__name__)
            raise LLMUnavailableError("The language model service is unavailable.") from exc
        except requests.RequestException as exc:
            logger.warning("Groq request failed (%s)", type(exc).__name__)
            raise LLMUnavailableError("The language model request failed.") from exc

        status = response.status_code
        if status in (401, 403):
            logger.warning("Groq authentication failed (HTTP %s)", status)
            raise LLMConfigurationError("The language model credentials were rejected.")
        if status == 404:
            logger.warning("Groq model is not available (HTTP 404)")
            raise LLMUnavailableError("The configured language model is not available.")
        if status == 429 or status >= 500:
            logger.warning("Groq unavailable/rate-limited (HTTP %s)", status)
            raise LLMUnavailableError("The language model service is unavailable.")
        if status != 200:
            logger.warning("Groq returned HTTP %s", status)
            raise LLMResponseError("The language model returned an unexpected response.")

        try:
            body: Any = response.json()
        except ValueError as exc:
            logger.warning("Groq response was not JSON")
            raise LLMResponseError("The language model returned a malformed response.") from exc

        text = _extract_text(body)
        if not text:
            logger.warning("Groq response did not contain text")
            raise LLMResponseError("The language model returned an empty response.")
        return LLMCompletion(text=text, provider=self.provider_name, model=self.model)


def _extract_text(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
    return ""
