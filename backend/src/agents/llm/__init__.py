"""
backend/src/agents/llm
DataLens Stage 7 — Modular LLM provider interface.

Ollama is the initial implementation. Additional providers register in
`create_llm_provider` without changing SQL generation.
"""

from __future__ import annotations

import os
from typing import Optional

import requests

from backend.src.agents.llm.base import LLMCompletion, LLMProvider
from backend.src.agents.llm.errors import (
    LLMConfigurationError,
    LLMError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from backend.src.agents.llm.fallback import FallbackLLMProvider
from backend.src.agents.llm.groq import GroqLLMProvider
from backend.src.agents.llm.ollama import OllamaLLMProvider
from backend.src.agents.llm.settings import LLMSettings

_PROVIDERS = {
    "ollama": OllamaLLMProvider,
    "groq": GroqLLMProvider,
}


def _ollama_fallback_settings(primary: LLMSettings) -> LLMSettings:
    """Ollama settings mirroring the standard env resolution, used as the
    Stage 17.5 fallback when the primary provider is Groq."""

    def env(*names: str, default: str) -> str:
        for name in names:
            raw = os.getenv(name)
            if raw is not None and raw.strip():
                return raw.strip()
        return default

    return LLMSettings(
        provider="ollama",
        base_url=env("OLLAMA_URL", default="http://localhost:11434").rstrip("/"),
        model=env("SQL_LLM_MODEL", "OLLAMA_MODEL", default="llama3.2:1b"),
        timeout_seconds=primary.timeout_seconds,
        temperature=primary.temperature,
        max_tokens=primary.max_tokens,
        max_attempts=primary.max_attempts,
    )


def create_llm_provider(
    settings: Optional[LLMSettings] = None,
    *,
    session: Optional[requests.Session] = None,
) -> LLMProvider:
    """Build the configured provider. Unknown providers fail closed.

    LLM_PROVIDER=groq returns a FallbackLLMProvider: Groq serves calls
    while healthy and recoverable failures (timeout, unreachable, 429,
    5xx, unknown model) degrade per-call to the Ollama provider built
    from the standard OLLAMA_*/SQL_LLM_* environment variables.
    """
    resolved = settings or LLMSettings.from_env()
    if resolved.provider == "groq":
        primary = GroqLLMProvider(resolved, session=session)
        fallback = OllamaLLMProvider(
            _ollama_fallback_settings(resolved), session=session
        )
        return FallbackLLMProvider(primary, fallback)
    provider_cls = _PROVIDERS.get(resolved.provider)
    if provider_cls is None:
        raise LLMConfigurationError("The configured language model provider is not available.")
    return provider_cls(resolved, session=session)


__all__ = [
    "LLMCompletion",
    "LLMProvider",
    "LLMSettings",
    "LLMError",
    "LLMConfigurationError",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "LLMResponseError",
    "OllamaLLMProvider",
    "GroqLLMProvider",
    "FallbackLLMProvider",
    "create_llm_provider",
]
