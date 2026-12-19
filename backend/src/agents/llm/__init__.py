"""
backend/src/agents/llm
DataLens Stage 7 — Modular LLM provider interface.

Ollama is the initial implementation. Additional providers register in
`create_llm_provider` without changing SQL generation.
"""

from __future__ import annotations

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
from backend.src.agents.llm.ollama import OllamaLLMProvider
from backend.src.agents.llm.settings import LLMSettings

_PROVIDERS = {
    "ollama": OllamaLLMProvider,
}


def create_llm_provider(
    settings: Optional[LLMSettings] = None,
    *,
    session: Optional[requests.Session] = None,
) -> LLMProvider:
    """Build the configured provider. Unknown providers fail closed."""
    resolved = settings or LLMSettings.from_env()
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
    "create_llm_provider",
]
