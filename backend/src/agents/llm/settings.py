"""
backend/src/agents/llm/settings.py
DataLens Stage 7 — LLM provider settings loaded from the environment.

No credentials are hardcoded. Secret-bearing variables are intentionally not
stored on this object so they cannot appear in reprs, logs, or API payloads.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_DEFAULT_PROVIDER = "ollama"
_DEFAULT_BASE_URL = "http://localhost:11434"
_DEFAULT_MODEL = "llama3.2:1b"
_DEFAULT_TIMEOUT_SECONDS = 60.0
_DEFAULT_TEMPERATURE = 0.0
_DEFAULT_MAX_TOKENS = 800
_DEFAULT_MAX_ATTEMPTS = 3
_MAX_ATTEMPTS_HARD_LIMIT = 3


def _env_str(*names: str, default: str) -> str:
    for name in names:
        raw = os.getenv(name)
        if raw is not None and raw.strip():
            return raw.strip()
    return default


def _env_float(*names: str, default: float, minimum: float, maximum: float) -> float:
    for name in names:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            continue
        try:
            value = float(raw)
        except ValueError:
            logger.warning("Ignoring non-numeric LLM setting %s", name)
            return default
        return min(maximum, max(minimum, value))
    return default


def _env_int(*names: str, default: int, minimum: int, maximum: int) -> int:
    for name in names:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            continue
        try:
            value = int(raw)
        except ValueError:
            logger.warning("Ignoring non-integer LLM setting %s", name)
            return default
        return min(maximum, max(minimum, value))
    return default


@dataclass(frozen=True)
class LLMSettings:
    """Generation settings for the configured chat provider."""

    provider: str
    base_url: str
    model: str
    timeout_seconds: float
    temperature: float
    max_tokens: int
    max_attempts: int = _DEFAULT_MAX_ATTEMPTS

    @classmethod
    def from_env(cls) -> "LLMSettings":
        """
        Read provider settings.

        Recognised variables:
          LLM_PROVIDER            — provider id (default: ollama; groq supported)
          OLLAMA_URL              — Ollama base URL
          OLLAMA_MODEL            — default model name
          SQL_LLM_MODEL           — optional model override for SQL generation
          GROQ_BASE_URL           — Groq API base URL (provider=groq)
          GROQ_MODEL              — Groq model id (provider=groq)
          GROQ_API_KEY            — Groq credential, read by the provider only
          OLLAMA_TIMEOUT_SECONDS  — request timeout
          SQL_LLM_TIMEOUT_SECONDS — optional timeout override
          SQL_LLM_TEMPERATURE     — sampling temperature (default: 0)
          SQL_LLM_MAX_TOKENS      — max tokens to generate (default: 800)
          SQL_LLM_MAX_ATTEMPTS    — total SQL generation attempts, 1-3 (default: 3)
        """
        provider = _env_str("LLM_PROVIDER", default=_DEFAULT_PROVIDER).lower()
        if provider == "groq":
            # Groq uses its own base URL and model namespace; OLLAMA_*
            # variables must not leak into Groq settings.
            return cls(
                provider=provider,
                base_url=_env_str(
                    "GROQ_BASE_URL",
                    default="https://api.groq.com/openai/v1",
                ).rstrip("/"),
                model=_env_str(
                    "GROQ_MODEL",
                    "SQL_LLM_MODEL",
                    default="openai/gpt-oss-120b",
                ),
                timeout_seconds=_env_float(
                    "SQL_LLM_TIMEOUT_SECONDS",
                    "OLLAMA_TIMEOUT_SECONDS",
                    default=_DEFAULT_TIMEOUT_SECONDS,
                    minimum=1.0,
                    maximum=300.0,
                ),
                temperature=_env_float(
                    "SQL_LLM_TEMPERATURE",
                    default=_DEFAULT_TEMPERATURE,
                    minimum=0.0,
                    maximum=2.0,
                ),
                max_tokens=_env_int(
                    "SQL_LLM_MAX_TOKENS",
                    default=_DEFAULT_MAX_TOKENS,
                    minimum=32,
                    maximum=4096,
                ),
                max_attempts=_env_int(
                    "SQL_LLM_MAX_ATTEMPTS",
                    default=_DEFAULT_MAX_ATTEMPTS,
                    minimum=1,
                    maximum=_MAX_ATTEMPTS_HARD_LIMIT,
                ),
            )
        return cls(
            provider=provider,
            base_url=_env_str("OLLAMA_URL", default=_DEFAULT_BASE_URL).rstrip("/"),
            model=_env_str("SQL_LLM_MODEL", "OLLAMA_MODEL", default=_DEFAULT_MODEL),
            timeout_seconds=_env_float(
                "SQL_LLM_TIMEOUT_SECONDS",
                "OLLAMA_TIMEOUT_SECONDS",
                default=_DEFAULT_TIMEOUT_SECONDS,
                minimum=1.0,
                maximum=300.0,
            ),
            temperature=_env_float(
                "SQL_LLM_TEMPERATURE",
                default=_DEFAULT_TEMPERATURE,
                minimum=0.0,
                maximum=2.0,
            ),
            max_tokens=_env_int(
                "SQL_LLM_MAX_TOKENS",
                default=_DEFAULT_MAX_TOKENS,
                minimum=32,
                maximum=4096,
            ),
            max_attempts=_env_int(
                "SQL_LLM_MAX_ATTEMPTS",
                default=_DEFAULT_MAX_ATTEMPTS,
                minimum=1,
                maximum=_MAX_ATTEMPTS_HARD_LIMIT,
            ),
        )
