"""
backend/src/agents/llm/errors.py
DataLens Stage 7 — Sanitized LLM provider errors.

Exception messages are safe to return to callers. Technical detail is logged
by the provider, not embedded in these messages.
"""

from __future__ import annotations


class LLMError(Exception):
    """Base class for language-model failures with a user-safe message."""


class LLMConfigurationError(LLMError):
    """Raised when provider settings are missing or unsupported."""


class LLMTimeoutError(LLMError):
    """Raised when the provider does not respond within the configured timeout."""


class LLMUnavailableError(LLMError):
    """Raised when the provider service cannot be reached."""


class LLMResponseError(LLMError):
    """Raised when the provider returns an empty or unusable payload."""
