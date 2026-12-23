"""
backend/src/agents/llm/fallback.py
DataLens Stage 17.5 — primary/fallback LLM provider wrapper.

Wraps a primary provider (e.g. Groq) with a fallback (e.g. Ollama).
Recoverable provider failures — timeouts, unreachable service, rate
limits, 5xx, unavailable model — degrade to the fallback for that call.
Non-recoverable errors (configuration, malformed responses) propagate
unchanged so genuine defects are never masked.

`fallback_count` records how many calls were served by the fallback so
evaluations can report fallback occurrences without parsing logs.
"""

from __future__ import annotations

import logging
from typing import Optional

from backend.src.agents.llm.base import LLMCompletion, LLMProvider
from backend.src.agents.llm.errors import (
    LLMError,
    LLMTimeoutError,
    LLMUnavailableError,
)

logger = logging.getLogger(__name__)

_RECOVERABLE = (LLMTimeoutError, LLMUnavailableError)


class FallbackLLMProvider:
    """LLMProvider that retries recoverable primary failures on `fallback`."""

    def __init__(self, primary: LLMProvider, fallback: LLMProvider) -> None:
        self._primary = primary
        self._fallback = fallback
        self.fallback_count = 0
        # Report the primary identity; per-call completions carry the
        # actual serving provider/model.
        self.provider_name = getattr(primary, "provider_name", "primary")
        self.model = getattr(primary, "model", "unknown")

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMCompletion:
        try:
            return self._primary.generate(
                system_prompt=system_prompt, user_prompt=user_prompt
            )
        except _RECOVERABLE as exc:
            self.fallback_count += 1
            logger.warning(
                "Primary LLM provider failed (%s); falling back for this call.",
                type(exc).__name__,
            )
            return self._fallback.generate(
                system_prompt=system_prompt, user_prompt=user_prompt
            )
        except LLMError:
            raise
