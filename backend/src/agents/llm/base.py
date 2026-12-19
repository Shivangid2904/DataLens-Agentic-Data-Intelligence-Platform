"""
backend/src/agents/llm/base.py
DataLens Stage 7 — Minimal chat-completion provider interface.

Concrete providers (Ollama today; Groq, OpenAI, and others later) implement
`generate`. Callers depend on this protocol so tests can inject a fake.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field


class LLMCompletion(BaseModel):
    """Text returned by a provider. Never includes credentials."""

    text: str
    provider: str
    model: str = Field(min_length=1)


@runtime_checkable
class LLMProvider(Protocol):
    """Synchronous chat completion used by SQL generation."""

    provider_name: str
    model: str

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMCompletion:
        """Return the model's raw text for the given prompts."""
