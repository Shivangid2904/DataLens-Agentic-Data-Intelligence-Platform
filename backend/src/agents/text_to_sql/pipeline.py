"""
backend/src/agents/text_to_sql/pipeline.py
DataLens Stage 7, Wave 5 — Text-to-SQL pipeline composition.

Single integration point that assembles the Waves 1–4 components for
production use (and for the Stage 7 benchmark runner):

    PostgresConfig + introspected DatabaseSchema
        -> SQLValidator (full-schema allowlist, Stage 5 rules)
        -> SchemaAwareQuestionAnalyzer (Wave 1)
        -> LLMProvider (existing create_llm_provider)
        -> SQLGenerator (Waves 2–4, max_attempts from LLMSettings)

`LLMSettings.max_attempts` (env: SQL_LLM_MAX_ATTEMPTS) is wired into
`SQLGenerator(max_attempts=...)` here. The generator still clamps to the
hard maximum of 3 attempts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from backend.src.agents.llm import LLMProvider, LLMSettings, create_llm_provider
from backend.src.agents.text_to_sql.question_understanding import (
    SchemaAwareQuestionAnalyzer,
)
from backend.src.agents.text_to_sql.schemas import SQLGenerationResult
from backend.src.agents.text_to_sql.schema_scope import scope_database_schema
from backend.src.agents.text_to_sql.sql_generator import SQLGenerator
from backend.src.db.config import PostgresConfig
from backend.src.db.engine import get_admin_engine
from backend.src.db.introspector import DatabaseSchema, SchemaIntrospector
from backend.src.db.sql_validator import SQLValidator


@dataclass
class TextToSQLPipeline:
    """Assembled Wave 1–4 pipeline ready to answer questions."""

    cfg: PostgresConfig
    schema: DatabaseSchema
    validator: SQLValidator
    analyzer: SchemaAwareQuestionAnalyzer
    generator: SQLGenerator
    llm_settings: LLMSettings

    async def generate(
        self,
        question: str,
        *,
        conversation_context: Optional[str] = None,
    ) -> SQLGenerationResult:
        """Run the full pipeline for one question. Never executes SQL."""
        return await self.generator.generate_from_question(
            question, conversation_context=conversation_context
        )


async def build_text_to_sql_pipeline(
    *,
    cfg: PostgresConfig,
    llm_settings: Optional[LLMSettings] = None,
    llm: Optional[LLMProvider] = None,
    schema: Optional[DatabaseSchema] = None,
    introspector: Optional[SchemaIntrospector] = None,
    metric_synonyms: Optional[dict] = None,
    concrete_disambiguators: Optional[Iterable[str]] = None,
) -> TextToSQLPipeline:
    """
    Compose the production Text-to-SQL pipeline.

    - `cfg` supplies DB limits (max_result_rows, strict_mode) and the admin
      engine used for schema introspection.
    - `llm_settings` defaults to `LLMSettings.from_env()`; its `max_attempts`
      is passed through to `SQLGenerator` (clamped to <= 3).
    - `llm` may be injected for tests; otherwise `create_llm_provider` builds
      the configured provider.
    - `schema`/`introspector` may be injected to avoid a live introspection.
    - `metric_synonyms`/`concrete_disambiguators` scope the analyzer's
      domain vocabulary to a dataset (Stage 13); defaults preserve the
      Chinook vocabulary.
    """
    resolved_settings = llm_settings or LLMSettings.from_env()

    if schema is None:
        engine = get_admin_engine(cfg)
        introspector = introspector or SchemaIntrospector(
            ttl_seconds=cfg.schema_cache_ttl
        )
        schema = await introspector.introspect(engine)

    # Business-schema scope: infrastructure tables (e.g. Stage 6 rag_*) are
    # excluded once here so the analyzer, schema context, and validator all
    # share the same catalog. Introspection itself is untouched.
    schema = scope_database_schema(schema, getattr(cfg, "sql_excluded_tables", None))

    validator = SQLValidator(
        known_tables=schema.table_names(),
        max_rows=cfg.max_result_rows,
        strict_mode=cfg.strict_mode,
    )
    analyzer = SchemaAwareQuestionAnalyzer(
        schema,
        metric_synonyms=metric_synonyms,
        concrete_disambiguators=concrete_disambiguators,
    )
    provider = llm if llm is not None else create_llm_provider(resolved_settings)
    generator = SQLGenerator(
        llm=provider,
        validator=validator,
        analyzer=analyzer,
        schema=schema,
        max_attempts=resolved_settings.max_attempts,
    )
    return TextToSQLPipeline(
        cfg=cfg,
        schema=schema,
        validator=validator,
        analyzer=analyzer,
        generator=generator,
        llm_settings=resolved_settings,
    )


__all__ = ["TextToSQLPipeline", "build_text_to_sql_pipeline"]
