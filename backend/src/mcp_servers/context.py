"""
backend/src/mcp_servers/context.py
DataLens Stage 8 — Dependency-injection context for MCP tool servers.

`DataLensMCPContext` holds optional references to the existing Stage 5/6/7
services. Every field may be None or injected — tools report a clean
"unavailable" error rather than crashing when a service is not configured.

`build_default_context()` assembles the production context from environment
driven configuration (PostgresConfig, LLMSettings, retrieval strategy).
It performs real introspection/LLM-provider construction, so tests should
inject mocks instead.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from backend.src.agents.text_to_sql.pipeline import (
    TextToSQLPipeline,
    build_text_to_sql_pipeline,
)
from backend.src.db.config import PostgresConfig
from backend.src.db.engine import get_admin_engine, get_reader_engine
from backend.src.db.introspector import DatabaseSchema, SchemaIntrospector
from backend.src.db.sql_validator import SQLValidator
from backend.src.rag.factory import build_retriever
from backend.src.rag.retriever import RetrieverService
from backend.src.rag.schemas import RetrievalStrategy

#: Default retrieval strategy for the search_knowledge tool.
DEFAULT_RETRIEVAL_STRATEGY = RetrievalStrategy.HYBRID_PGVECTOR_BGE


@dataclass
class DataLensMCPContext:
    """Injectable service bundle shared by all DataLens MCP tools."""

    pg_config: Optional[PostgresConfig] = None
    introspector: Optional[SchemaIntrospector] = None
    text_to_sql: Optional[TextToSQLPipeline] = None
    retriever: Optional[RetrieverService] = None

    @property
    def db_enabled(self) -> bool:
        return self.pg_config is not None and self.pg_config.enabled


async def introspect_schema(ctx: DataLensMCPContext) -> DatabaseSchema:
    """Return the (cached) introspected schema or raise RuntimeError."""
    if not ctx.db_enabled or ctx.pg_config is None:
        raise RuntimeError("PostgreSQL is not configured.")
    if ctx.introspector is None:
        raise RuntimeError("Schema introspector is not configured.")
    engine = get_admin_engine(ctx.pg_config)
    return await ctx.introspector.introspect(engine)


def validator_for_schema(
    schema: DatabaseSchema, cfg: PostgresConfig
) -> SQLValidator:
    """
    Build a Stage 5 SQLValidator grounded in the introspected catalog —
    same column/FK grounding the Text-to-SQL pipeline uses.
    """
    known_columns = {
        t.table_name.lower(): [c.name for c in t.columns] for t in schema.tables
    }
    foreign_keys = [
        (t.table_name, fk.column, fk.referenced_table, fk.referenced_column)
        for t in schema.tables
        for fk in t.foreign_keys
    ]
    return SQLValidator(
        known_tables=schema.table_names(),
        max_rows=cfg.max_result_rows,
        strict_mode=cfg.strict_mode,
        known_columns=known_columns,
        foreign_keys=foreign_keys,
    )


async def build_default_context(
    *,
    pg_config: Optional[PostgresConfig] = None,
    retriever_strategy: Optional[str] = None,
) -> DataLensMCPContext:
    """
    Assemble the production MCP context from environment configuration.

    - PostgresConfig.from_env() supplies DB settings; when absent the DB
      tools report unavailable while retrieval/text-to-SQL may still work
      if their own dependencies are injected by the caller.
    - The Text-to-SQL pipeline is built only when PostgreSQL is configured.
    - The retriever uses MCP_RETRIEVAL_STRATEGY (default
      hybrid_pgvector_bge); pgvector strategies require DB engines.
    """
    cfg = pg_config or PostgresConfig.from_env()
    introspector = (
        SchemaIntrospector(ttl_seconds=cfg.schema_cache_ttl)
        if cfg.enabled
        else None
    )

    text_to_sql: Optional[TextToSQLPipeline] = None
    if cfg.enabled:
        try:
            text_to_sql = await build_text_to_sql_pipeline(cfg=cfg)
        except Exception:
            # DB unreachable at startup: server still runs; the
            # text-to-SQL tools report a clean unavailable error.
            text_to_sql = None

    strategy_name = (
        retriever_strategy
        or os.getenv("MCP_RETRIEVAL_STRATEGY")
        or DEFAULT_RETRIEVAL_STRATEGY.value
    )
    retriever: Optional[RetrieverService] = None
    try:
        strategy = RetrievalStrategy(strategy_name)
        if strategy in (
            RetrievalStrategy.PGVECTOR_BGE,
            RetrievalStrategy.HYBRID_PGVECTOR_BGE,
        ):
            if not cfg.enabled:
                raise RuntimeError("pgvector retrieval requires PostgreSQL")
            retriever = build_retriever(
                strategy,
                admin_engine=get_admin_engine(cfg),
                reader_engine=get_reader_engine(cfg),
            )
        else:
            retriever = build_retriever(strategy)
    except Exception:
        # Retrieval is best-effort at context build time; the tool reports
        # a clean error if construction failed.
        retriever = None

    return DataLensMCPContext(
        pg_config=cfg if cfg.enabled else None,
        introspector=introspector,
        text_to_sql=text_to_sql,
        retriever=retriever,
    )
