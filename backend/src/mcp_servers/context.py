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

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from backend.src.agents.text_to_sql.pipeline import (
    TextToSQLPipeline,
    build_text_to_sql_pipeline,
)
from backend.src.datasets import DATASET_PROFILES, DatasetProfile
from backend.src.db.config import PostgresConfig
from backend.src.db.engine import get_admin_engine, get_reader_engine
from backend.src.db.introspector import DatabaseSchema, SchemaIntrospector
from backend.src.db.sql_validator import SQLValidator
from backend.src.rag.factory import build_retriever
from backend.src.rag.retriever import RetrieverService
from backend.src.rag.schemas import RetrievalStrategy
from backend.src.rag.scoped_retriever import DatasetScopedRetriever

#: Default retrieval strategy for the search_knowledge tool.
DEFAULT_RETRIEVAL_STRATEGY = RetrievalStrategy.HYBRID_PGVECTOR_BGE

logger = logging.getLogger(__name__)


def _prime_bm25(retriever: RetrieverService, dataset_key: str) -> None:
    """
    Load the dataset corpus into the retriever's lexical (BM25) index.

    `build_retriever` attaches an empty BM25Retriever for hybrid strategies —
    without this step the lexical side of RRF fusion silently contributes
    nothing and "hybrid" degrades to vector-only. Failure is non-fatal: the
    dense pgvector path still works with an empty lexical index.
    """
    bm25 = getattr(retriever, "bm25", None)
    if bm25 is None:
        return
    try:
        from backend.src.rag.corpus import Corpus

        bm25.replace_corpus(Corpus.load_dataset(dataset_key).chunks)
    except Exception as exc:
        logger.warning(
            "BM25 corpus load failed for dataset '%s': %s",
            dataset_key,
            type(exc).__name__,
        )


@dataclass
class DataLensMCPContext:
    """Injectable service bundle shared by all DataLens MCP tools."""

    pg_config: Optional[PostgresConfig] = None
    introspector: Optional[SchemaIntrospector] = None
    text_to_sql: Optional[TextToSQLPipeline] = None
    retriever: Optional[RetrieverService] = None
    # Stage 13: dataset identity + corpus location for this context.
    dataset: str = "chinook"
    corpus_dir: Optional[Path] = None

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


async def _build_retriever_for(
    cfg: PostgresConfig, strategy_name: str
) -> Optional[RetrieverService]:
    """Build the configured retriever for one database's engines."""
    try:
        strategy = RetrievalStrategy(strategy_name)
        if strategy in (
            RetrievalStrategy.PGVECTOR_BGE,
            RetrievalStrategy.HYBRID_PGVECTOR_BGE,
        ):
            if not cfg.enabled:
                raise RuntimeError("pgvector retrieval requires PostgreSQL")
            return build_retriever(
                strategy,
                admin_engine=get_admin_engine(cfg),
                reader_engine=get_reader_engine(cfg),
            )
        return build_retriever(strategy)
    except Exception:
        # Retrieval is best-effort at context build time; the tool reports
        # a clean error if construction failed.
        return None


async def build_dataset_context(
    profile: DatasetProfile,
    *,
    pg_config: PostgresConfig,
    retriever_strategy: Optional[str] = None,
) -> DataLensMCPContext:
    """
    Assemble the full service context for one dataset (Stage 13).

    - `pg_config` supplies this dataset's own admin/reader DSNs — engines are
      pooled per DSN, so datasets never share connections.
    - The Text-to-SQL pipeline receives the profile's metric synonyms and
      disambiguator vocabulary (Chinook defaults when the profile leaves
      them empty).
    - The retriever is wrapped in DatasetScopedRetriever so searches only
      return this dataset's corpus chunks.
    """
    cfg = pg_config
    introspector = (
        SchemaIntrospector(ttl_seconds=cfg.schema_cache_ttl)
        if cfg.enabled
        else None
    )

    text_to_sql: Optional[TextToSQLPipeline] = None
    if cfg.enabled:
        try:
            text_to_sql = await build_text_to_sql_pipeline(
                cfg=cfg,
                metric_synonyms=profile.metric_synonyms or None,
                concrete_disambiguators=(
                    profile.concrete_disambiguators or None
                ),
            )
        except Exception:
            # DB unreachable at startup: server still runs; tools report a
            # clean unavailable error.
            text_to_sql = None

    strategy_name = (
        retriever_strategy
        or os.getenv("MCP_RETRIEVAL_STRATEGY")
        or DEFAULT_RETRIEVAL_STRATEGY.value
    )
    retriever = await _build_retriever_for(cfg, strategy_name)
    if retriever is not None:
        _prime_bm25(retriever, profile.key)
        retriever = DatasetScopedRetriever(retriever, profile.key)

    from backend.src.datasets import profile_corpus_dir

    return DataLensMCPContext(
        pg_config=cfg if cfg.enabled else None,
        introspector=introspector,
        text_to_sql=text_to_sql,
        retriever=retriever,
        dataset=profile.key,
        corpus_dir=profile_corpus_dir(profile),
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

    Stage 13: this remains the Chinook/default-dataset entry point. Multi-
    dataset callers should use build_dataset_context() per profile.
    """
    cfg = pg_config or PostgresConfig.from_env()
    return await build_dataset_context(
        DATASET_PROFILES["chinook"],
        pg_config=cfg,
        retriever_strategy=retriever_strategy,
    )
