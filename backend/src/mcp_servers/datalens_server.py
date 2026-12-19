"""
backend/src/mcp_servers/datalens_server.py
DataLens Stage 8 — MCP tool server (official `mcp` Python SDK).

Exposes existing DataLens capabilities as typed MCP tools. Every tool is a
thin adapter over Stage 5/6/7 services — no logic is reimplemented here:

  Database (Stage 5):
    db_health               — admin connectivity probe (no credentials)
    list_tables             — introspected table catalog
    get_table_schema        — columns, PKs, FKs for one table
    validate_sql            — Stage 5 SQLValidator verdict, no execution
    execute_readonly_sql    — safe executor only (validator + reader role +
                              READ ONLY tx + row/timeout caps enforced there)

  Text-to-SQL (Stage 7):
    analyze_question        — Wave 1 schema-aware question understanding
    generate_sql            — Waves 2–7 pipeline; never executes SQL

  Retrieval (Stage 6):
    search_knowledge        — RetrieverService.search; chunks + provenance

Security contract:
  - No tool accepts connection strings or credentials.
  - SQL execution only via `execute_query` (AST validation inside, read-only
    transaction, datalens_reader role, row cap, statement timeout).
  - Tool arguments are typed; malformed input returns a structured error.
  - Error details are sanitized (sanitize_user_message) — no stack traces,
    DSNs, or provider internals are returned to the MCP client.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from mcp.server.mcpserver import MCPServer

from backend.src.agents.text_to_sql.sql_generator import sanitize_user_message
from backend.src.db.sql_executor import (
    DatabaseConnectionError,
    DatabaseQueryError,
    QueryTimeoutError,
    execute_query,
)
from backend.src.db.sql_validator import SQLValidationError
from backend.src.mcp_servers.context import (
    DataLensMCPContext,
    introspect_schema,
    validator_for_schema,
)

logger = logging.getLogger(__name__)

_SERVER_NAME = "datalens"
_SERVER_INSTRUCTIONS = (
    "DataLens read-only analytics tools: schema inspection, validated "
    "read-only SQL execution, natural-language Text-to-SQL, and document "
    "knowledge retrieval over the Chinook dataset."
)

_MAX_SQL_ARG = 8000
_MAX_QUESTION_ARG = 2000
_MAX_QUERY_ARG = 2000
_DEFAULT_TOP_K = 5
_MAX_TOP_K = 50


def _err(exc: BaseException, fallback: str = "Tool execution failed.") -> dict:
    """Structured, sanitized tool error — never leaks internals."""
    detail = sanitize_user_message(str(exc), fallback=fallback)
    return {"ok": False, "error": type(exc).__name__, "detail": detail}


def _unavailable(what: str) -> dict:
    return {
        "ok": False,
        "error": "ServiceUnavailable",
        "detail": f"{what} is not configured or unavailable.",
    }


def _require_text(value: str, field: str, max_len: int) -> Optional[dict]:
    if not isinstance(value, str) or not value.strip():
        return {
            "ok": False,
            "error": "InvalidArgument",
            "detail": f"'{field}' must be a non-empty string.",
        }
    if len(value) > max_len:
        return {
            "ok": False,
            "error": "InvalidArgument",
            "detail": f"'{field}' exceeds the maximum length of {max_len}.",
        }
    return None


def create_datalens_server(ctx: DataLensMCPContext) -> MCPServer:
    """Build the DataLens MCP server with tools bound to `ctx`."""
    server = MCPServer(
        name=_SERVER_NAME,
        title="DataLens",
        description=_SERVER_INSTRUCTIONS,
        instructions=_SERVER_INSTRUCTIONS,
        version="8.0.0",
    )

    # ── Database tools (Stage 5) ─────────────────────────────────────────

    @server.tool(
        name="db_health",
        description=(
            "Probe PostgreSQL connectivity. Returns connection status and "
            "server version only — never credentials or DSNs."
        ),
    )
    async def db_health() -> dict:
        if not ctx.db_enabled or ctx.pg_config is None:
            return _unavailable("PostgreSQL")
        try:
            from backend.src.db.engine import probe_admin_connection

            result = await probe_admin_connection(ctx.pg_config)
            return {
                "ok": True,
                "connected": result["connected"],
                "version": result.get("version"),
                "in_recovery": result.get("in_recovery"),
            }
        except Exception as exc:
            logger.warning("db_health failed: %s", type(exc).__name__)
            return _err(exc, "Database health probe failed.")

    @server.tool(
        name="list_tables",
        description=(
            "List tables in the introspected database schema with column "
            "counts and primary-key counts. Read-only catalog metadata."
        ),
    )
    async def list_tables() -> dict:
        try:
            schema = await introspect_schema(ctx)
            return {
                "ok": True,
                "database": schema.database,
                "tables": [
                    {
                        "name": t.table_name,
                        "columns": len(t.columns),
                        "primary_keys": len(t.primary_keys),
                        "foreign_keys": len(t.foreign_keys),
                    }
                    for t in schema.tables
                ],
            }
        except RuntimeError as exc:
            return _unavailable(str(exc))
        except Exception as exc:
            logger.warning("list_tables failed: %s", type(exc).__name__)
            return _err(exc, "Schema introspection failed.")

    @server.tool(
        name="get_table_schema",
        description=(
            "Return columns, data types, nullability, primary keys and "
            "foreign keys for a single table."
        ),
    )
    async def get_table_schema(table_name: str) -> dict:
        bad = _require_text(table_name, "table_name", 200)
        if bad:
            return bad
        try:
            schema = await introspect_schema(ctx)
            table = next(
                (
                    t
                    for t in schema.tables
                    if t.table_name.lower() == table_name.strip().lower()
                ),
                None,
            )
            if table is None:
                return {
                    "ok": False,
                    "error": "TableNotFound",
                    "detail": f"Table '{table_name.strip()}' is not in the schema.",
                }
            return {
                "ok": True,
                "table": table.model_dump(mode="json"),
            }
        except RuntimeError as exc:
            return _unavailable(str(exc))
        except Exception as exc:
            logger.warning("get_table_schema failed: %s", type(exc).__name__)
            return _err(exc, "Schema lookup failed.")

    @server.tool(
        name="validate_sql",
        description=(
            "Validate a SQL string with the Stage 5 SQLGlot validator "
            "(read-only SELECT/WITH only, table/column/FK grounding, "
            "function and limit policy). Does NOT execute the query."
        ),
    )
    async def validate_sql(sql: str) -> dict:
        bad = _require_text(sql, "sql", _MAX_SQL_ARG)
        if bad:
            return bad
        try:
            schema = await introspect_schema(ctx)
            if ctx.pg_config is None:
                return _unavailable("PostgreSQL")
            validator = validator_for_schema(schema, ctx.pg_config)
            outcome = validator.validate_result(sql)
            return {
                "ok": True,
                "is_valid": outcome.is_valid,
                "error_type": outcome.error_type,
                "rejection_reason": sanitize_user_message(
                    outcome.rejection_reason or "",
                    fallback="The SQL did not pass validation.",
                ),
                "normalized_sql": outcome.normalized_sql,
            }
        except RuntimeError as exc:
            return _unavailable(str(exc))
        except SQLValidationError as exc:
            return {
                "ok": True,
                "is_valid": False,
                "error_type": type(exc).__name__,
                "rejection_reason": sanitize_user_message(
                    str(exc), fallback="The SQL did not pass validation."
                ),
                "normalized_sql": None,
            }
        except Exception as exc:
            logger.warning("validate_sql failed: %s", type(exc).__name__)
            return _err(exc, "SQL validation failed.")

    @server.tool(
        name="execute_readonly_sql",
        description=(
            "Execute a SQL query through the DataLens safe executor: AST "
            "validation, READ ONLY transaction, datalens_reader role, row "
            "cap and statement timeout. Returns columns, rows and metadata."
        ),
    )
    async def execute_readonly_sql(sql: str) -> dict:
        bad = _require_text(sql, "sql", _MAX_SQL_ARG)
        if bad:
            return bad
        if not ctx.db_enabled or ctx.pg_config is None:
            return _unavailable("PostgreSQL read-only execution")
        if ctx.pg_config.reader_dsn is None:
            return _unavailable("PostgreSQL read-only role")
        try:
            schema = await introspect_schema(ctx)
            validator = validator_for_schema(schema, ctx.pg_config)
            result = await execute_query(
                sql, cfg=ctx.pg_config, validator=validator
            )
            return {
                "ok": True,
                "columns": result.columns,
                "rows": result.rows,
                "row_count": result.row_count,
                "truncated": result.truncated,
                "execution_time_ms": result.execution_time_ms,
                "sql_hash": result.sql_hash,
            }
        except SQLValidationError as exc:
            return {
                "ok": False,
                "error": type(exc).__name__,
                "detail": sanitize_user_message(
                    str(exc), fallback="The SQL did not pass validation."
                ),
            }
        except QueryTimeoutError as exc:
            return _err(exc, "Query timed out.")
        except (DatabaseConnectionError, DatabaseQueryError) as exc:
            logger.warning(
                "execute_readonly_sql db error: %s", type(exc).__name__
            )
            return _err(exc, "Query execution failed.")
        except Exception as exc:
            logger.warning(
                "execute_readonly_sql failed: %s", type(exc).__name__
            )
            return _err(exc, "Query execution failed.")

    # ── Text-to-SQL tools (Stage 7) ──────────────────────────────────────

    @server.tool(
        name="analyze_question",
        description=(
            "Analyze a natural-language question against the database "
            "schema (Wave 1): relevant tables/columns, detected operations, "
            "support status. Does not call the LLM or execute SQL."
        ),
    )
    async def analyze_question(question: str) -> dict:
        bad = _require_text(question, "question", _MAX_QUESTION_ARG)
        if bad:
            return bad
        if ctx.text_to_sql is None:
            return _unavailable("Text-to-SQL pipeline")
        try:
            result = await ctx.text_to_sql.analyzer.analyze(question)
            return {
                "ok": True,
                "question": result.question,
                "support_status": result.support_status.value,
                "is_ambiguous": result.is_ambiguous,
                "clarification_question": result.clarification_question,
                "relevant_tables": [
                    {
                        "table_name": t.table_name,
                        "score": t.score,
                        "matched_terms": t.matched_terms,
                        "is_bridge_table": t.is_bridge_table,
                    }
                    for t in result.relevant_tables
                ],
                "relevant_columns": [
                    f"{c.table_name}.{c.column_name}" for c in result.relevant_columns
                ],
                "detected_entities": result.detected_entities,
                "detected_metrics": result.detected_metrics,
                "required_operations": result.required_operations.model_dump(),
                "reasoning_summary": sanitize_user_message(
                    result.reasoning_summary, fallback="Analysis complete."
                ),
            }
        except Exception as exc:
            logger.warning("analyze_question failed: %s", type(exc).__name__)
            return _err(exc, "Question analysis failed.")

    @server.tool(
        name="generate_sql",
        description=(
            "Generate and validate a PostgreSQL SELECT for a natural-language "
            "question via the Stage 7 pipeline (bounded LLM correction, "
            "semantic verification). NEVER executes the generated SQL — "
            "use execute_readonly_sql separately if execution is needed."
        ),
    )
    async def generate_sql(question: str) -> dict:
        bad = _require_text(question, "question", _MAX_QUESTION_ARG)
        if bad:
            return bad
        if ctx.text_to_sql is None:
            return _unavailable("Text-to-SQL pipeline")
        try:
            result = await ctx.text_to_sql.generate(question)
            return {
                "ok": True,
                "status": result.status.value,
                "generated_sql": result.generated_sql,
                "explanation": sanitize_user_message(
                    result.explanation, fallback="SQL generation finished."
                ),
                "validation_status": result.validation_status.value,
                "validation_error": (
                    sanitize_user_message(result.validation_error, fallback="")
                    if result.validation_error
                    else None
                ),
                "relevant_tables": result.relevant_tables,
                "relevant_columns": result.relevant_columns,
                "attempts": result.attempts,
                "correction_attempted": result.correction_attempted,
                "provider": result.provider,
                "model": result.model,
                "duration_ms": result.duration_ms,
                "semantic_warnings": result.semantic_warnings,
                "attempts_log": [
                    a.model_dump(mode="json") for a in result.attempts_log
                ],
            }
        except Exception as exc:
            logger.warning("generate_sql failed: %s", type(exc).__name__)
            return _err(exc, "SQL generation failed.")

    # ── Retrieval tools (Stage 6) ────────────────────────────────────────

    @server.tool(
        name="search_knowledge",
        description=(
            "Search the document knowledge base via the configured Stage 6 "
            "retrieval strategy. Returns ranked chunks with document/source "
            "metadata for evidence-backed answers."
        ),
    )
    async def search_knowledge(
        query: str,
        top_k: int = _DEFAULT_TOP_K,
        doc_type: Optional[str] = None,
        table_name: Optional[str] = None,
        source: Optional[str] = None,
    ) -> dict:
        bad = _require_text(query, "query", _MAX_QUERY_ARG)
        if bad:
            return bad
        if ctx.retriever is None:
            return _unavailable("Document retriever")
        try:
            k = max(1, min(int(top_k), _MAX_TOP_K))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "InvalidArgument",
                "detail": f"'top_k' must be an integer between 1 and {_MAX_TOP_K}.",
            }
        try:
            hits = await ctx.retriever.search(
                query,
                top_k=k,
                doc_type=doc_type,
                table_name=table_name,
                source=source,
            )
            return {
                "ok": True,
                "query": query,
                "strategy": ctx.retriever.strategy.value,
                "results": [
                    {
                        "rank": h.rank,
                        "score": h.score,
                        "retriever": h.retriever,
                        "chunk_id": h.chunk.chunk_id,
                        "doc_id": h.chunk.doc_id,
                        "doc_type": h.chunk.doc_type.value
                        if hasattr(h.chunk.doc_type, "value")
                        else str(h.chunk.doc_type),
                        "source": h.chunk.source,
                        "content": h.chunk.content,
                        "tables": h.chunk.tables,
                        "columns": h.chunk.columns,
                        "metadata": h.chunk.metadata,
                    }
                    for h in hits
                ],
            }
        except Exception as exc:
            logger.warning("search_knowledge failed: %s", type(exc).__name__)
            return _err(exc, "Knowledge retrieval failed.")

    return server


def main() -> None:
    """stdio entry point: `python -m backend.src.mcp_servers.datalens_server`."""
    import asyncio

    from backend.src.mcp_servers.context import build_default_context

    async def _run() -> None:
        ctx = await build_default_context()
        server = create_datalens_server(ctx)
        await server.run_stdio_async()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
