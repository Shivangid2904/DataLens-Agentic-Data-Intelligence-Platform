"""
backend/src/db/sql_executor.py
DataLens Stage 5 — Safe Read-Only SQL Executor (Wave 3)

Executes AST-validated SQL exclusively through the `datalens_reader` engine:
  1. Validates SQL via SQLValidator (raises SQLValidationError on violation).
  2. Enforces outer LIMIT <= max_result_rows without altering inner subqueries.
  3. Opens a reader AsyncSession and explicit transaction.
  4. Executes `SET TRANSACTION READ ONLY` as the first statement.
  5. Applies parameterized `statement_timeout` via `set_config(..., true)`.
  6. Executes the bounded query and fetches at most `max_result_rows` rows.
  7. Logs only privacy-safe metadata (UUID query_id, AST-redacted sql_hash,
     role, timing, row_count, status) — never raw SQL literals or row data.
  8. Sanitizes any database error before raising to callers.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Optional

from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlglot import exp

from backend.src.db.config import PostgresConfig
from backend.src.db.engine import get_reader_engine
from backend.src.db.sql_validator import (
    SQLValidator,
    UnsafeLimitError,
    compute_sql_hash,
)

logger = logging.getLogger(__name__)


# ── Exceptions ─────────────────────────────────────────────────────────────────


class QueryTimeoutError(Exception):
    """Raised when PostgreSQL cancels a query due to statement_timeout."""


class DatabaseConnectionError(Exception):
    """Raised when PostgreSQL is unavailable or unconfigured."""


class DatabaseQueryError(Exception):
    """Raised on sanitized runtime PostgreSQL query failures."""


# ── Result Model ───────────────────────────────────────────────────────────────


class QueryResult(BaseModel):
    """Structured result returned by execute_query()."""

    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_time_ms: float = 0.0
    sql_hash: str


# ── Helpers ────────────────────────────────────────────────────────────────────

_DSN_RE = re.compile(r"postgres(?:ql)?(?:\+\w+)?://[^\s\"']+", re.IGNORECASE)
_DETAIL_HINT_RE = re.compile(
    r"\b(?:DETAIL|HINT|CONTEXT|LINE \d+)\s*:.*", re.IGNORECASE | re.DOTALL
)
_SINGLE_QUOTED_RE = re.compile(r"'[^']*'")


def _enforce_limit(ast: exp.Expression, max_rows: int) -> tuple[str, Optional[int]]:
    """
    Enforce an outer row cap on a validated AST without modifying nested
    subquery/CTE limits.

    Returns `(bounded_sql, requested_limit)`.
    """
    bounded = ast.copy()
    limit_node = bounded.args.get("limit")
    requested: Optional[int] = None

    if limit_node is not None:
        expr = limit_node.expression
        if (
            expr is None
            or not isinstance(expr, exp.Literal)
            or expr.is_string
            or not expr.is_int
        ):
            raise UnsafeLimitError(
                "LIMIT clause must be a non-negative integer literal."
            )
        requested = int(expr.this)
        if requested < 0:
            raise UnsafeLimitError("LIMIT must be non-negative.")
        if requested > max_rows:
            bounded.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))
    else:
        bounded.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))

    return bounded.sql(dialect="postgres"), requested


def _serialize_cell(value: Any) -> Any:
    """Convert non-JSON-native database scalars into JSON-safe values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "<binary>"
    return str(value)


def _sanitise_db_error(exc: Exception) -> str:
    """
    Strip DSNs, credentials, DETAIL/HINT/CONTEXT sections, and literal values
    from a database error message.
    """
    msg = str(getattr(exc, "orig", exc))
    msg = _DSN_RE.sub("<dsn>", msg)
    msg = _DETAIL_HINT_RE.sub("", msg)
    msg = _SINGLE_QUOTED_RE.sub("'?'", msg)
    cleaned = " ".join(msg.split()).strip()
    return cleaned or "Database query execution failed."


def _is_timeout_error(exc: Exception) -> bool:
    orig = getattr(exc, "orig", exc)
    sqlstate = getattr(orig, "sqlstate", None) or getattr(exc, "sqlstate", None)
    if sqlstate == "57014":
        return True
    name = type(orig).__name__
    msg = str(orig).lower()
    return (
        "QueryCanceled" in name
        or "statement timeout" in msg
        or "canceling statement due to statement timeout" in msg
    )


def _is_connection_error(exc: Exception) -> bool:
    if isinstance(exc, (OSError, TimeoutError, InterfaceError, OperationalError)):
        return True
    orig = getattr(exc, "orig", exc)
    if isinstance(orig, (OSError, TimeoutError)):
        return True
    msg = str(orig).lower()
    return any(
        token in msg
        for token in (
            "connection refused",
            "connection closed",
            "could not connect",
            "connection does not exist",
            "network is unreachable",
            "server closed the connection",
        )
    )


def _log_execution(
    *,
    query_id: str,
    sql_hash: str,
    execution_time_ms: float,
    row_count: int,
    truncated: bool,
    status: str,
    error_type: Optional[str] = None,
) -> None:
    """
    Emit a structured, privacy-preserving execution audit log entry.
    Never logs raw SQL, SQL prefixes, literals, or result rows.
    """
    logger.info(
        "sql_execution query_id=%s sql_hash=%s role=datalens_reader "
        "execution_time_ms=%.2f row_count=%d truncated=%s status=%s error_type=%s",
        query_id,
        sql_hash,
        execution_time_ms,
        row_count,
        truncated,
        status,
        error_type or "none",
    )


# ── Public Execution Entry Point ───────────────────────────────────────────────


async def execute_query(
    sql: str,
    *,
    cfg: PostgresConfig,
    validator: SQLValidator,
    session_factory: Optional[async_sessionmaker[AsyncSession]] = None,
) -> QueryResult:
    """
    Validate and safely execute a read-only SQL query against PostgreSQL using
    the `datalens_reader` role.
    """
    if not cfg.enabled or not cfg.reader_dsn:
        if session_factory is None:
            raise DatabaseConnectionError(
                "Read-only PostgreSQL connection is not configured."
            )

    query_id = str(uuid.uuid4())
    ast, _ = validator.validate_ast(sql)
    sql_hash = compute_sql_hash(ast)
    bounded_sql, requested_limit = _enforce_limit(ast, cfg.max_result_rows)

    if session_factory is None:
        try:
            reader_engine = get_reader_engine(cfg)
        except RuntimeError as exc:
            raise DatabaseConnectionError(str(exc)) from exc
        session_factory = async_sessionmaker(
            reader_engine, expire_on_commit=False, autoflush=False
        )

    timeout_ms = str(cfg.query_timeout_seconds * 1000)
    t0 = time.perf_counter()

    try:
        async with session_factory() as session:
            async with session.begin():
                # 1. Explicit read-only transaction BEFORE any other statement
                await session.execute(text("SET TRANSACTION READ ONLY"))
                # 2. Parameterized transaction-local statement timeout
                await session.execute(
                    text("SELECT set_config('statement_timeout', :timeout_ms, true)"),
                    {"timeout_ms": timeout_ms},
                )
                # 3. Execute AST-validated, outer-bounded SQL
                result = await session.execute(text(bounded_sql))
                columns = list(result.keys())
                fetched = result.fetchmany(cfg.max_result_rows + 1)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rows = [
            [_serialize_cell(cell) for cell in row]
            for row in fetched[: cfg.max_result_rows]
        ]
        # Truncated if fetchmany saw > max_result_rows OR if an un-limited /
        # oversized-limit query filled the full max_result_rows ceiling.
        truncated = len(fetched) > cfg.max_result_rows or (
            len(rows) == cfg.max_result_rows
            and (requested_limit is None or requested_limit > cfg.max_result_rows)
        )

        _log_execution(
            query_id=query_id,
            sql_hash=sql_hash,
            execution_time_ms=elapsed_ms,
            row_count=len(rows),
            truncated=truncated,
            status="success",
        )

        return QueryResult(
            sql=bounded_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            execution_time_ms=elapsed_ms,
            sql_hash=sql_hash,
        )

    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if _is_timeout_error(exc):
            _log_execution(
                query_id=query_id,
                sql_hash=sql_hash,
                execution_time_ms=elapsed_ms,
                row_count=0,
                truncated=False,
                status="timeout",
                error_type="QueryTimeoutError",
            )
            raise QueryTimeoutError(
                f"Query exceeded the {cfg.query_timeout_seconds}s execution timeout."
            ) from exc

        if _is_connection_error(exc):
            _log_execution(
                query_id=query_id,
                sql_hash=sql_hash,
                execution_time_ms=elapsed_ms,
                row_count=0,
                truncated=False,
                status="connection_error",
                error_type="DatabaseConnectionError",
            )
            raise DatabaseConnectionError(
                "PostgreSQL database is currently unavailable."
            ) from exc

        if isinstance(exc, DBAPIError):
            _log_execution(
                query_id=query_id,
                sql_hash=sql_hash,
                execution_time_ms=elapsed_ms,
                row_count=0,
                truncated=False,
                status="query_error",
                error_type="DatabaseQueryError",
            )
            raise DatabaseQueryError(_sanitise_db_error(exc)) from exc

        _log_execution(
            query_id=query_id,
            sql_hash=sql_hash,
            execution_time_ms=elapsed_ms,
            row_count=0,
            truncated=False,
            status="error",
            error_type=type(exc).__name__,
        )
        raise DatabaseQueryError(_sanitise_db_error(exc)) from exc
