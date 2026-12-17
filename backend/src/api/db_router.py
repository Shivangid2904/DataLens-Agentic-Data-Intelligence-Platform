"""
backend/src/api/db_router.py
DataLens Stage 5 — Database API router

Endpoints:
  GET  /api/db/health  — PostgreSQL connectivity probe
  GET  /api/db/schema  — cached schema introspection result

POST /api/db/query is added in Wave 3 (SQL executor).
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.src.api.schemas import ErrorResponse
from backend.src.db.config import PostgresConfig
from backend.src.db.engine import get_admin_engine, probe_admin_connection
from backend.src.db.introspector import DatabaseSchema, SchemaIntrospector
from backend.src.db.sql_executor import (
    DatabaseConnectionError,
    DatabaseQueryError,
    QueryResult,
    QueryTimeoutError,
    execute_query,
)
from backend.src.db.sql_validator import SQLValidationError, SQLValidator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/db", tags=["Database"])


def _pg_config(request: Request) -> PostgresConfig | None:
    """Extract PostgresConfig from app state, returning None when absent."""
    return getattr(request.app.state, "pg_config", None)


def _introspector(request: Request) -> SchemaIntrospector | None:
    """Extract the SchemaIntrospector singleton from app state."""
    return getattr(request.app.state, "introspector", None)


def _unavailable(detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ErrorResponse(
            error="ServiceUnavailable",
            detail=detail,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        ).model_dump(),
    )


# ── GET /api/db/health ────────────────────────────────────────────────────────

@router.get(
    "/health",
    summary="PostgreSQL health probe",
    description=(
        "Runs a lightweight admin connection probe. "
        "Returns 200 when connected, 503 when unavailable or not configured."
    ),
    tags=["Database"],
)
async def db_health(request: Request) -> JSONResponse:
    cfg = _pg_config(request)
    if cfg is None or not cfg.enabled:
        return _unavailable("PostgreSQL is not configured.")

    result = await probe_admin_connection(cfg)

    if result["connected"]:
        payload: dict[str, Any] = {
            "status": "connected",
            "version": result["version"],
            "in_recovery": result["in_recovery"],
            "admin_dsn": cfg.admin_dsn_safe,
            "reader_configured": cfg.reader_dsn is not None,
        }
        return JSONResponse(status_code=status.HTTP_200_OK, content=payload)

    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ErrorResponse(
            error="DatabaseConnectionError",
            detail="PostgreSQL database is currently unavailable.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        ).model_dump(),
    )


# ── GET /api/db/schema ────────────────────────────────────────────────────────

@router.get(
    "/schema",
    response_model=DatabaseSchema,
    summary="Schema introspection",
    description=(
        "Returns the cached Pydantic schema model for the public schema. "
        "Re-queries PostgreSQL when the TTL has expired."
    ),
    tags=["Database"],
)
async def db_schema(request: Request) -> DatabaseSchema | JSONResponse:
    cfg = _pg_config(request)
    if cfg is None or not cfg.enabled:
        return _unavailable("PostgreSQL is not configured.")

    introspector = _introspector(request)
    if introspector is None:
        return _unavailable("Schema introspector not initialised.")

    try:
        engine = get_admin_engine(cfg)
        schema = await introspector.introspect(engine)
        return schema
    except Exception as exc:
        logger.error("Schema introspection failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(
                error="IntrospectionError",
                detail="Schema introspection is currently unavailable.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            ).model_dump(),
        )


# ── POST /api/db/query ────────────────────────────────────────────────────────


class DBQueryRequest(BaseModel):
    """Validated request payload for POST /api/db/query."""

    sql: str = Field(..., min_length=1, max_length=4000)


@router.post(
    "/query",
    response_model=QueryResult,
    summary="Execute a validated read-only SQL query",
    description=(
        "Parses and validates SQL via SQLGlot AST analysis, enforces a "
        "row cap and statement timeout, and executes through datalens_reader."
    ),
    tags=["Database"],
)
async def db_query(request: Request, body: DBQueryRequest) -> QueryResult | JSONResponse:
    cfg = _pg_config(request)
    if cfg is None or not cfg.enabled or not cfg.reader_dsn:
        return _unavailable("PostgreSQL read-only execution is not configured.")

    introspector = _introspector(request)
    if introspector is None:
        return _unavailable("Schema introspector not initialised.")

    try:
        admin_engine = get_admin_engine(cfg)
        schema = await introspector.introspect(admin_engine)
    except Exception as exc:
        logger.error("Schema lookup failed prior to SQL validation: %s", type(exc).__name__)
        return _unavailable("PostgreSQL database is currently unavailable.")

    validator = SQLValidator(
        known_tables=schema.table_names(),
        max_rows=cfg.max_result_rows,
        strict_mode=cfg.strict_mode,
    )

    try:
        return await execute_query(body.sql, cfg=cfg, validator=validator)
    except SQLValidationError as exc:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error=type(exc).__name__,
                detail=str(exc),
                status_code=status.HTTP_400_BAD_REQUEST,
            ).model_dump(),
        )
    except QueryTimeoutError as exc:
        return JSONResponse(
            status_code=status.HTTP_408_REQUEST_TIMEOUT,
            content=ErrorResponse(
                error="QueryTimeoutError",
                detail=str(exc),
                status_code=status.HTTP_408_REQUEST_TIMEOUT,
            ).model_dump(),
        )
    except DatabaseConnectionError as exc:
        return _unavailable(str(exc))
    except DatabaseQueryError as exc:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error="DatabaseQueryError",
                detail=str(exc),
                status_code=status.HTTP_400_BAD_REQUEST,
            ).model_dump(),
        )
    except Exception:
        logger.exception("Unexpected error in POST /api/db/query")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="InternalServerError",
                detail="An unexpected error occurred while executing the query.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ).model_dump(),
        )
