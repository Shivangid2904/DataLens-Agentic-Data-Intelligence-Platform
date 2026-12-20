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
from backend.src.db.config import DEFAULT_DATASET, PostgresConfig
from backend.src.db.engine import get_admin_engine, probe_admin_connection
from backend.src.db.introspector import DatabaseSchema, SchemaIntrospector
from backend.src.datasets import DATASET_PROFILES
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


def _resolve_dataset(database: str) -> str:
    """Validate a dataset identifier; unknown keys are caller errors."""
    key = (database or DEFAULT_DATASET).strip().lower()
    if key not in DATASET_PROFILES:
        raise ValueError(f"Unknown database '{key}'.")
    return key


def _pg_config(request: Request, database: str = DEFAULT_DATASET) -> PostgresConfig | None:
    """
    Extract the PostgresConfig for `database` from app state.

    Multi-dataset mode uses app.state.pg_configs (populated by the lifespan);
    legacy/test mode falls back to app.state.pg_config for the default
    dataset only.
    """
    configs = getattr(request.app.state, "pg_configs", None)
    if configs:
        return configs.get(database)
    if database == DEFAULT_DATASET:
        return getattr(request.app.state, "pg_config", None)
    return None


def _introspector(request: Request, database: str = DEFAULT_DATASET) -> SchemaIntrospector | None:
    """Extract the per-dataset SchemaIntrospector from app state."""
    introspectors = getattr(request.app.state, "db_introspectors", None)
    if introspectors:
        return introspectors.get(database)
    if database == DEFAULT_DATASET:
        return getattr(request.app.state, "introspector", None)
    return None


def _bad_request(detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=ErrorResponse(
            error="UnknownDatabase",
            detail=detail,
            status_code=status.HTTP_400_BAD_REQUEST,
        ).model_dump(),
    )


def _dataset_unavailable(request: Request, database: str) -> JSONResponse | None:
    """
    Return an error response when `database` is unknown or unconfigured,
    else None. Unknown identifiers → 400; known but unconfigured → 503.
    """
    try:
        key = _resolve_dataset(database)
    except ValueError as exc:
        return _bad_request(str(exc))
    cfg = _pg_config(request, key)
    if cfg is None or not cfg.enabled:
        return _unavailable(f"Database '{key}' is not configured.")
    return None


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
async def db_health(
    request: Request, database: str = DEFAULT_DATASET
) -> JSONResponse:
    err = _dataset_unavailable(request, database)
    if err is not None:
        return err
    key = _resolve_dataset(database)
    cfg = _pg_config(request, key)
    assert cfg is not None

    result = await probe_admin_connection(cfg)

    if result["connected"]:
        payload: dict[str, Any] = {
            "status": "connected",
            "database": key,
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
async def db_schema(
    request: Request, database: str = DEFAULT_DATASET
) -> DatabaseSchema | JSONResponse:
    err = _dataset_unavailable(request, database)
    if err is not None:
        return err
    key = _resolve_dataset(database)
    cfg = _pg_config(request, key)
    assert cfg is not None

    introspector = _introspector(request, key)
    if introspector is None:
        return _unavailable("Schema introspector not initialised.")

    try:
        engine = get_admin_engine(cfg)
        schema = await introspector.introspect(engine)
        schema.database = key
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
async def db_query(
    request: Request,
    body: DBQueryRequest,
    database: str = DEFAULT_DATASET,
) -> QueryResult | JSONResponse:
    err = _dataset_unavailable(request, database)
    if err is not None:
        return err
    key = _resolve_dataset(database)
    cfg = _pg_config(request, key)
    assert cfg is not None
    if not cfg.reader_dsn:
        return _unavailable("PostgreSQL read-only execution is not configured.")

    introspector = _introspector(request, key)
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
