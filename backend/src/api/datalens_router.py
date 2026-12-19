"""
backend/src/api/datalens_router.py
DataLens Stage 10 Wave 4 — LangGraph query endpoint.

Exposes the Stage 9/10 workflow as a typed REST contract for Stage 11 SSE
and Stage 12 frontend consumption:

    POST /api/datalens/query
        {"question": "...", "conversation_context": "..."?}
    → DataLensQueryResponse
        status, generated_sql, columns/rows, analytics,
        result_verification, chart_spec, answer_summary, ...

The endpoint delegates entirely to the existing graph + services — it adds
no SQL, validation, or execution logic of its own. Services are assembled
once via the Stage 8 `build_default_context` and cached on app.state;
the compiled graph is cached alongside it.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.src.api.schemas import ErrorResponse
from backend.src.graph.workflow import build_datalens_graph, run_question
from backend.src.mcp_servers.context import (
    DataLensMCPContext,
    build_default_context,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/datalens", tags=["DataLens"])


class DataLensQueryRequest(BaseModel):
    """Validated request payload for POST /api/datalens/query."""

    question: str = Field(..., min_length=1, max_length=2000)
    conversation_context: Optional[str] = Field(default=None, max_length=4000)


class DataLensQueryResponse(BaseModel):
    """Structured response mirroring the graph's final payload."""

    status: str
    question: str
    generated_sql: Optional[str] = None
    explanation: Optional[str] = None
    attempts: int = 0
    attempts_log: list[dict[str, Any]] = Field(default_factory=list)
    semantic_warnings: list[str] = Field(default_factory=list)
    relevant_tables: list[str] = Field(default_factory=list)
    retrieved_evidence: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_time_ms: Optional[float] = None
    result_verification: Optional[dict[str, Any]] = None
    analytics: Optional[dict[str, Any]] = None
    chart_spec: Optional[dict[str, Any]] = None
    answer_summary: Optional[str] = None
    error_message: Optional[str] = None


async def _get_context(request: Request) -> DataLensMCPContext:
    """Return the cached DataLens context, building it lazily once."""
    ctx = getattr(request.app.state, "datalens_context", None)
    if ctx is None:
        pg_cfg = getattr(request.app.state, "pg_config", None)
        ctx = await build_default_context(pg_config=pg_cfg)
        request.app.state.datalens_context = ctx
    return ctx


def _get_graph(request: Request, ctx: DataLensMCPContext):
    """Return the cached compiled graph for the current context."""
    graph = getattr(request.app.state, "datalens_graph", None)
    ctx_key = id(ctx.text_to_sql)
    if graph is None or getattr(request.app.state, "datalens_graph_key", None) != ctx_key:
        if ctx.text_to_sql is None:
            return None
        graph = build_datalens_graph(
            ctx.text_to_sql, retriever=ctx.retriever
        )
        request.app.state.datalens_graph = graph
        request.app.state.datalens_graph_key = ctx_key
    return graph


def _unavailable(detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ErrorResponse(
            error="ServiceUnavailable",
            detail=detail,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        ).model_dump(),
    )


@router.post(
    "/query",
    response_model=DataLensQueryResponse,
    summary="Run the DataLens question workflow",
    description=(
        "Executes the Stage 9/10 LangGraph workflow: question analysis, "
        "knowledge retrieval, SQL generation with bounded correction, "
        "semantic verification, safe read-only execution, result "
        "verification, analytics, and chart specification."
    ),
    tags=["DataLens"],
)
async def datalens_query(
    request: Request, body: DataLensQueryRequest
) -> DataLensQueryResponse | JSONResponse:
    try:
        ctx = await _get_context(request)
    except Exception as exc:
        logger.warning("datalens context build failed: %s", type(exc).__name__)
        return _unavailable("DataLens services are currently unavailable.")

    if ctx.text_to_sql is None:
        return _unavailable(
            "The Text-to-SQL pipeline is not configured (PostgreSQL required)."
        )

    graph = _get_graph(request, ctx)
    if graph is None:
        return _unavailable("The DataLens workflow is not configured.")

    try:
        response = await run_question(
            graph,
            body.question,
            conversation_context=body.conversation_context,
        )
    except Exception:
        logger.exception("datalens query failed")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="InternalServerError",
                detail="An unexpected error occurred while processing the question.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ).model_dump(),
        )

    # Response is already sanitized by the graph; fill defaults defensively.
    payload = {k: v for k, v in response.items() if v is not None}
    payload.setdefault("status", "completed" if response.get("row_count") else "unknown")
    payload.setdefault("question", body.question)
    return DataLensQueryResponse(**payload)
