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

import asyncio
import json
import logging
import time
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.src.api.schemas import ErrorResponse
from backend.src.graph.workflow import (
    _initial_state,
    build_datalens_graph,
    run_question,
)
from backend.src.mcp_servers.context import (
    DataLensMCPContext,
    build_default_context,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/datalens", tags=["DataLens"])

#: Stage 11 SSE tuning — heartbeat interval and overall query timeout.
SSE_HEARTBEAT_SECONDS = 15.0
SSE_QUERY_TIMEOUT_SECONDS = 300.0

#: Serializes lazy service/graph construction across concurrent requests.
_init_lock = asyncio.Lock()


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
    if ctx is not None:
        return ctx
    async with _init_lock:
        ctx = getattr(request.app.state, "datalens_context", None)
        if ctx is None:
            pg_cfg = getattr(request.app.state, "pg_config", None)
            ctx = await build_default_context(pg_config=pg_cfg)
            request.app.state.datalens_context = ctx
    return ctx


async def _get_graph(request: Request, ctx: DataLensMCPContext):
    """Return the cached compiled graph for the current context."""
    graph = getattr(request.app.state, "datalens_graph", None)
    ctx_key = id(ctx.text_to_sql)
    if graph is None or getattr(request.app.state, "datalens_graph_key", None) != ctx_key:
        if ctx.text_to_sql is None:
            return None
        async with _init_lock:
            graph = getattr(request.app.state, "datalens_graph", None)
            if getattr(request.app.state, "datalens_graph_key", None) != ctx_key:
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

    graph = await _get_graph(request, ctx)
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


# ── Stage 11: SSE streaming ──────────────────────────────────────────────────


def _sse(event_type: str, request_id: str, payload: dict) -> str:
    """Format one SSE frame with the shared envelope."""
    envelope = {"request_id": request_id, "type": event_type, "payload": payload}
    return f"event: {event_type}\ndata: {json.dumps(envelope, default=str)}\n\n"


#: GraphState.status values that represent a terminal node outcome. Any other
#: value (e.g. "pending") means the node finished its work successfully.
_TERMINAL_NODE_STATUSES = {
    "completed",
    "abstained",
    "generation_failed",
    "validation_failed",
    "semantic_failed",
    "execution_failed",
}


def _stage_payload(node: str, delta: dict) -> dict:
    """
    Curated stage payload — node name + attempt + real node outcome.

    Nodes return the full GraphState, so `delta["status"]` carries the
    workflow status after that node ran. Mid-pipeline nodes leave it
    "pending"; failure/terminal nodes set a terminal status. Reporting the
    real status lets clients distinguish a completed stage from the stage
    that actually failed (previously every stage looked "completed").
    """
    payload: dict[str, Any] = {"node": node, "status": "completed"}
    attempt = delta.get("attempt")
    if isinstance(attempt, int):
        payload["attempt"] = attempt
    node_status = delta.get("status")
    if isinstance(node_status, str) and node_status in _TERMINAL_NODE_STATUSES:
        payload["status"] = node_status
        if node_status not in {"completed", "abstained"}:
            error_message = delta.get("error_message")
            if isinstance(error_message, str) and error_message:
                payload["error_message"] = error_message
    return payload


def _result_ready_payload(execution: dict) -> dict:
    return {
        "row_count": execution.get("row_count", 0),
        "columns": execution.get("columns") or [],
        "truncated": bool(execution.get("truncated")),
    }


async def _stream_events(
    request: Request,
    graph,
    body: DataLensQueryRequest,
    request_id: str,
):
    """
    Drive `graph.astream(stream_mode="updates")` and yield sanitized SSE
    frames. Exactly one terminal event (completed|failed) is emitted unless
    the client disconnects first.
    """
    yield _sse(
        "query_started",
        request_id,
        {"question_len": len(body.question or "")},
    )

    stream = graph.astream(
        _initial_state(body.question, body.conversation_context),
        stream_mode="updates",
    )
    final_response: Optional[dict] = None
    deadline = time.monotonic() + SSE_QUERY_TIMEOUT_SECONDS
    heartbeat_every = SSE_HEARTBEAT_SECONDS
    next_beat = time.monotonic() + heartbeat_every
    anext_task: Optional[asyncio.Task] = None

    try:
        while True:
            # Overall query timeout.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                yield _sse(
                    "failed",
                    request_id,
                    {
                        "status": "timeout",
                        "error_message": (
                            "The query exceeded the allowed execution time."
                        ),
                    },
                )
                return

            # Client disconnect check.
            if await request.is_disconnected():
                logger.info("datalens stream disconnected: %s", request_id)
                return

            # Await next graph update OR heartbeat, whichever first.
            # The anext task persists across waits — it is never cancelled
            # by heartbeat/timeout slices (only by disconnect/finally).
            wait_slice = min(
                heartbeat_every, max(deadline - time.monotonic(), 0.001)
            )
            if anext_task is None:
                anext_task = asyncio.ensure_future(stream.__anext__())
            sleep_task = asyncio.ensure_future(asyncio.sleep(wait_slice))
            done, pending = await asyncio.wait(
                {anext_task, sleep_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            sleep_task.cancel()
            try:
                await sleep_task
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            if anext_task in done:
                task, anext_task = anext_task, None
                try:
                    chunk = task.result()
                except StopAsyncIteration:
                    break
                # Process the node update.
                for node, delta in (chunk or {}).items():
                    if not isinstance(delta, dict):
                        continue
                    yield _sse("stage", request_id, _stage_payload(node, delta))
                    if node == "execute":
                        execution = delta.get("execution")
                        if isinstance(execution, dict) and execution.get("row_count") is not None:
                            yield _sse(
                                "result_ready",
                                request_id,
                                _result_ready_payload(execution),
                            )
                    if node == "finalize":
                        response = delta.get("response")
                        if isinstance(response, dict):
                            final_response = response
                next_beat = time.monotonic() + heartbeat_every
            else:
                # sleep_task won → heartbeat interval elapsed.
                if time.monotonic() >= next_beat:
                    yield _sse("heartbeat", request_id, {})
                    next_beat = time.monotonic() + heartbeat_every

        # Stream exhausted.
        if final_response is None:
            yield _sse(
                "failed",
                request_id,
                {
                    "status": "error",
                    "error_message": "The workflow ended without a result.",
                },
            )
            return
        payload = {
            k: v for k, v in final_response.items() if v is not None
        }
        payload.setdefault("status", "completed")
        payload.setdefault("question", body.question)
        yield _sse("completed", request_id, payload)

    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("datalens stream failed: %s", request_id)
        try:
            yield _sse(
                "failed",
                request_id,
                {
                    "status": "error",
                    "error_message": "An unexpected error occurred.",
                },
            )
        except Exception:
            pass
    finally:
        if anext_task is not None and not anext_task.done():
            anext_task.cancel()
            try:
                await anext_task
            except (asyncio.CancelledError, Exception):
                pass
        try:
            await stream.aclose()
        except Exception:
            pass


@router.post(
    "/query/stream",
    summary="Stream the DataLens question workflow over SSE",
    description=(
        "Server-Sent Events variant of /api/datalens/query. Emits a "
        "sanitized event contract: query_started, stage, result_ready, "
        "completed, failed, heartbeat — each with request_id, type, payload."
    ),
    tags=["DataLens"],
)
async def datalens_query_stream(
    request: Request, body: DataLensQueryRequest
) -> Response:
    try:
        ctx = await _get_context(request)
    except Exception as exc:
        logger.warning("datalens stream context failed: %s", type(exc).__name__)
        return _unavailable("DataLens services are currently unavailable.")

    if ctx.text_to_sql is None:
        return _unavailable(
            "The Text-to-SQL pipeline is not configured (PostgreSQL required)."
        )

    graph = await _get_graph(request, ctx)
    if graph is None:
        return _unavailable("The DataLens workflow is not configured.")

    request_id = str(uuid.uuid4())
    logger.info(
        "datalens stream started: %s question_len=%d",
        request_id,
        len(body.question or ""),
    )

    async def event_generator():
        async for frame in _stream_events(request, graph, body, request_id):
            yield frame

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
