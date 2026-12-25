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
import os
import time
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.src.api.schemas import ErrorResponse
from backend.src.db.config import DEFAULT_DATASET
from backend.src.datasets import DATASET_PROFILES
from backend.src.graph.workflow import (
    _initial_state,
    build_datalens_graph,
    run_question,
)
from backend.src.mcp_servers.context import (
    DataLensMCPContext,
    build_dataset_context,
    build_default_context,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/datalens", tags=["DataLens"])

#: Stage 11 SSE tuning — heartbeat interval and overall query timeout.
#: Stage 18.2: the deadline is shared by the SSE stream AND the REST
#: endpoint so both surfaces enforce the same bound.
SSE_HEARTBEAT_SECONDS = 15.0
SSE_QUERY_TIMEOUT_SECONDS = 300.0

#: Serializes lazy service/graph construction across concurrent requests.
_init_lock = asyncio.Lock()


def _answer_composition_enabled() -> bool:
    """Stage 16 flag: DATALENS_ANSWER_COMPOSITION=0 disables the composer."""
    return os.getenv("DATALENS_ANSWER_COMPOSITION", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def _evidence_injection_enabled() -> bool:
    """Stage 16 flag: DATALENS_EVIDENCE_INJECTION=0 restores Stage 15 prompts."""
    return os.getenv("DATALENS_EVIDENCE_INJECTION", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def _semantic_verification_enabled() -> bool:
    """Stage 17.2 flag: DATALENS_SEMANTIC_VERIFICATION=1 enables semantic
    claim evaluation. Default disabled → Stage 16 behavior."""
    return os.getenv("DATALENS_SEMANTIC_VERIFICATION", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


class DataLensQueryRequest(BaseModel):
    """Validated request payload for POST /api/datalens/query."""

    question: str = Field(..., min_length=1, max_length=2000)
    conversation_context: Optional[str] = Field(default=None, max_length=4000)
    #: Stage 13 — target dataset. Optional; defaults to Chinook for backward
    #: compatibility. Unknown identifiers are rejected with HTTP 400.
    database: Optional[str] = Field(default=None, max_length=64)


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
    #: Stage 16 — evidence items selected for prompt injection and the
    #: rendered (labelled, untrusted) block actually sent to the LLM.
    selected_evidence: list[dict[str, Any]] = Field(default_factory=list)
    evidence_block: Optional[str] = None
    #: Stage 16 — verified, evidence-grounded answer (absent when the
    #: composer is disabled or fails; answer_summary remains the fallback).
    verified_answer: Optional[dict[str, Any]] = None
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
    #: Stage 17.4.2 — why the retry loop stopped early (e.g. repeated_sql),
    #: when it did. None on normal completion.
    retry_stop_reason: Optional[str] = None
    #: Stage 18.3 — request correlation ID (matches X-Request-ID header and
    #: server logs; SSE events carry the same value in their envelope).
    request_id: Optional[str] = None
    #: Stage 13 — dataset the query ran against.
    database: str = DEFAULT_DATASET


def _resolve_database(request: Request, database: Optional[str]) -> str:
    """
    Validate the requested dataset identifier.

    Returns the canonical dataset key. Unknown identifiers raise
    UnknownDatabaseError (mapped to HTTP 400 by the caller); known but
    unconfigured datasets are handled later as 503.
    """
    key = (database or DEFAULT_DATASET).strip().lower()
    if key not in DATASET_PROFILES:
        raise UnknownDatabaseError(key)
    return key


class UnknownDatabaseError(ValueError):
    """Raised when a request names a dataset DataLens does not know."""

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(f"Unknown database '{key}'.")


class DatabaseNotConfiguredError(RuntimeError):
    """Raised when a known dataset has no enabled PostgreSQL configuration."""

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(f"Database '{key}' is not configured.")


async def _get_context(
    request: Request, database: str = DEFAULT_DATASET
) -> DataLensMCPContext:
    """
    Return the cached DataLens context for `database`, building it lazily.

    Two modes:
      - Multi-dataset mode (app.state.datalens_contexts present, set by the
        FastAPI lifespan): one context per configured dataset.
      - Legacy single-context mode (tests / minimal apps): the original
        app.state.datalens_context via build_default_context, which always
        serves the default dataset.
    """
    contexts = getattr(request.app.state, "datalens_contexts", None)
    if contexts is None:
        if database != DEFAULT_DATASET:
            raise DatabaseNotConfiguredError(database)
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

    ctx = contexts.get(database)
    if ctx is not None:
        return ctx
    async with _init_lock:
        ctx = contexts.get(database)
        if ctx is None:
            configs = getattr(request.app.state, "pg_configs", None) or {}
            cfg = configs.get(database)
            if cfg is None or not cfg.enabled:
                raise DatabaseNotConfiguredError(database)
            ctx = await build_dataset_context(
                DATASET_PROFILES[database], pg_config=cfg
            )
            contexts[database] = ctx
    return ctx


async def _get_graph(
    request: Request,
    ctx: DataLensMCPContext,
    database: str = DEFAULT_DATASET,
):
    """Return the cached compiled graph for (database, context)."""
    graphs = getattr(request.app.state, "datalens_graphs", None)
    if graphs is None:
        graphs = {}
        request.app.state.datalens_graphs = graphs
    graph_keys = getattr(request.app.state, "datalens_graph_keys", None)
    if graph_keys is None:
        graph_keys = {}
        request.app.state.datalens_graph_keys = graph_keys

    graph = graphs.get(database)
    ctx_key = id(ctx.text_to_sql)
    composer_key = _answer_composition_enabled()
    inject_key = _evidence_injection_enabled()
    sem_key = _semantic_verification_enabled()
    cache_key = (ctx_key, composer_key, inject_key, sem_key)
    if graph is None or graph_keys.get(database) != cache_key:
        if ctx.text_to_sql is None:
            return None
        async with _init_lock:
            graph = graphs.get(database)
            if graph is None or graph_keys.get(database) != cache_key:
                composer = None
                semantic_evaluator = None
                if composer_key:
                    from backend.src.agents.answer import (
                        AnswerComposer,
                        LLMSemanticEvaluator,
                    )

                    composer = AnswerComposer(
                        llm=ctx.text_to_sql.generator.llm
                    )
                    if sem_key:
                        semantic_evaluator = LLMSemanticEvaluator(
                            llm=ctx.text_to_sql.generator.llm
                        )
                graph = build_datalens_graph(
                    ctx.text_to_sql,
                    retriever=ctx.retriever,
                    answer_composer=composer,
                    inject_evidence=inject_key,
                    semantic_evaluator=semantic_evaluator,
                )
                graphs[database] = graph
                graph_keys[database] = cache_key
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


def _dataset_error_response(exc: Exception) -> JSONResponse:
    """Map dataset resolution errors to the public error contract."""
    if isinstance(exc, UnknownDatabaseError):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error="UnknownDatabase",
                detail=str(exc),
                status_code=status.HTTP_400_BAD_REQUEST,
            ).model_dump(),
        )
    if isinstance(exc, DatabaseNotConfiguredError):
        return _unavailable(str(exc))
    raise exc


@router.post(
    "/query",
    response_model=DataLensQueryResponse,
    summary="Run the DataLens question workflow",
    description=(
        "Executes the Stage 9/10 LangGraph workflow: question analysis, "
        "knowledge retrieval, SQL generation with bounded correction, "
        "semantic verification, safe read-only execution, result "
        "verification, analytics, and chart specification. "
        "Stage 13: `database` selects the dataset (default: chinook)."
    ),
    tags=["DataLens"],
)
async def datalens_query(
    request: Request, body: DataLensQueryRequest
) -> DataLensQueryResponse | JSONResponse:
    try:
        database = _resolve_database(request, body.database)
        ctx = await _get_context(request, database)
    except (UnknownDatabaseError, DatabaseNotConfiguredError) as exc:
        return _dataset_error_response(exc)
    except Exception as exc:
        logger.warning("datalens context build failed: %s", type(exc).__name__)
        return _unavailable("DataLens services are currently unavailable.")

    if ctx.text_to_sql is None:
        return _unavailable(
            "The Text-to-SQL pipeline is not configured (PostgreSQL required)."
        )

    graph = await _get_graph(request, ctx, database)
    if graph is None:
        return _unavailable("The DataLens workflow is not configured.")

    # Stage 18.3 — reuse the observability middleware's request ID when
    # present so logs, the X-Request-ID header and this response correlate.
    request_id = getattr(request.state, "request_id", None) or str(
        uuid.uuid4()
    )
    logger.info(
        "datalens query started: %s database=%s question_len=%d",
        request_id,
        database,
        len(body.question or ""),
    )

    try:
        # Stage 18.2 — same overall deadline as the SSE stream. wait_for
        # cancels the graph task on timeout; no partial state is returned.
        response = await asyncio.wait_for(
            run_question(
                graph,
                body.question,
                conversation_context=body.conversation_context,
            ),
            timeout=SSE_QUERY_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.warning(
            "datalens query timed out: %s database=%s", request_id, database
        )
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content=ErrorResponse(
                error="TimeoutError",
                detail="The query exceeded the allowed execution time.",
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            ).model_dump(),
        )
    except Exception:
        logger.exception("datalens query failed: %s", request_id)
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
    payload.setdefault("database", database)
    payload["request_id"] = request_id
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
    database: str = DEFAULT_DATASET,
):
    """
    Drive `graph.astream(stream_mode="updates")` and yield sanitized SSE
    frames. Exactly one terminal event (completed|failed) is emitted unless
    the client disconnects first.
    """
    yield _sse(
        "query_started",
        request_id,
        {"question_len": len(body.question or ""), "database": database},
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
        payload.setdefault("database", database)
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
        database = _resolve_database(request, body.database)
        ctx = await _get_context(request, database)
    except (UnknownDatabaseError, DatabaseNotConfiguredError) as exc:
        return _dataset_error_response(exc)
    except Exception as exc:
        logger.warning("datalens stream context failed: %s", type(exc).__name__)
        return _unavailable("DataLens services are currently unavailable.")

    if ctx.text_to_sql is None:
        return _unavailable(
            "The Text-to-SQL pipeline is not configured (PostgreSQL required)."
        )

    graph = await _get_graph(request, ctx, database)
    if graph is None:
        return _unavailable("The DataLens workflow is not configured.")

    request_id = getattr(request.state, "request_id", None) or str(
        uuid.uuid4()
    )
    logger.info(
        "datalens stream started: %s database=%s question_len=%d",
        request_id,
        database,
        len(body.question or ""),
    )

    async def event_generator():
        async for frame in _stream_events(
            request, graph, body, request_id, database
        ):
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
