"""
backend/src/graph/workflow.py
DataLens Stage 9 — LangGraph question-answering workflow.

Orchestrates the existing Stage 5–8 components; it does NOT reimplement
them:

    analyze ──► retrieve ──► generate ──► validate ──► semantic_verify
                  (Stage 6)   (Stage 7    (Stage 5   (Stage 7 Wave 7)
                              prompts +   focused    grain/join checks)
                              LLM)        validator)
                                   ▲          │            │
                                   │     retryable?   retryable?
                                   └──────────┴────────────┘
                                              │
                                         execute ──► finalize
                                       (Stage 5
                                        safe executor)

Security contract (identical to Stage 7's internal loop):
  - Every generated SQL passes the focused SQLValidator before semantic
    verification, and semantic ERROR diagnostics block execution.
  - Execution goes only through `execute_query` (AST re-validation, READ
    ONLY transaction, datalens_reader role, row cap, statement timeout).
  - Retries are bounded by LLMSettings.max_attempts (clamped <= 3) and only
    validator-retryable error types or semantic errors re-enter `generate`.
  - Retrieved chunks are stored as untrusted evidence data; they are never
    injected into prompts as instructions.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional, TypedDict

import sqlglot
from langgraph.graph import END, START, StateGraph

from backend.src.agents.answer import AnswerComposer, verify_answer
from backend.src.agents.llm.errors import LLMError
from backend.src.agents.text_to_sql.evidence_context import (
    DEFAULT_EVIDENCE_CONFIG,
    EvidencePromptConfig,
    build_evidence_context,
    filter_evidence_for_question,
)
from backend.src.agents.text_to_sql.prompts import (
    SQL_CORRECTION_SYSTEM_PROMPT,
    SQL_SYSTEM_PROMPT,
    build_correction_user_prompt,
    build_user_prompt,
)
from backend.src.agents.text_to_sql.schema_context import build_schema_context
from backend.src.agents.text_to_sql.semantic_verifier import (
    semantic_error_summary,
    verify_semantic_sql,
)
from backend.src.agents.text_to_sql.sql_generator import (
    is_retryable_validation_error,
    parse_llm_sql_payload,
    sanitize_user_message,
)
from backend.src.agents.text_to_sql.pipeline import TextToSQLPipeline
from backend.src.db.sql_executor import (
    DatabaseConnectionError,
    DatabaseQueryError,
    QueryTimeoutError,
    execute_query,
)
from backend.src.db.sql_validator import SQLValidationError
from backend.src.analytics.analyzer import analyze_result
from backend.src.analytics.chart_spec import (
    ChartSpec,
    ChartType,
    select_chart_spec,
    validate_chart_spec,
)
from backend.src.analytics.result_verification import verify_result

logger = logging.getLogger(__name__)

_MAX_EVIDENCE_CHARS = 500
_MAX_EVIDENCE_ITEMS = 5
_MAX_RESULT_PREVIEW_ROWS = 20


class GraphState(TypedDict, total=False):
    """Typed state carried through every graph transition."""

    question: str
    conversation_context: Optional[str]
    understanding: Any  # QuestionUnderstandingResult
    relevant_tables: list[str]
    schema_context: str
    retrieved_evidence: list[dict]
    evidence_block: Optional[str]
    selected_evidence: list[dict]
    attempt: int
    max_attempts: int
    sql: Optional[str]
    explanation: Optional[str]
    normalized_sql: Optional[str]
    provider: Optional[str]
    model: Optional[str]
    is_valid: bool
    validation_error_type: Optional[str]
    validation_error: Optional[str]
    semantic_errors: list[str]
    semantic_warnings: list[str]
    previous_sql: Optional[str]
    previous_error: Optional[str]
    attempts_log: list[dict]
    execution: Optional[dict]
    result_verification: Optional[dict]
    analytics: Optional[dict]
    chart_spec: Optional[dict]
    verified_answer: Optional[dict]
    status: str  # pending|abstained|generation_failed|validation_failed|
    #          semantic_failed|execution_failed|completed
    error_message: Optional[str]
    retry_stop_reason: Optional[str]  # why a further retry was prevented
    response: Optional[dict]
    _route: Optional[str]  # internal conditional-edge hint


def _sql_fingerprint(sql: Optional[str]) -> Optional[str]:
    """Canonical fingerprint used for retry-progress detection.

    Returns the sqlglot-canonical PostgreSQL serialization when the SQL
    parses as exactly one statement; otherwise a whitespace-collapsed
    lowercase fallback so byte-identical LLM repeats are still caught.
    Returns None for empty/non-string input so callers fail open to the
    existing retry behaviour.
    """
    if not isinstance(sql, str) or not sql.strip():
        return None
    try:
        statements = [
            stmt
            for stmt in sqlglot.parse(sql, dialect="postgres")
            if stmt is not None
        ]
        if len(statements) == 1:
            return statements[0].sql(dialect="postgres")
    except Exception:
        pass
    return " ".join(sql.split()).lower()


def _has_repeated_failure(
    attempts_log: list[dict],
    sql_key: Optional[str],
    error_type: Optional[str],
) -> bool:
    """True when an earlier logged attempt already failed with the same
    normalized SQL and the same error class.

    A repeat under those conditions cannot progress: at temperature 0
    the correction input is deterministic, so another identical failure
    is guaranteed. Changed SQL or a changed error class returns False
    and the retry proceeds exactly as before.
    """
    if sql_key is None or not error_type:
        return False
    for entry in attempts_log or []:
        if entry.get("error_type") != error_type:
            continue
        prior_sql = entry.get("sql")
        if prior_sql is None:
            continue
        if _sql_fingerprint(prior_sql) == sql_key:
            return True
    return False


def _initial_state(
    question: str, conversation_context: Optional[str] = None
) -> GraphState:
    return {
        "question": question if isinstance(question, str) else "",
        "conversation_context": conversation_context,
        "relevant_tables": [],
        "retrieved_evidence": [],
        "evidence_block": None,
        "selected_evidence": [],
        "attempt": 0,
        "max_attempts": 3,
        "semantic_errors": [],
        "semantic_warnings": [],
        "attempts_log": [],
        "verified_answer": None,
        "status": "pending",
    }


def build_datalens_graph(
    pipeline: TextToSQLPipeline,
    *,
    retriever=None,
    evidence_config: Optional[EvidencePromptConfig] = None,
    answer_composer: Optional[AnswerComposer] = None,
    inject_evidence: bool = True,
    semantic_evaluator=None,
):
    """
    Compile the DataLens question workflow.

    `pipeline` supplies the Stage 7 analyzer/generator/validator/schema and
    the Stage 5 executor config. `retriever` is an optional Stage 6
    RetrieverService; when absent the retrieve node records empty evidence.
    `evidence_config` tunes Stage 16 evidence selection/rendering; the
    default keeps prompts small for local CPU inference.
    `answer_composer` is optional: when provided, a compose_answer node runs
    after chart specification and attaches a verified_answer payload. When
    absent the workflow is byte-identical to Stage 15 behavior.
    `inject_evidence=False` disables Stage 16 prompt injection while still
    recording retrieved evidence — the Stage 15 ablation baseline.
    """
    llm = pipeline.generator.llm
    max_attempts = pipeline.llm_settings.max_attempts
    evidence_cfg = evidence_config or DEFAULT_EVIDENCE_CONFIG

    async def analyze(state: GraphState) -> GraphState:
        question = state["question"]
        if not question.strip():
            return {**state, "status": "abstained",
                    "error_message": "Question is empty."}
        try:
            understanding = await pipeline.analyzer.analyze(
                question,
                conversation_context=state.get("conversation_context"),
            )
        except Exception as exc:
            logger.warning("graph analyze failed: %s", type(exc).__name__)
            return {
                **state,
                "status": "generation_failed",
                "error_message": "Question analysis failed.",
            }
        supported = (
            understanding.support_status.value == "supported"
            and not understanding.is_ambiguous
        )
        tables = [t.table_name for t in understanding.relevant_tables]
        out = {
            **state,
            "understanding": understanding,
            "relevant_tables": tables,
            "schema_context": build_schema_context(
                understanding, pipeline.schema
            ),
        }
        if not supported:
            reason = sanitize_user_message(
                understanding.clarification_question
                or understanding.reasoning_summary
                or "The question is not supported by the available schema.",
                fallback="The question is not supported.",
            )
            out["status"] = "abstained"
            out["error_message"] = reason
        return out

    async def retrieve(state: GraphState) -> GraphState:
        evidence: list[dict] = []
        if retriever is not None:
            try:
                hits = await retriever.search(
                    state["question"], top_k=_MAX_EVIDENCE_ITEMS
                )
                for hit in hits[:_MAX_EVIDENCE_ITEMS]:
                    chunk = hit.chunk
                    evidence.append(
                        {
                            "rank": hit.rank,
                            "score": hit.score,
                            "retriever": hit.retriever,
                            "chunk_id": chunk.chunk_id,
                            "doc_id": chunk.doc_id,
                            "doc_type": getattr(chunk.doc_type, "value", str(chunk.doc_type)),
                            "source": chunk.source,
                            "content": chunk.content[:_MAX_EVIDENCE_CHARS],
                            "tables": chunk.tables,
                            "columns": chunk.columns,
                        }
                    )
            except Exception as exc:
                # Retrieval is best-effort evidence; never fail the graph.
                logger.warning(
                    "graph retrieval failed: %s", type(exc).__name__
                )
        # Stage 17.3 evidence hygiene: NL→SQL example chunks answer their
        # own questions; drop any whose SQL carries qualifiers (date
        # predicates, entity literals, mismatched LIMITs, unsupported
        # WHERE clauses) the user's question does not state. Retrieved
        # evidence is still recorded in full; only the prompt injection
        # set is filtered.
        prompt_evidence = (
            filter_evidence_for_question(evidence, state.get("question") or "")
            if inject_evidence
            else evidence
        )
        # Stage 16: select + render the prompt-ready evidence block once.
        # Empty evidence yields block="" → the Stage 15 prompt is preserved
        # byte-for-byte (see evidence_context.build_evidence_context).
        # inject_evidence=False keeps retrieval for the response but never
        # injects evidence into prompts (Stage 15 ablation baseline).
        ev_ctx = (
            build_evidence_context(prompt_evidence, config=evidence_cfg)
            if inject_evidence
            else None
        )
        return {
            **state,
            "retrieved_evidence": evidence,
            "evidence_block": (ev_ctx.block or None) if ev_ctx else None,
            "selected_evidence": (
                [dict(i) for i in ev_ctx.items] if ev_ctx else []
            ),
        }

    async def generate(state: GraphState) -> GraphState:
        attempt = state.get("attempt", 0) + 1
        question = state["question"]
        ctx = state.get("conversation_context")
        schema_context = state.get("schema_context", "")
        evidence_block = state.get("evidence_block") or None
        if attempt == 1:
            system_prompt = SQL_SYSTEM_PROMPT
            user_prompt = build_user_prompt(
                question, schema_context, ctx, evidence_block=evidence_block
            )
        else:
            system_prompt = SQL_CORRECTION_SYSTEM_PROMPT
            user_prompt = build_correction_user_prompt(
                question,
                schema_context,
                state.get("previous_sql") or "",
                state.get("previous_error") or "",
                ctx,
                evidence_block=evidence_block,
            )
        try:
            completion = llm.generate(
                system_prompt=system_prompt, user_prompt=user_prompt
            )
            sql, explanation = parse_llm_sql_payload(completion.text)
        except LLMError as exc:
            logger.warning("graph generation failed: %s", type(exc).__name__)
            return {
                **state,
                "attempt": attempt,
                "status": "generation_failed",
                "error_message": sanitize_user_message(
                    str(exc), fallback="SQL generation failed."
                ),
            }
        except Exception:
            logger.exception("graph generation unexpected error")
            return {
                **state,
                "attempt": attempt,
                "status": "generation_failed",
                "error_message": "SQL generation failed unexpectedly.",
            }
        return {
            **state,
            "attempt": attempt,
            "max_attempts": max_attempts,
            "sql": sql,
            "explanation": explanation,
            "provider": completion.provider,
            "model": completion.model,
        }

    def validate(state: GraphState) -> GraphState:
        understanding = state["understanding"]
        tables = state.get("relevant_tables") or [
            t.table_name for t in understanding.relevant_tables
        ]
        focused = pipeline.generator._focused_validator(tables)
        outcome = focused.validate_result(state["sql"] or "")
        log = list(state.get("attempts_log", []))
        if outcome.is_valid and outcome.normalized_sql:
            log.append(
                {
                    "attempt": state["attempt"],
                    "outcome": "validated",
                    "sql": state.get("sql"),
                }
            )
            return {
                **state,
                "attempts_log": log,
                "is_valid": True,
                "normalized_sql": outcome.normalized_sql,
                "validation_error_type": None,
                "validation_error": None,
            }
        error_type = outcome.error_type or "SQLValidationError"
        reason = sanitize_user_message(
            outcome.rejection_reason or "",
            fallback="The generated SQL did not pass validation.",
        )
        validation_error = f"{error_type}: {reason}"
        log.append(
            {
                "attempt": state["attempt"],
                "outcome": "validation_failed",
                "sql": state.get("sql"),
                "error_type": error_type,
                "validation_error": validation_error,
            }
        )
        out = {
            **state,
            "attempts_log": log,
            "is_valid": False,
            "validation_error_type": error_type,
            "validation_error": validation_error,
            "previous_sql": state.get("sql"),
            "previous_error": validation_error,
        }
        if (
            is_retryable_validation_error(error_type)
            and state["attempt"] < state.get("max_attempts", max_attempts)
        ):
            # Stage 17.4.2 P1: stop only when this exact normalized SQL
            # already failed with the same error class — a guaranteed
            # repeat. log[:-1] excludes the entry just appended.
            if _has_repeated_failure(
                log[:-1], _sql_fingerprint(state.get("sql")), error_type
            ):
                out["status"] = "validation_failed"
                out["error_message"] = validation_error
                out["retry_stop_reason"] = "repeated_sql"
                out["_route"] = "finalize"
            else:
                out["_route"] = "generate"
        else:
            out["status"] = "validation_failed"
            out["error_message"] = validation_error
            out["_route"] = "finalize"
        return out

    def semantic_verify(state: GraphState) -> GraphState:
        understanding = state["understanding"]
        diagnostics = verify_semantic_sql(
            state.get("sql") or "",
            understanding=understanding,
            question=state["question"],
            schema=pipeline.schema,
        )
        errors = [d for d in diagnostics if d.severity == "error"]
        warnings = [
            sanitize_user_message(d.message, fallback=d.code)
            for d in diagnostics
            if d.severity == "warning"
        ]
        log = list(state.get("attempts_log", []))
        out = {
            **state,
            "semantic_warnings": warnings,
            "attempts_log": log,
        }
        if not errors:
            # Mark the pending validated attempt as semantically clean.
            log[-1] = {**log[-1], "outcome": "success"} if log else {
                "attempt": state["attempt"], "outcome": "success",
                "sql": state.get("sql"),
            }
            out["attempts_log"] = log
            out["_route"] = "execute"
            return out
        semantic_msg = sanitize_user_message(
            semantic_error_summary(diagnostics),
            fallback="The generated SQL has a semantic issue.",
        )
        log.append(
            {
                "attempt": state["attempt"],
                "outcome": "semantic_failed",
                "sql": state.get("sql"),
                "error_type": "SemanticVerificationError",
                "validation_error": semantic_msg,
                "diagnostics": [
                    sanitize_user_message(d.message, fallback=d.code)
                    for d in diagnostics
                ],
            }
        )
        out["attempts_log"] = log
        out["semantic_errors"] = [d.message for d in errors]
        out["previous_sql"] = state.get("sql")
        out["previous_error"] = semantic_msg
        if state["attempt"] < state.get("max_attempts", max_attempts):
            # Stage 17.4.2 P1: same non-progressing-repeat guard as
            # `validate`, scoped to semantic-failure entries.
            if _has_repeated_failure(
                log[:-1],
                _sql_fingerprint(state.get("sql")),
                "SemanticVerificationError",
            ):
                out["status"] = "semantic_failed"
                out["error_message"] = semantic_msg
                out["retry_stop_reason"] = "repeated_sql_semantic"
                out["_route"] = "finalize"
            else:
                out["_route"] = "generate"
        else:
            out["status"] = "semantic_failed"
            out["error_message"] = semantic_msg
            out["_route"] = "finalize"
        return out

    async def execute(state: GraphState) -> GraphState:
        sql = state.get("normalized_sql") or state.get("sql") or ""
        try:
            result = await execute_query(
                sql, cfg=pipeline.cfg, validator=pipeline.validator
            )
        except SQLValidationError as exc:
            return {
                **state,
                "status": "execution_failed",
                "error_message": sanitize_user_message(
                    str(exc), fallback="The query failed validation."
                ),
            }
        except QueryTimeoutError:
            return {
                **state,
                "status": "execution_failed",
                "error_message": "Query execution timed out.",
            }
        except (DatabaseConnectionError, DatabaseQueryError) as exc:
            logger.warning(
                "graph execution db error: %s", type(exc).__name__
            )
            return {
                **state,
                "status": "execution_failed",
                "error_message": "Query execution failed.",
            }
        except Exception:
            logger.exception("graph execution unexpected error")
            return {
                **state,
                "status": "execution_failed",
                "error_message": "Query execution failed unexpectedly.",
            }
        return {
            **state,
            "execution": result.model_dump(mode="json"),
            "status": "completed",
        }

    # ── Stage 10 nodes: result verification → analytics → chart spec ────

    def verify_result_node(state: GraphState) -> GraphState:
        execution = state.get("execution") or {}
        understanding = state.get("understanding")
        relevant_columns = (
            [f"{c.table_name}.{c.column_name}" for c in understanding.relevant_columns]
            if understanding is not None
            else None
        )
        verification = verify_result(
            question=state["question"],
            columns=execution.get("columns") or [],
            rows=execution.get("rows") or [],
            truncated=bool(execution.get("truncated")),
            generated_sql=state.get("normalized_sql") or state.get("sql"),
            relevant_columns=relevant_columns,
        )
        return {**state, "result_verification": verification.model_dump(mode="json")}

    def analyze_results_node(state: GraphState) -> GraphState:
        execution = state.get("execution") or {}
        analytics = analyze_result(
            execution.get("columns") or [],
            execution.get("rows") or [],
            truncated=bool(execution.get("truncated")),
        )
        return {**state, "analytics": analytics.model_dump(mode="json")}

    def specify_chart_node(state: GraphState) -> GraphState:
        execution = state.get("execution") or {}
        columns = execution.get("columns") or []
        rows = execution.get("rows") or []
        analytics = analyze_result(
            columns, rows, truncated=bool(execution.get("truncated"))
        )
        spec = select_chart_spec(
            analytics,
            question=state["question"],
            columns=columns,
            rows=rows,
        )
        errors = validate_chart_spec(spec, columns)
        if errors:
            # Deterministic fallback: never emit an invalid spec.
            spec = ChartSpec(
                chart_type=ChartType.TABLE,
                title=state["question"].strip()[:120] or "Query results",
                data=[
                    {name: (row[i] if i < len(row) else None) for i, name in enumerate(columns)}
                    for row in rows[:500]
                ],
                max_points=500,
                truncated=bool(execution.get("truncated")),
                confidence=0.9,
                fallback_reason="chart spec validation failed: " + "; ".join(errors[:3]),
            )
        return {**state, "chart_spec": spec.model_dump(mode="json")}

    # ── Stage 16 node: evidence-grounded answer composition + verification ──

    def compose_answer_node(state: GraphState) -> GraphState:
        if answer_composer is None or state.get("status") != "completed":
            return state
        execution = state.get("execution") or {}
        try:
            draft = answer_composer.compose(
                question=state["question"],
                columns=execution.get("columns") or [],
                rows=execution.get("rows") or [],
                row_count=execution.get("row_count") or 0,
                truncated=bool(execution.get("truncated")),
                analytics=state.get("analytics"),
                evidence_items=state.get("selected_evidence") or [],
                conversation_context=state.get("conversation_context"),
            )
        except Exception:
            logger.exception("compose_answer node failed")
            return state
        if draft is None:
            return state
        if semantic_evaluator is not None:
            from backend.src.agents.answer.semantic_verifier import (
                verify_answer_semantic,
            )

            verified = verify_answer_semantic(
                draft,
                rows=execution.get("rows") or [],
                analytics=state.get("analytics"),
                evidence_items=state.get("selected_evidence") or [],
                evaluator=semantic_evaluator,
            )
        else:
            verified = verify_answer(
                draft,
                rows=execution.get("rows") or [],
                analytics=state.get("analytics"),
                evidence_items=state.get("selected_evidence") or [],
            )
        return {**state, "verified_answer": verified.model_dump(mode="json")}

    def _answer_summary(state: GraphState) -> str:
        execution = state.get("execution") or {}
        status = state.get("status", "pending")
        if status != "completed":
            return state.get("error_message") or f"Query ended with status '{status}'."
        row_count = execution.get("row_count", 0)
        truncated = " (truncated)" if execution.get("truncated") else ""
        base = f"Returned {row_count} row(s){truncated}."
        verification = state.get("result_verification") or {}
        warnings = [
            d["code"] for d in verification.get("diagnostics", [])
            if d.get("severity") == "warning"
        ]
        if verification.get("is_empty"):
            base += " The result set is empty; this may be legitimate."
        if warnings:
            base += f" Verification warnings: {', '.join(sorted(set(warnings)))}."
        chart = state.get("chart_spec") or {}
        if chart.get("chart_type") and chart["chart_type"] != "table":
            base += f" Suggested visualization: {chart['chart_type']}."
        return base

    def finalize(state: GraphState) -> GraphState:
        status = state.get("status", "pending")
        execution = state.get("execution") or {}
        response = {
            "status": status,
            "question": state["question"],
            "generated_sql": state.get("normalized_sql")
            or state.get("sql"),
            "explanation": state.get("explanation"),
            "attempts": state.get("attempt", 0),
            "attempts_log": state.get("attempts_log", []),
            "semantic_warnings": state.get("semantic_warnings", []),
            "relevant_tables": state.get("relevant_tables", []),
            "retrieved_evidence": state.get("retrieved_evidence", []),
            "selected_evidence": state.get("selected_evidence", []),
            "evidence_block": state.get("evidence_block"),
            "columns": execution.get("columns", []),
            "rows": (execution.get("rows") or [])[
                :_MAX_RESULT_PREVIEW_ROWS
            ],
            "row_count": execution.get("row_count", 0),
            "truncated": execution.get("truncated", False),
            "execution_time_ms": execution.get("execution_time_ms"),
            "result_verification": state.get("result_verification"),
            "analytics": state.get("analytics"),
            "chart_spec": state.get("chart_spec"),
            "verified_answer": state.get("verified_answer"),
            "answer_summary": _answer_summary(state),
            "error_message": state.get("error_message"),
            "retry_stop_reason": state.get("retry_stop_reason"),
        }
        return {**state, "response": response}

    # ── Graph wiring ─────────────────────────────────────────────────────
    graph = StateGraph(GraphState)
    graph.add_node("analyze", analyze)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("validate", validate)
    graph.add_node("semantic_verify", semantic_verify)
    graph.add_node("execute", execute)
    graph.add_node("verify_result", verify_result_node)
    graph.add_node("analyze_results", analyze_results_node)
    graph.add_node("specify_chart", specify_chart_node)
    graph.add_node("compose_answer", compose_answer_node)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "analyze")

    def after_analyze(state: GraphState) -> str:
        return "retrieve" if state.get("status") == "pending" else "finalize"

    def after_validate(state: GraphState) -> str:
        if state.get("is_valid"):
            return "semantic_verify"
        return state.get("_route", "finalize")

    def after_semantic(state: GraphState) -> str:
        return state.get("_route", "finalize")

    graph.add_conditional_edges(
        "analyze", after_analyze, ["retrieve", "finalize"]
    )
    graph.add_edge("retrieve", "generate")

    def after_generate(state: GraphState) -> str:
        return "validate" if state.get("status") == "pending" else "finalize"
    graph.add_conditional_edges(
        "generate", after_generate, ["validate", "finalize"]
    )
    graph.add_conditional_edges(
        "validate", after_validate, ["semantic_verify", "generate", "finalize"]
    )
    graph.add_conditional_edges(
        "semantic_verify", after_semantic, ["execute", "generate", "finalize"]
    )
    def after_execute(state: GraphState) -> str:
        # Stage 10 analytics/verification/chart nodes only run on successful
        # execution; failures finalize directly (F1 audit fix).
        return "verify_result" if state.get("status") == "completed" else "finalize"

    graph.add_conditional_edges(
        "execute", after_execute, ["verify_result", "finalize"]
    )
    graph.add_edge("verify_result", "analyze_results")
    graph.add_edge("analyze_results", "specify_chart")
    graph.add_edge("specify_chart", "compose_answer")
    graph.add_edge("compose_answer", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()


async def run_question(
    graph,
    question: str,
    *,
    conversation_context: Optional[str] = None,
) -> dict:
    """Run the compiled graph for one question; return the final response."""
    final_state = await graph.ainvoke(
        _initial_state(question, conversation_context)
    )
    return final_state.get("response") or {}


__all__ = ["GraphState", "build_datalens_graph", "run_question"]
