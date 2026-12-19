"""
backend/src/agents/text_to_sql/sql_generator.py
DataLens Stage 7 — LLM SQL generation (Wave 2) with schema grounding (Wave 3).

Flow: question + Wave 1 understanding -> focused schema context -> LLM ->
SQLGlot validation, including column and foreign-key checks when a schema is
available. Wave 4 adds a bounded correction loop: retryable validation
failures are fed back to the LLM (sanitized) for up to `max_attempts` total
generation calls. This module does not execute SQL.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Optional

from backend.src.agents.llm.base import LLMProvider
from backend.src.agents.llm.errors import LLMError, LLMResponseError
from backend.src.agents.text_to_sql.prompts import (
    SQL_CORRECTION_SYSTEM_PROMPT,
    SQL_SYSTEM_PROMPT,
    build_correction_user_prompt,
    build_user_prompt,
)
from backend.src.agents.text_to_sql.question_understanding import SchemaAwareQuestionAnalyzer
from backend.src.agents.text_to_sql.schema_context import build_schema_context
from backend.src.agents.text_to_sql.semantic_verifier import (
    semantic_error_summary,
    verify_semantic_sql,
)
from backend.src.agents.text_to_sql.schemas import (
    QuestionUnderstandingResult,
    SQLAttemptRecord,
    SQLCheckStatus,
    SQLGenerationResult,
    SQLGenerationStatus,
    SchemaSupportStatus,
)
from backend.src.db.introspector import DatabaseSchema
from backend.src.db.sql_validator import SQLValidator

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_PATH_RE = re.compile(r"([A-Za-z]:\\|/(?:home|Users|usr|var|tmp|opt)/)\S+")
_UNC_RE = re.compile(r"\\\\[^\s]+")
_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|password|secret|token|authorization)\b\s*[:=]\s*\S+"
)
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api[_-]?key|access[_-]?token|token|password|secret)=)[^&\s]+"
)
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-+/=]+")
_USERINFO_RE = re.compile(r"(?i)\b[\w.+-]{1,64}:[^:@\s/]{1,128}@[\w.-]+")
_KEY_RE = re.compile(r"(?i)\b(?:sk|pk|rk|ak)-[A-Za-z0-9]{8,}\b")
_DSN_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://\S+")
_MAX_SQL_CHARS = 8000
_MAX_EXPLANATION_CHARS = 400
_DEFAULT_EXPLANATION = "Generated a single read-only PostgreSQL SELECT from the supplied schema."
MAX_TOTAL_ATTEMPTS = 3

# Validator error types that are structural SQL-generation problems the model
# can safely correct. Everything else fails closed: unknown tables, dangerous
# functions, DML/DDL, multiple statements, schema violations, and any
# unrecognized error type are never retried.
_RETRYABLE_VALIDATION_ERRORS = frozenset(
    {
        "SQLParseError",
        "UnknownColumnError",
        "AmbiguousColumnError",
        "InvalidRelationshipError",
        "UnsafeLimitError",
    }
)


def is_retryable_validation_error(error_type: Optional[str]) -> bool:
    """Return True only for validator error types safe to feed back for correction."""
    return error_type in _RETRYABLE_VALIDATION_ERRORS


def _clamp_max_attempts(value: object) -> int:
    """Clamp the configured attempt limit to the hard maximum of 3."""
    try:
        attempts = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return MAX_TOTAL_ATTEMPTS
    return max(1, min(MAX_TOTAL_ATTEMPTS, attempts))


def sanitize_user_message(message: str, *, fallback: str) -> str:
    """Remove paths, DSNs, and credential-like fragments from a caller-facing string."""
    if not message:
        return fallback
    text = " ".join(message.split())
    if "Traceback" in text or 'File "' in text:
        return fallback
    text = _UNC_RE.sub("[path]", text)
    text = _PATH_RE.sub("[path]", text)
    text = _QUERY_SECRET_RE.sub(r"\1[redacted]", text)
    text = _SECRET_RE.sub(lambda match: f"{match.group(1)}=[redacted]", text)
    text = _BEARER_RE.sub("Bearer [redacted]", text)
    text = _KEY_RE.sub("[redacted-key]", text)
    text = _DSN_RE.sub("[redacted-url]", text)
    text = _USERINFO_RE.sub("[redacted-credentials]", text)
    if len(text) > 300:
        text = text[:300].rstrip() + "..."
    return text or fallback


def parse_llm_sql_payload(text: str) -> tuple[str, str]:
    """Extract `sql` and `explanation` from the model's JSON object."""
    raw = (text or "").strip()
    fenced = _FENCE_RE.search(raw)
    if fenced:
        raw = fenced.group(1).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        raise LLMResponseError("The language model response was not valid JSON.")
    try:
        payload = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMResponseError("The language model response was not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise LLMResponseError("The language model response was not a JSON object.")
    sql = payload.get("sql")
    if not isinstance(sql, str) or not sql.strip():
        raise LLMResponseError("The language model response did not contain SQL.")
    sql = sql.strip()
    if len(sql) > _MAX_SQL_CHARS:
        raise LLMResponseError("The language model response was too large.")
    explanation = payload.get("explanation", _DEFAULT_EXPLANATION)
    if not isinstance(explanation, str) or not explanation.strip():
        explanation = _DEFAULT_EXPLANATION
    explanation = sanitize_user_message(explanation, fallback=_DEFAULT_EXPLANATION)
    if len(explanation) > _MAX_EXPLANATION_CHARS:
        explanation = explanation[:_MAX_EXPLANATION_CHARS].rstrip()
    return sql, explanation


class SQLGenerator:
    """
    Generate one PostgreSQL SELECT from a natural-language question.

    `llm` and `validator` are injected. `analyzer` is optional and is used only
    by `generate_from_question`.
    """

    def __init__(
        self,
        *,
        llm: LLMProvider,
        validator: SQLValidator,
        analyzer: Optional[SchemaAwareQuestionAnalyzer] = None,
        schema: Optional[DatabaseSchema] = None,
        max_attempts: int = MAX_TOTAL_ATTEMPTS,
    ) -> None:
        self.llm = llm
        self.validator = validator
        self.analyzer = analyzer
        self.schema = schema
        self.max_attempts = _clamp_max_attempts(max_attempts)

    async def generate_from_question(
        self,
        question: str,
        *,
        conversation_context: Optional[str] = None,
    ) -> SQLGenerationResult:
        """Run Wave 1 analysis, then generate SQL. Does not execute SQL."""
        if self.analyzer is None:
            return self._result(
                question=question if isinstance(question, str) else "",
                status=SQLGenerationStatus.GENERATION_FAILED,
                explanation="Question analyzer is not configured.",
                started=time.perf_counter(),
                attempts=0,
            )
        try:
            understanding = await self.analyzer.analyze(
                question,
                conversation_context=conversation_context,
            )
        except Exception as exc:
            logger.exception("Question analysis failed (%s)", type(exc).__name__)
            return self._result(
                question=question if isinstance(question, str) else "",
                status=SQLGenerationStatus.GENERATION_FAILED,
                explanation="SQL generation failed because the question could not be analyzed.",
                started=time.perf_counter(),
                attempts=0,
            )
        return await asyncio.to_thread(
            self.generate,
            question,
            understanding,
            conversation_context=conversation_context,
        )

    def generate(
        self,
        question: str,
        understanding: QuestionUnderstandingResult,
        *,
        conversation_context: Optional[str] = None,
    ) -> SQLGenerationResult:
        """
        Generate and validate SQL for an already-analyzed question.

        Ambiguous, unsupported, and invalid questions are returned without
        calling the language model. Validation uses the injected SQLValidator.
        """
        started = time.perf_counter()
        original = question.strip() if isinstance(question, str) else ""
        tables = [table.table_name for table in understanding.relevant_tables]
        columns = [
            f"{column.table_name}.{column.column_name}"
            for column in understanding.relevant_columns
        ]

        if not isinstance(question, str) or not question.strip():
            return self._result(
                question=original,
                status=SQLGenerationStatus.INVALID,
                explanation="Question is empty.",
                started=started,
                attempts=0,
                tables=tables,
                columns=columns,
            )

        early = self._early_status(understanding)
        if early is not None:
            status, explanation = early
            return self._result(
                question=original,
                status=status,
                explanation=explanation,
                started=started,
                attempts=0,
                tables=tables,
                columns=columns,
            )

        if not understanding.relevant_tables:
            return self._result(
                question=original,
                status=SQLGenerationStatus.GENERATION_FAILED,
                explanation="Schema context is missing.",
                started=started,
                attempts=0,
                tables=tables,
                columns=columns,
            )

        schema_context = build_schema_context(understanding, self._database_schema())
        focused_validator = self._focused_validator(tables)
        correction_attempted = False
        previous_sql = ""
        previous_error = ""
        attempts_log: list[SQLAttemptRecord] = []

        for attempt in range(1, self.max_attempts + 1):
            if attempt == 1:
                system_prompt = SQL_SYSTEM_PROMPT
                user_prompt = build_user_prompt(original, schema_context, conversation_context)
            else:
                correction_attempted = True
                system_prompt = SQL_CORRECTION_SYSTEM_PROMPT
                user_prompt = build_correction_user_prompt(
                    original,
                    schema_context,
                    previous_sql,
                    previous_error,
                    conversation_context,
                )

            try:
                completion = self.llm.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
                sql, explanation = parse_llm_sql_payload(completion.text)
            except LLMError as exc:
                logger.warning("SQL generation failed (%s)", type(exc).__name__)
                attempts_log.append(
                    SQLAttemptRecord(
                        attempt=attempt,
                        outcome="provider_error",
                        error_type=type(exc).__name__,
                    )
                )
                return self._result(
                    question=original,
                    status=SQLGenerationStatus.GENERATION_FAILED,
                    explanation=sanitize_user_message(
                        str(exc),
                        fallback="SQL generation failed.",
                    ),
                    started=started,
                    attempts=attempt,
                    tables=tables,
                    columns=columns,
                    correction_attempted=correction_attempted,
                    attempts_log=attempts_log,
                )
            except Exception as exc:
                logger.exception("Unexpected SQL generation error (%s)", type(exc).__name__)
                attempts_log.append(
                    SQLAttemptRecord(
                        attempt=attempt,
                        outcome="provider_error",
                        error_type=type(exc).__name__,
                    )
                )
                return self._result(
                    question=original,
                    status=SQLGenerationStatus.GENERATION_FAILED,
                    explanation="SQL generation failed because the language model returned an unexpected error.",
                    started=started,
                    attempts=attempt,
                    tables=tables,
                    columns=columns,
                    correction_attempted=correction_attempted,
                    attempts_log=attempts_log,
                )

            validation = focused_validator.validate_result(sql)
            if validation.is_valid and validation.normalized_sql:
                # Wave 7: lightweight semantic verification on validator-
                # accepted SQL. Errors feed the same bounded correction loop;
                # warnings are advisory only and never block success.
                diagnostics = verify_semantic_sql(
                    sql,
                    understanding=understanding,
                    question=original,
                    schema=self._database_schema(),
                )
                semantic_errors = [d for d in diagnostics if d.severity == "error"]
                semantic_warnings = [
                    sanitize_user_message(d.message, fallback=d.code)
                    for d in diagnostics
                    if d.severity == "warning"
                ]
                if not semantic_errors:
                    attempts_log.append(
                        SQLAttemptRecord(
                            attempt=attempt,
                            outcome="success",
                            sql=sql,
                            diagnostics=semantic_warnings,
                        )
                    )
                    return self._result(
                        question=original,
                        status=SQLGenerationStatus.SUCCESS,
                        explanation=explanation,
                        started=started,
                        attempts=attempt,
                        tables=tables,
                        columns=columns,
                        generated_sql=validation.normalized_sql,
                        validation_status=SQLCheckStatus.VALID,
                        provider=completion.provider,
                        model=completion.model,
                        correction_attempted=correction_attempted,
                        attempts_log=attempts_log,
                        semantic_warnings=semantic_warnings,
                    )

                semantic_msg = sanitize_user_message(
                    semantic_error_summary(diagnostics),
                    fallback="The generated SQL has a semantic issue.",
                )
                attempts_log.append(
                    SQLAttemptRecord(
                        attempt=attempt,
                        outcome="semantic_failed",
                        sql=sql,
                        error_type="SemanticVerificationError",
                        validation_error=semantic_msg,
                        diagnostics=[
                            sanitize_user_message(d.message, fallback=d.code)
                            for d in diagnostics
                        ],
                    )
                )
                if attempt >= self.max_attempts:
                    return self._result(
                        question=original,
                        status=SQLGenerationStatus.VALIDATION_FAILED,
                        explanation=explanation,
                        started=started,
                        attempts=attempt,
                        tables=tables,
                        columns=columns,
                        generated_sql=sql,
                        validation_status=SQLCheckStatus.INVALID,
                        validation_error=semantic_msg,
                        provider=completion.provider,
                        model=completion.model,
                        correction_attempted=correction_attempted,
                        attempts_log=attempts_log,
                    )
                previous_sql = sql
                previous_error = semantic_msg
                continue

            logger.info(
                "Generated SQL failed validation (%s)",
                validation.error_type or "SQLValidationError",
            )
            reason = sanitize_user_message(
                validation.rejection_reason or "",
                fallback="The generated SQL did not pass validation.",
            )
            error_type = validation.error_type or "SQLValidationError"
            validation_error = f"{error_type}: {reason}"

            if attempt >= self.max_attempts or not is_retryable_validation_error(error_type):
                attempts_log.append(
                    SQLAttemptRecord(
                        attempt=attempt,
                        outcome="validation_failed",
                        sql=sql,
                        error_type=error_type,
                        validation_error=validation_error,
                    )
                )
                return self._result(
                    question=original,
                    status=SQLGenerationStatus.VALIDATION_FAILED,
                    explanation=explanation,
                    started=started,
                    attempts=attempt,
                    tables=tables,
                    columns=columns,
                    generated_sql=sql,
                    validation_status=SQLCheckStatus.INVALID,
                    validation_error=validation_error,
                    provider=completion.provider,
                    model=completion.model,
                    correction_attempted=correction_attempted,
                    attempts_log=attempts_log,
                )

            # Retryable structural error: record the failed attempt, then feed
            # sanitized feedback back to the model for one bounded correction.
            attempts_log.append(
                SQLAttemptRecord(
                    attempt=attempt,
                    outcome="validation_failed",
                    sql=sql,
                    error_type=error_type,
                    validation_error=validation_error,
                )
            )
            previous_sql = sql
            previous_error = validation_error

    def _focused_validator(self, table_names: list[str]) -> SQLValidator:
        """
        Reuse SQLValidator with the Wave 1 table set.

        The allowlist is the intersection of those tables and the injected
        validator's known tables, so generation cannot widen database access.
        """
        allowed = {
            name.strip().lower()
            for name in table_names
            if name and name.strip().lower() in self.validator.known_tables
        }
        known_columns, foreign_keys = self._grounding_catalog(allowed)
        return SQLValidator(
            known_tables=allowed,
            max_rows=self.validator.max_rows,
            strict_mode=self.validator.strict_mode,
            known_columns=known_columns,
            foreign_keys=foreign_keys,
        )

    def _database_schema(self) -> Optional[DatabaseSchema]:
        if self.schema is not None:
            return self.schema
        if self.analyzer is not None:
            return self.analyzer.schema
        return None

    def _grounding_catalog(
        self,
        allowed: set[str],
    ) -> tuple[Optional[dict[str, list[str]]], Optional[list[tuple[str, str, str, str]]]]:
        """
        Column and foreign-key catalog for the focused tables.

        Returns `(None, None)` when no schema is available so callers that only
        have a table allowlist keep the previous validation behavior.
        """
        schema = self._database_schema()
        if schema is None and self.validator.known_columns is None:
            return None, None

        columns: dict[str, list[str]] = {}
        foreign_keys: list[tuple[str, str, str, str]] = []
        if schema is not None:
            for table in schema.tables:
                table_name = table.table_name.lower()
                if table_name not in allowed:
                    continue
                columns[table_name] = [column.name for column in table.columns]
                for foreign_key in table.foreign_keys:
                    referenced = foreign_key.referenced_table.lower()
                    if referenced not in allowed:
                        continue
                    foreign_keys.append(
                        (
                            table.table_name,
                            foreign_key.column,
                            foreign_key.referenced_table,
                            foreign_key.referenced_column,
                        )
                    )
        if self.validator.known_columns is not None:
            narrowed: dict[str, list[str]] = {}
            for table_name in allowed:
                injected = self.validator.known_columns.get(table_name)
                if injected is None:
                    continue
                if table_name in columns:
                    narrowed[table_name] = [
                        column for column in columns[table_name] if column.lower() in injected
                    ]
                else:
                    narrowed[table_name] = list(injected)
            columns = narrowed
        if not columns and schema is None:
            return None, None
        return columns, foreign_keys

    def _early_status(
        self,
        understanding: QuestionUnderstandingResult,
    ) -> Optional[tuple[SQLGenerationStatus, str]]:
        status = understanding.support_status
        if status == SchemaSupportStatus.AMBIGUOUS or understanding.is_ambiguous:
            clarification = understanding.clarification_question or (
                "The question is ambiguous and needs clarification before SQL can be generated."
            )
            return SQLGenerationStatus.AMBIGUOUS, sanitize_user_message(
                clarification,
                fallback="The question is ambiguous and needs clarification.",
            )
        if status == SchemaSupportStatus.UNSUPPORTED:
            return SQLGenerationStatus.UNSUPPORTED, sanitize_user_message(
                understanding.reasoning_summary,
                fallback="The question is not supported by the available schema.",
            )
        if status == SchemaSupportStatus.INVALID:
            return SQLGenerationStatus.INVALID, sanitize_user_message(
                understanding.reasoning_summary,
                fallback="The question is not valid.",
            )
        if status != SchemaSupportStatus.SUPPORTED:
            return SQLGenerationStatus.UNSUPPORTED, "The question is not supported by the available schema."
        return None

    def _result(
        self,
        *,
        question: str,
        status: SQLGenerationStatus,
        explanation: str,
        started: float,
        attempts: int,
        tables: Optional[list[str]] = None,
        columns: Optional[list[str]] = None,
        generated_sql: Optional[str] = None,
        validation_status: SQLCheckStatus = SQLCheckStatus.SKIPPED,
        validation_error: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        correction_attempted: bool = False,
        attempts_log: Optional[list[SQLAttemptRecord]] = None,
        semantic_warnings: Optional[list[str]] = None,
    ) -> SQLGenerationResult:
        duration_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        return SQLGenerationResult(
            question=question,
            generated_sql=generated_sql,
            status=status,
            provider=provider if provider is not None else getattr(self.llm, "provider_name", ""),
            model=model if model is not None else getattr(self.llm, "model", ""),
            relevant_tables=tables or [],
            relevant_columns=columns or [],
            explanation=explanation,
            validation_status=validation_status,
            validation_error=validation_error,
            duration_ms=duration_ms,
            attempts=attempts,
            correction_attempted=correction_attempted,
            attempts_log=attempts_log or [],
            semantic_warnings=semantic_warnings or [],
        )
