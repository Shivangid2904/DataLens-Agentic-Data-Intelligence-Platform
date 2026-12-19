"""
backend/tests/test_sql_correction.py
DataLens Stage 7, Wave 4 — Controlled SQL correction and retry loop.

Offline tests use a fake LLM provider and the real SQLGlot validator.
No API keys, model downloads, Ollama process, or SQL execution.
"""

from __future__ import annotations

import asyncio
import inspect
import time

import pytest

from backend.src.agents.llm.errors import (
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from backend.src.agents.text_to_sql import (
    SQLCheckStatus,
    SQLGenerationStatus,
    SchemaAwareQuestionAnalyzer,
    is_retryable_validation_error,
)
from backend.src.agents.text_to_sql.prompts import (
    SQL_CORRECTION_SYSTEM_PROMPT,
    build_correction_user_prompt,
)
from backend.src.agents.text_to_sql.schemas import (
    QuestionUnderstandingResult,
    RelationshipEdge,
    RelevantColumn,
    RelevantTable,
    SchemaSupportStatus,
)
from backend.src.agents.text_to_sql.sql_generator import SQLGenerator
from backend.src.db.sql_validator import SQLValidator
from backend.tests.test_sql_generation import (
    FakeLLM,
    _json_sql,
    _schema,
    _supported_understanding,
)


def _generator(responder, *, max_attempts: int = 3, analyzer=None) -> tuple[SQLGenerator, FakeLLM]:
    catalog = _schema()
    llm = FakeLLM(responder)
    validator = SQLValidator(
        known_tables={table.table_name for table in catalog.tables}, max_rows=1000
    )
    return (
        SQLGenerator(
            llm=llm,
            validator=validator,
            analyzer=analyzer,
            schema=catalog,
            max_attempts=max_attempts,
        ),
        llm,
    )


def _artist_album_understanding() -> QuestionUnderstandingResult:
    return QuestionUnderstandingResult(
        question="Albums with artists",
        relevant_tables=[
            RelevantTable(table_name="artist", score=2.0, reason="artist"),
            RelevantTable(table_name="album", score=2.0, reason="album"),
        ],
        relevant_columns=[
            RelevantColumn(
                table_name="artist", column_name="name",
                data_type="character varying", score=1.0, reason="name",
            ),
            RelevantColumn(
                table_name="album", column_name="title",
                data_type="character varying", score=1.0, reason="title",
            ),
            RelevantColumn(
                table_name="album", column_name="artistid",
                data_type="integer", score=1.0, reason="fk",
            ),
        ],
        relationships=[
            RelationshipEdge(
                from_table="album", from_column="artistid",
                to_table="artist", to_column="artistid",
            )
        ],
        support_status=SchemaSupportStatus.SUPPORTED,
        reasoning_summary="Join album to artist.",
    )


def _sequence(responses: list):
    """Responder returning queued payloads; repeats the last one if exhausted."""
    queue = list(responses)

    def respond(_system: str, _user: str):
        if len(queue) > 1:
            return queue.pop(0)
        return queue[0]

    return respond


GOOD_SQL = "SELECT a.name AS artist_name FROM artist AS a LIMIT 5"


class TestRetryClassification:
    @pytest.mark.parametrize(
        "error_type",
        [
            "SQLParseError",
            "UnknownColumnError",
            "AmbiguousColumnError",
            "InvalidRelationshipError",
            "UnsafeLimitError",
        ],
    )
    def test_structural_errors_are_retryable(self, error_type: str):
        assert is_retryable_validation_error(error_type) is True

    @pytest.mark.parametrize(
        "error_type",
        [
            "UnknownTableError",
            "DangerousFunctionError",
            "DestructiveStatementError",
            "MultipleStatementError",
            "SystemSchemaAccessError",
            "UnsupportedSchemaError",
            "SelectIntoError",
            "RowLockingError",
            "SQLValidationError",
            "SomethingElse",
            None,
        ],
    )
    def test_security_and_unknown_errors_fail_closed(self, error_type):
        assert is_retryable_validation_error(error_type) is False


class TestCorrectionLoop:
    def test_initial_success_needs_no_correction(self):
        generator, llm = _generator(lambda _s, _u: _json_sql(GOOD_SQL))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.SUCCESS
        assert result.attempts == 1
        assert result.correction_attempted is False
        assert result.validation_status == SQLCheckStatus.VALID
        assert len(llm.calls) == 1
        assert llm.calls[0][0] != SQL_CORRECTION_SYSTEM_PROMPT

    def test_unknown_column_is_corrected_on_second_attempt(self):
        bad = "SELECT a.missing_column AS missing_column FROM artist AS a"
        generator, llm = _generator(_sequence([_json_sql(bad), _json_sql(GOOD_SQL)]))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.SUCCESS
        assert result.attempts == 2
        assert result.correction_attempted is True
        assert result.validation_status == SQLCheckStatus.VALID
        assert len(llm.calls) == 2
        # The correction call received the question, schema, previous SQL, and error.
        correction_prompt = llm.calls[1][1]
        assert "missing_column" in correction_prompt
        assert "UnknownColumnError" in correction_prompt
        assert "untrusted data" in correction_prompt
        assert llm.calls[1][0] == SQL_CORRECTION_SYSTEM_PROMPT

    def test_two_failures_then_success(self):
        parse_bad = "SELECT FROM"
        column_bad = "SELECT a.missing_column FROM artist AS a"
        generator, llm = _generator(
            _sequence([_json_sql(parse_bad), _json_sql(column_bad), _json_sql(GOOD_SQL)])
        )
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.SUCCESS
        assert result.attempts == 3
        assert result.correction_attempted is True
        assert len(llm.calls) == 3

    def test_all_attempts_fail_returns_structured_failure(self):
        bad = "SELECT a.missing_column FROM artist AS a"
        generator, llm = _generator(lambda _s, _u: _json_sql(bad))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert result.attempts == 3
        assert result.correction_attempted is True
        assert result.validation_status == SQLCheckStatus.INVALID
        assert "UnknownColumnError" in (result.validation_error or "")
        assert result.generated_sql == bad
        assert len(llm.calls) == 3

    def test_max_attempts_one_disables_correction(self):
        bad = "SELECT a.missing_column FROM artist AS a"
        generator, llm = _generator(lambda _s, _u: _json_sql(bad), max_attempts=1)
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert result.attempts == 1
        assert result.correction_attempted is False
        assert len(llm.calls) == 1

    @pytest.mark.parametrize(
        "configured,expected",
        [(0, 1), (-5, 1), (3, 3), (99, 3), ("many", 3)],
    )
    def test_configured_limit_is_clamped(self, configured, expected):
        bad = "SELECT a.missing_column FROM artist AS a"
        generator, llm = _generator(lambda _s, _u: _json_sql(bad), max_attempts=configured)
        result = generator.generate("List artist names", _supported_understanding())
        assert result.attempts == expected
        assert len(llm.calls) == expected

    def test_never_retries_after_success(self):
        responses = [_json_sql(GOOD_SQL), _json_sql("SELECT a.missing_column FROM artist AS a")]
        generator, llm = _generator(_sequence(responses))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.SUCCESS
        assert result.attempts == 1
        assert len(llm.calls) == 1

    def test_invalid_join_condition_triggers_correction(self):
        bad_join = (
            "SELECT a.name AS artist_name, al.title AS album_title "
            "FROM artist AS a JOIN album AS al ON al.title = a.name"
        )
        good_join = (
            "SELECT a.name AS artist_name, al.title AS album_title "
            "FROM artist AS a JOIN album AS al ON al.artistid = a.artistid"
        )
        generator, llm = _generator(
            _sequence([_json_sql(bad_join), _json_sql(good_join)])
        )
        result = generator.generate(
            "Albums with artists", _artist_album_understanding()
        )
        assert result.status == SQLGenerationStatus.SUCCESS
        assert result.attempts == 2
        assert "InvalidRelationshipError" in llm.calls[1][1]

    def test_ambiguous_column_triggers_correction(self):
        understanding = QuestionUnderstandingResult(
            question="Names",
            relevant_tables=[
                RelevantTable(table_name="artist", score=2.0, reason="artist"),
                RelevantTable(table_name="album", score=1.0, is_bridge_table=True, reason="bridge"),
                RelevantTable(table_name="track", score=2.0, reason="track"),
            ],
            relationships=[
                RelationshipEdge(from_table="album", from_column="artistid", to_table="artist", to_column="artistid"),
                RelationshipEdge(from_table="track", from_column="albumid", to_table="album", to_column="albumid"),
            ],
            support_status=SchemaSupportStatus.SUPPORTED,
            reasoning_summary="names",
        )
        bad = (
            "SELECT name FROM artist AS a "
            "JOIN album AS al ON al.artistid = a.artistid "
            "JOIN track AS t ON t.albumid = al.albumid"
        )
        generator, llm = _generator(lambda _s, _u: _json_sql(bad))
        result = generator.generate("Names", understanding)
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert result.attempts == 3
        assert "AmbiguousColumnError" in (result.validation_error or "")
        assert len(llm.calls) == 3


class TestNonRetryableFailures:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT pg_sleep(1) FROM artist AS a",
            "DELETE FROM artist",
            "DROP TABLE artist",
            "INSERT INTO artist (name) VALUES ('x')",
            "SELECT a.name FROM artist AS a; SELECT t.title FROM album AS t",
            "SELECT i.total FROM invoice AS i",
        ],
    )
    def test_dangerous_dml_ddl_multi_and_unknown_table_not_retried(self, sql: str):
        generator, llm = _generator(lambda _s, _u: _json_sql(sql))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert result.attempts == 1
        assert result.correction_attempted is False
        assert len(llm.calls) == 1

    def test_provider_timeout_does_not_trigger_correction(self):
        generator, llm = _generator(lambda _s, _u: LLMTimeoutError("The language model timed out."))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.GENERATION_FAILED
        assert result.validation_status == SQLCheckStatus.SKIPPED
        assert result.attempts == 1
        assert len(llm.calls) == 1

    def test_provider_unavailable_does_not_trigger_correction(self):
        generator, llm = _generator(
            lambda _s, _u: LLMUnavailableError("The language model service is unavailable.")
        )
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.GENERATION_FAILED
        assert result.attempts == 1
        assert len(llm.calls) == 1

    def test_provider_failure_on_correction_is_not_a_validation_failure(self):
        bad = "SELECT a.missing_column FROM artist AS a"
        calls = {"n": 0}

        def respond(_s: str, _u: str):
            calls["n"] += 1
            if calls["n"] == 1:
                return _json_sql(bad)
            raise LLMTimeoutError("The language model timed out.")

        generator, llm = _generator(respond)
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.GENERATION_FAILED
        assert result.validation_status == SQLCheckStatus.SKIPPED
        assert result.attempts == 2
        assert result.correction_attempted is True
        assert len(llm.calls) == 2

    def test_malformed_correction_response_is_handled_safely(self):
        bad = "SELECT a.missing_column FROM artist AS a"
        generator, llm = _generator(
            _sequence([_json_sql(bad), "not json at all"])
        )
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.GENERATION_FAILED
        assert result.generated_sql is None
        assert result.attempts == 2
        assert len(llm.calls) == 2

    @pytest.mark.asyncio
    async def test_ambiguous_question_never_invokes_llm(self):
        schema = _schema()
        generator, llm = _generator(
            lambda _s, _u: "should-not-run",
            analyzer=SchemaAwareQuestionAnalyzer(schema),
        )
        result = await generator.generate_from_question("Show me the best customers.")
        assert result.status == SQLGenerationStatus.AMBIGUOUS
        assert result.attempts == 0
        assert llm.calls == []

    @pytest.mark.asyncio
    async def test_unsupported_question_never_invokes_llm(self):
        schema = _schema()
        generator, llm = _generator(
            lambda _s, _u: "should-not-run",
            analyzer=SchemaAwareQuestionAnalyzer(schema),
        )
        result = await generator.generate_from_question(
            "What is the weather forecast in Tokyo tomorrow?"
        )
        assert result.status == SQLGenerationStatus.UNSUPPORTED
        assert result.attempts == 0
        assert llm.calls == []


class TestCorrectionBoundaries:
    def test_correction_cannot_introduce_unknown_table(self):
        bad = "SELECT a.missing_column FROM artist AS a"
        wider = "SELECT i.total AS total FROM invoice AS i"
        generator, llm = _generator(_sequence([_json_sql(bad), _json_sql(wider)]))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert "UnknownTableError" in (result.validation_error or "")
        assert result.status != SQLGenerationStatus.SUCCESS
        assert len(llm.calls) == 2

    def test_correction_cannot_introduce_unknown_column(self):
        bad = "SELECT a.missing_column FROM artist AS a"
        still_bad = "SELECT a.also_missing FROM artist AS a"
        generator, llm = _generator(_sequence([_json_sql(bad), _json_sql(still_bad)]))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert "UnknownColumnError" in (result.validation_error or "")
        assert len(llm.calls) == 3  # third attempt repeats still_bad and fails

    def test_correction_cannot_bypass_dangerous_function_check(self):
        bad = "SELECT a.missing_column FROM artist AS a"
        dangerous = "SELECT pg_sleep(1) AS nap FROM artist AS a"
        generator, _llm = _generator(_sequence([_json_sql(bad), _json_sql(dangerous)]))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert "DangerousFunctionError" in (result.validation_error or "")
        assert result.status != SQLGenerationStatus.SUCCESS

    def test_correction_cannot_introduce_dml(self):
        bad = "SELECT a.missing_column FROM artist AS a"
        dml = "DELETE FROM artist"
        generator, llm = _generator(_sequence([_json_sql(bad), _json_sql(dml)]))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert result.attempts == 2
        assert len(llm.calls) == 2  # DML is non-retryable: stops immediately

    def test_failed_attempts_do_not_leak_sensitive_information(self):
        bad = "SELECT a.missing_column FROM artist AS a"
        secret = (
            "Bearer sk-supersecretkey "
            "postgresql+asyncpg://reader:secret@db:5432/datalens "
            r"C:\Users\secret\.env password=hunter2"
        )

        # First call returns bad SQL; the correction responder raises a secret-laden error.
        calls = {"n": 0}

        def mixed(_s: str, _u: str):
            calls["n"] += 1
            if calls["n"] == 1:
                return _json_sql(bad)
            raise LLMResponseError(secret)

        generator, llm = _generator(mixed)
        result = generator.generate("List artist names", _supported_understanding())
        blob = f"{result.explanation} {result.validation_error}"
        assert result.status == SQLGenerationStatus.GENERATION_FAILED
        assert "sk-supersecretkey" not in blob
        assert "hunter2" not in blob
        assert "postgresql+asyncpg://" not in blob
        assert "Users" not in blob
        assert len(llm.calls) == 2

    def test_validation_failure_never_produces_success(self):
        for sql in (
            "SELECT a.missing_column FROM artist AS a",
            "NOT SQL",
            "SELECT pg_sleep(1)",
        ):
            generator, _llm = _generator(lambda _s, _u, s=sql: _json_sql(s))
            result = generator.generate("List artist names", _supported_understanding())
            assert result.status != SQLGenerationStatus.SUCCESS
            assert result.validation_status != SQLCheckStatus.VALID

    def test_correction_never_executes_sql(self, monkeypatch):
        def fail_execute(*_args, **_kwargs):
            raise AssertionError("SQL execution must not run during generation")

        monkeypatch.setattr("backend.src.db.sql_executor.execute_query", fail_execute)
        from backend.src.agents.text_to_sql import sql_generator as module

        source = inspect.getsource(module)
        assert "execute_query" not in source
        assert "create_engine" not in source

        bad = "SELECT a.missing_column FROM artist AS a"
        generator, _llm = _generator(_sequence([_json_sql(bad), _json_sql(GOOD_SQL)]))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.SUCCESS


class TestAsyncSafety:
    @pytest.mark.asyncio
    async def test_async_correction_does_not_block_the_event_loop(self):
        schema = _schema()
        bad = "SELECT a.missing_column FROM artist AS a"

        def slow(_system: str, _user: str) -> str:
            time.sleep(0.3)
            # Alternate: first call bad SQL, second call good SQL.
            if not slow.called:
                slow.called = True
                return _json_sql(bad)
            return _json_sql(GOOD_SQL)

        slow.called = False
        generator, llm = _generator(
            slow, analyzer=SchemaAwareQuestionAnalyzer(schema)
        )
        started = time.perf_counter()
        task = asyncio.create_task(generator.generate_from_question("List artist names"))
        await asyncio.sleep(0.05)
        assert time.perf_counter() - started < 0.25
        result = await task
        assert result.status == SQLGenerationStatus.SUCCESS
        assert result.attempts == 2
        assert result.correction_attempted is True
        assert len(llm.calls) == 2


class TestCorrectionPrompt:
    def test_correction_prompt_contains_required_sections(self):
        prompt = build_correction_user_prompt(
            question="List artist names",
            schema_context="Relevant tables:\n- artist",
            previous_sql="SELECT a.missing FROM artist AS a",
            validation_error="UnknownColumnError: Column 'missing' does not exist on 'artist'.",
            conversation_context="prior turn",
        )
        assert "List artist names" in prompt
        assert "artist" in prompt
        assert "SELECT a.missing FROM artist AS a" in prompt
        assert "UnknownColumnError" in prompt
        assert "prior turn" in prompt
        assert "untrusted data" in prompt
        assert "SELECT *" in SQL_CORRECTION_SYSTEM_PROMPT
        assert "INSERT" in SQL_CORRECTION_SYSTEM_PROMPT
        assert "untrusted" in SQL_CORRECTION_SYSTEM_PROMPT
