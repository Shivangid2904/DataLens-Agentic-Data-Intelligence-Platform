"""
backend/tests/test_sql_grounding.py
DataLens Stage 7, Wave 3 — Column grounding, aggregates, and async safety.

Offline tests. The LLM is mocked. SQL is validated and never executed.
"""

from __future__ import annotations

import asyncio
import inspect
import time

import pytest

from backend.src.agents.llm.errors import LLMResponseError
from backend.src.agents.text_to_sql import (
    SQLCheckStatus,
    SQLGenerationStatus,
    SchemaAwareQuestionAnalyzer,
)
from backend.src.agents.text_to_sql.sql_generator import sanitize_user_message
from backend.src.db.sql_validator import SQLValidator
from backend.tests.test_sql_generation import (
    _generator,
    _json_sql,
    _schema,
    _supported_understanding,
)


def _generate(sql: str, understanding=None):
    generator, _llm = _generator(lambda _s, _u: _json_sql(sql))
    return generator.generate("List artist names", understanding or _supported_understanding())


class TestAggregatesAndDangerousFunctions:
    def test_count_star_is_valid(self):
        result = _generate("SELECT COUNT(*) AS artist_count FROM artist AS a")
        assert result.status == SQLGenerationStatus.SUCCESS
        assert "count(*)" in (result.generated_sql or "").lower()

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT COUNT(a.name) AS name_count FROM artist AS a",
            "SELECT SUM(i.total) AS total_spent FROM customer AS c JOIN invoice AS i ON i.customerid = c.customerid",
            "SELECT AVG(i.total) AS average_spent FROM customer AS c JOIN invoice AS i ON i.customerid = c.customerid",
            "SELECT MIN(a.name) AS first_name FROM artist AS a",
            "SELECT MAX(a.name) AS last_name FROM artist AS a",
        ],
    )
    def test_standard_aggregates_pass_column_grounding(self, sql: str):
        understanding = _supported_understanding()
        if "invoice" in sql or "customer" in sql:
            from backend.src.agents.text_to_sql.schemas import (
                QuestionUnderstandingResult,
                RelationshipEdge,
                RelevantColumn,
                RelevantTable,
                SchemaSupportStatus,
            )

            understanding = QuestionUnderstandingResult(
                question="Spending",
                relevant_tables=[
                    RelevantTable(table_name="customer", score=2, reason="customer"),
                    RelevantTable(table_name="invoice", score=2, reason="invoice"),
                ],
                relevant_columns=[
                    RelevantColumn(table_name="customer", column_name="customerid", data_type="integer", score=1, reason="id"),
                    RelevantColumn(table_name="invoice", column_name="total", data_type="numeric", score=1, reason="total"),
                ],
                relationships=[
                    RelationshipEdge(
                        from_table="invoice",
                        from_column="customerid",
                        to_table="customer",
                        to_column="customerid",
                    )
                ],
                support_status=SchemaSupportStatus.SUPPORTED,
                reasoning_summary="customer invoices",
            )
        result = _generate(sql, understanding)
        assert result.status == SQLGenerationStatus.SUCCESS
        assert result.validation_status == SQLCheckStatus.VALID

    def test_dangerous_functions_stay_rejected(self):
        validator = SQLValidator(
            known_tables={"artist"},
            known_columns={"artist": ["artistid", "name"]},
        )
        for sql in ("SELECT pg_sleep(1)", "SELECT COUNT(*) FROM artist", "SELECT * FROM artist"):
            outcome = validator.validate_result(sql)
            if "pg_sleep" in sql:
                assert outcome.is_valid is False
                assert outcome.error_type == "DangerousFunctionError"
            elif "COUNT" in sql:
                assert outcome.is_valid is True
            else:
                assert outcome.is_valid is False
                assert outcome.error_type == "UnknownColumnError"

        ungrounded = SQLValidator(known_tables={"artist"})
        assert ungrounded.validate_result("SELECT * FROM artist").is_valid is True

        result = _generate("SELECT pg_sleep(1) FROM artist AS a")
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert result.status != SQLGenerationStatus.SUCCESS
        assert "pg_sleep" in (result.validation_error or "")


class TestColumnGrounding:
    def test_unknown_column_is_rejected(self):
        result = _generate("SELECT a.missing_column AS missing_column FROM artist AS a")
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert "UnknownColumnError" in (result.validation_error or "")

    def test_invalid_qualified_column_is_rejected(self):
        result = _generate("SELECT a.total AS total FROM artist AS a")
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert "UnknownColumnError" in (result.validation_error or "")

    def test_invalid_join_column_is_rejected(self):
        from backend.src.agents.text_to_sql.schemas import (
            QuestionUnderstandingResult,
            RelationshipEdge,
            RelevantColumn,
            RelevantTable,
            SchemaSupportStatus,
        )

        understanding = QuestionUnderstandingResult(
            question="Albums",
            relevant_tables=[
                RelevantTable(table_name="artist", score=2, reason="artist"),
                RelevantTable(table_name="album", score=2, reason="album"),
            ],
            relevant_columns=[
                RelevantColumn(table_name="artist", column_name="name", data_type="character varying", score=1, reason="name"),
                RelevantColumn(table_name="album", column_name="title", data_type="character varying", score=1, reason="title"),
            ],
            relationships=[
                RelationshipEdge(
                    from_table="album",
                    from_column="artistid",
                    to_table="artist",
                    to_column="artistid",
                )
            ],
            support_status=SchemaSupportStatus.SUPPORTED,
            reasoning_summary="albums",
        )
        result = _generate(
            "SELECT a.name AS artist_name FROM artist AS a "
            "JOIN album AS al ON al.missing_id = a.artistid",
            understanding,
        )
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert "UnknownColumnError" in (result.validation_error or "")

    def test_non_foreign_key_join_is_rejected(self):
        from backend.src.agents.text_to_sql.schemas import (
            QuestionUnderstandingResult,
            RelationshipEdge,
            RelevantColumn,
            RelevantTable,
            SchemaSupportStatus,
        )

        understanding = QuestionUnderstandingResult(
            question="Albums",
            relevant_tables=[
                RelevantTable(table_name="artist", score=2, reason="artist"),
                RelevantTable(table_name="album", score=2, reason="album"),
            ],
            relevant_columns=[
                RelevantColumn(table_name="artist", column_name="name", data_type="character varying", score=1, reason="name"),
                RelevantColumn(table_name="album", column_name="title", data_type="character varying", score=1, reason="title"),
            ],
            relationships=[
                RelationshipEdge(
                    from_table="album",
                    from_column="artistid",
                    to_table="artist",
                    to_column="artistid",
                )
            ],
            support_status=SchemaSupportStatus.SUPPORTED,
            reasoning_summary="albums",
        )
        result = _generate(
            "SELECT a.name AS artist_name, al.title AS album_title "
            "FROM artist AS a JOIN album AS al ON al.title = a.name",
            understanding,
        )
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert "InvalidRelationshipError" in (result.validation_error or "")

    def test_table_aliases_and_order_by_alias_are_accepted(self):
        result = _generate(
            "SELECT a.name AS artist_name FROM artist AS a ORDER BY artist_name LIMIT 5"
        )
        assert result.status == SQLGenerationStatus.SUCCESS
        assert "artist" in (result.generated_sql or "").lower()

    def test_column_outside_allowed_schema_is_rejected(self):
        result = _generate("SELECT c.country AS country FROM customer AS c")
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert result.status != SQLGenerationStatus.SUCCESS
        assert result.validation_status == SQLCheckStatus.INVALID

    def test_ambiguous_column_is_rejected(self):
        from backend.src.agents.text_to_sql.schemas import (
            QuestionUnderstandingResult,
            RelationshipEdge,
            RelevantTable,
            SchemaSupportStatus,
        )

        understanding = QuestionUnderstandingResult(
            question="Names",
            relevant_tables=[
                RelevantTable(table_name="artist", score=2, reason="artist"),
                RelevantTable(table_name="album", score=1, is_bridge_table=True, reason="bridge"),
                RelevantTable(table_name="track", score=2, reason="track"),
            ],
            relationships=[
                RelationshipEdge(from_table="album", from_column="artistid", to_table="artist", to_column="artistid"),
                RelationshipEdge(from_table="track", from_column="albumid", to_table="album", to_column="albumid"),
            ],
            support_status=SchemaSupportStatus.SUPPORTED,
            reasoning_summary="names",
        )
        result = _generate(
            "SELECT name FROM artist AS a "
            "JOIN album AS al ON al.artistid = a.artistid "
            "JOIN track AS t ON t.albumid = al.albumid",
            understanding,
        )
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert "AmbiguousColumnError" in (result.validation_error or "")

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT a.missing_column FROM artist AS a",
            "DELETE FROM artist",
            "SELECT pg_sleep(1)",
            "SELECT name FROM artist; SELECT title FROM album",
            "NOT SQL",
        ],
    )
    def test_validation_failure_never_reports_success(self, sql: str):
        result = _generate(sql)
        assert result.status != SQLGenerationStatus.SUCCESS
        assert result.validation_status != SQLCheckStatus.VALID


class TestAsyncAndSanitization:
    @pytest.mark.asyncio
    async def test_async_generation_does_not_block_the_event_loop(self):
        schema = _schema()

        def slow(_system: str, _user: str) -> str:
            time.sleep(0.4)
            return _json_sql("SELECT a.name AS artist_name FROM artist AS a LIMIT 5")

        generator, _llm = _generator(
            slow,
            schema=schema,
            analyzer=SchemaAwareQuestionAnalyzer(schema),
        )
        started = time.perf_counter()
        task = asyncio.create_task(generator.generate_from_question("List artist names"))
        await asyncio.sleep(0.05)
        elapsed = time.perf_counter() - started
        assert elapsed < 0.3
        result = await task
        assert result.status == SQLGenerationStatus.SUCCESS

    def test_provider_errors_and_malformed_payloads_are_sanitized(self):
        secret = (
            "Bearer sk-supersecretkey "
            "postgresql+asyncpg://reader:secret@db:5432/datalens "
            r"C:\Users\secret\.env password=hunter2"
        )
        generator, _llm = _generator(lambda _s, _u: LLMResponseError(secret))
        result = generator.generate("List artist names", _supported_understanding())
        blob = f"{result.explanation} {result.validation_error}"
        assert result.status == SQLGenerationStatus.GENERATION_FAILED
        assert "sk-supersecretkey" not in blob
        assert "hunter2" not in blob
        assert "postgresql+asyncpg://" not in blob
        assert "Users" not in blob

        generator, _llm = _generator(lambda _s, _u: "sure, SELECT name FROM artist")
        malformed = generator.generate("List artist names", _supported_understanding())
        assert malformed.status == SQLGenerationStatus.GENERATION_FAILED
        assert malformed.generated_sql is None
        assert "Traceback" not in malformed.explanation

        cleaned = sanitize_user_message(
            "see http://user:pw@localhost/db?api_key=abc123 and \\\\server\\share",
            fallback="SQL generation failed.",
        )
        assert "abc123" not in cleaned
        assert "pw" not in cleaned
        assert "server" not in cleaned

    def test_generation_never_executes_sql(self, monkeypatch):
        def fail_execute(*_args, **_kwargs):
            raise AssertionError("SQL execution must not run during generation")

        monkeypatch.setattr("backend.src.db.sql_executor.execute_query", fail_execute)
        from backend.src.agents.text_to_sql import sql_generator as module

        source = inspect.getsource(module)
        assert "execute_query" not in source
        assert "create_engine" not in source
        result = _generate("SELECT COUNT(*) AS artist_count FROM artist AS a")
        assert result.status == SQLGenerationStatus.SUCCESS

    def test_document_answer_streaming_is_unchanged(self, monkeypatch):
        class _Response:
            status_code = 200

            def iter_lines(self):
                yield b'{"response": "Hello", "done": false}'
                yield b'{"response": " world", "done": true}'

        def fake_post(url, **kwargs):
            assert str(url).endswith("/api/generate")
            assert kwargs["json"]["stream"] is True
            return _Response()

        monkeypatch.setattr("backend.src.agents.llm_engine.requests.post", fake_post)
        from backend.src.agents.llm_engine import generate_answer

        answer = "".join(generate_answer("What is this?", [{"text": "A passage.", "score": 1.0}]))
        assert answer == "Hello world"
        assert list(generate_answer("What is this?", []))[0].startswith("I could not find")
        source = inspect.getsource(generate_answer)
        assert "Answer using only the supplied passages" in source
        assert "[paper.pdf, p. 4]" in source
