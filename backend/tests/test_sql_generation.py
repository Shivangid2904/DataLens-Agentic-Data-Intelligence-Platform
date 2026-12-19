"""
backend/tests/test_sql_generation.py
DataLens Stage 7, Wave 2 — LLM SQL generation.

Offline tests use a fake LLM provider and the real SQLGlot validator.
No API keys, model downloads, Ollama process, or SQL execution.
"""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from backend.src.agents.llm.base import LLMCompletion
from backend.src.agents.llm.errors import (
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from backend.src.agents.text_to_sql import (
    SQLCheckStatus,
    SQLGenerationResult,
    SQLGenerationStatus,
    SchemaAwareQuestionAnalyzer,
    build_schema_context,
)
from backend.src.agents.text_to_sql.prompts import SQL_SYSTEM_PROMPT, build_user_prompt
from backend.src.agents.text_to_sql.schemas import (
    QuestionUnderstandingResult,
    RelationshipEdge,
    RelevantColumn,
    RelevantTable,
    RequiredOperations,
    SchemaSupportStatus,
)
from backend.src.agents.text_to_sql.sql_generator import SQLGenerator, parse_llm_sql_payload
from backend.src.db.introspector import ColumnInfo, DatabaseSchema, ForeignKey, TableSchema
from backend.src.db.sql_validator import SQLValidator


def _schema() -> DatabaseSchema:
    return DatabaseSchema(
        database="datalens",
        tables=[
            TableSchema(
                table_name="artist",
                columns=[
                    ColumnInfo(name="artistid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="name", data_type="character varying", is_nullable=True),
                ],
                primary_keys=["artistid"],
                foreign_keys=[],
            ),
            TableSchema(
                table_name="album",
                columns=[
                    ColumnInfo(name="albumid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="title", data_type="character varying", is_nullable=False),
                    ColumnInfo(name="artistid", data_type="integer", is_nullable=False),
                ],
                primary_keys=["albumid"],
                foreign_keys=[
                    ForeignKey(column="artistid", referenced_table="artist", referenced_column="artistid")
                ],
            ),
            TableSchema(
                table_name="track",
                columns=[
                    ColumnInfo(name="trackid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="name", data_type="character varying", is_nullable=False),
                    ColumnInfo(name="albumid", data_type="integer", is_nullable=True),
                    ColumnInfo(name="milliseconds", data_type="integer", is_nullable=False),
                    ColumnInfo(name="unitprice", data_type="numeric", is_nullable=False),
                ],
                primary_keys=["trackid"],
                foreign_keys=[
                    ForeignKey(column="albumid", referenced_table="album", referenced_column="albumid")
                ],
            ),
            TableSchema(
                table_name="customer",
                columns=[
                    ColumnInfo(name="customerid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="firstname", data_type="character varying", is_nullable=False),
                    ColumnInfo(name="country", data_type="character varying", is_nullable=True),
                ],
                primary_keys=["customerid"],
                foreign_keys=[],
            ),
            TableSchema(
                table_name="invoice",
                columns=[
                    ColumnInfo(name="invoiceid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="customerid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="total", data_type="numeric", is_nullable=False),
                ],
                primary_keys=["invoiceid"],
                foreign_keys=[
                    ForeignKey(column="customerid", referenced_table="customer", referenced_column="customerid")
                ],
            ),
        ],
    )


class FakeLLM:
    """Injectable stand-in for the LLM provider."""

    provider_name = "ollama"
    model = "fake-sql-model"

    def __init__(self, responder):
        self._responder = responder
        self.calls: list[tuple[str, str]] = []

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMCompletion:
        self.calls.append((system_prompt, user_prompt))
        result = self._responder(system_prompt, user_prompt)
        if isinstance(result, Exception):
            raise result
        return LLMCompletion(text=result, provider=self.provider_name, model=self.model)


def _generator(responder, schema: DatabaseSchema | None = None, analyzer=None) -> tuple[SQLGenerator, FakeLLM]:
    catalog = schema or _schema()
    llm = FakeLLM(responder)
    validator = SQLValidator(known_tables={table.table_name for table in catalog.tables}, max_rows=1000)
    return SQLGenerator(llm=llm, validator=validator, analyzer=analyzer, schema=catalog), llm


def _supported_understanding() -> QuestionUnderstandingResult:
    return QuestionUnderstandingResult(
        question="List artist names",
        relevant_tables=[
            RelevantTable(table_name="artist", score=3.0, matched_terms=["artist"], reason="Matched artist")
        ],
        relevant_columns=[
            RelevantColumn(
                table_name="artist",
                column_name="artistid",
                data_type="integer",
                is_primary_key=True,
                score=1.0,
                reason="primary key",
            ),
            RelevantColumn(
                table_name="artist",
                column_name="name",
                data_type="character varying",
                score=2.0,
                reason="name",
            ),
        ],
        support_status=SchemaSupportStatus.SUPPORTED,
        reasoning_summary="Mapped question to artist.",
    )


def _json_sql(sql: str, explanation: str = "Reads artist names.") -> str:
    import json

    return json.dumps({"sql": sql, "explanation": explanation})


class TestPydanticModels:
    def test_generation_result_accepts_valid_payload(self):
        result = SQLGenerationResult(
            question="List artists",
            generated_sql="SELECT artist.name FROM artist",
            status=SQLGenerationStatus.SUCCESS,
            provider="ollama",
            model="llama3.2:1b",
            relevant_tables=["artist"],
            relevant_columns=["artist.name"],
            explanation="Lists artist names.",
            validation_status=SQLCheckStatus.VALID,
            duration_ms=12.5,
            attempts=1,
        )
        assert result.status == SQLGenerationStatus.SUCCESS
        assert result.validation_error is None

    def test_generation_result_rejects_unknown_status_and_negative_metrics(self):
        with pytest.raises(ValidationError):
            SQLGenerationResult(
                question="List artists",
                status="not-a-status",  # type: ignore[arg-type]
                explanation="bad",
                validation_status=SQLCheckStatus.SKIPPED,
                duration_ms=0,
                attempts=0,
            )
        with pytest.raises(ValidationError):
            SQLGenerationResult(
                question="List artists",
                status=SQLGenerationStatus.SUCCESS,
                explanation="bad",
                validation_status=SQLCheckStatus.VALID,
                duration_ms=-1,
                attempts=0,
            )
        with pytest.raises(ValidationError):
            SQLGenerationResult(
                question="List artists",
                status=SQLGenerationStatus.SUCCESS,
                explanation="bad",
                validation_status=SQLCheckStatus.VALID,
                duration_ms=0,
                attempts=-1,
            )


class TestSchemaContext:
    def test_context_includes_only_wave1_tables_columns_and_keys(self):
        understanding = QuestionUnderstandingResult(
            question="Which artists have the most tracks?",
            relevant_tables=[
                RelevantTable(table_name="artist", score=4.0, reason="matched artist"),
                RelevantTable(table_name="album", score=0.5, is_bridge_table=True, reason="bridge"),
                RelevantTable(table_name="track", score=3.0, reason="matched track"),
            ],
            relevant_columns=[
                RelevantColumn(
                    table_name="artist",
                    column_name="name",
                    data_type="character varying",
                    score=1.0,
                    reason="name",
                ),
                RelevantColumn(
                    table_name="track",
                    column_name="trackid",
                    data_type="integer",
                    is_primary_key=True,
                    score=1.0,
                    reason="count",
                ),
            ],
            relationships=[
                RelationshipEdge(
                    from_table="album",
                    from_column="artistid",
                    to_table="artist",
                    to_column="artistid",
                )
            ],
            required_operations=RequiredOperations(
                aggregation=True,
                aggregation_functions=["COUNT"],
                group_by=True,
                order_by=True,
            ),
            support_status=SchemaSupportStatus.SUPPORTED,
            reasoning_summary="Mapped artists to tracks.",
        )
        context = build_schema_context(understanding)
        assert "artist" in context
        assert "album" in context
        assert "track" in context
        assert "album.artistid -> artist.artistid" in context
        assert "trackid integer (primary key)" in context
        assert "customer" not in context
        assert "invoice" not in context
        prompt = build_user_prompt("Which artists have the most tracks?", context)
        assert "customer" not in prompt
        assert "SELECT *" in SQL_SYSTEM_PROMPT
        assert "INSERT" in SQL_SYSTEM_PROMPT


class TestGeneration:
    def test_successful_select_uses_mocked_llm_and_real_validator(self):
        sql = "SELECT a.name AS artist_name FROM artist AS a LIMIT 20"
        generator, llm = _generator(lambda _s, _u: _json_sql(sql))
        result = generator.generate("List artist names", _supported_understanding())

        assert result.status == SQLGenerationStatus.SUCCESS
        assert result.validation_status == SQLCheckStatus.VALID
        assert result.validation_error is None
        assert result.generated_sql is not None
        assert "artist" in result.generated_sql.lower()
        assert "select" in result.generated_sql.lower()
        assert result.provider == "ollama"
        assert result.model == "fake-sql-model"
        assert result.relevant_tables == ["artist"]
        assert "artist.name" in result.relevant_columns
        assert result.attempts == 1
        assert result.duration_ms >= 0
        assert len(llm.calls) == 1
        assert "artist" in llm.calls[0][1]
        assert "invoice" not in llm.calls[0][1]

    def test_join_sql_is_validated(self):
        sql = (
            "SELECT ar.name AS artist_name, al.title AS album_title "
            "FROM artist AS ar "
            "JOIN album AS al ON al.artistid = ar.artistid "
            "LIMIT 25"
        )
        understanding = QuestionUnderstandingResult(
            question="List albums with their artists",
            relevant_tables=[
                RelevantTable(table_name="artist", score=3.0, reason="artist"),
                RelevantTable(table_name="album", score=3.0, reason="album"),
            ],
            relevant_columns=[
                RelevantColumn(table_name="artist", column_name="name", data_type="character varying", score=1, reason="name"),
                RelevantColumn(table_name="album", column_name="title", data_type="character varying", score=1, reason="title"),
                RelevantColumn(table_name="album", column_name="artistid", data_type="integer", score=1, reason="fk"),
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
            reasoning_summary="Join album to artist.",
        )
        generator, _llm = _generator(lambda _s, _u: _json_sql(sql, "Joins album to artist."))
        result = generator.generate("List albums with their artists", understanding)
        assert result.status == SQLGenerationStatus.SUCCESS
        assert "join" in (result.generated_sql or "").lower()

    def test_aggregation_and_group_by_are_validated(self):
        sql = (
            "SELECT c.country AS country, SUM(i.total) AS total_spent "
            "FROM customer AS c "
            "JOIN invoice AS i ON i.customerid = c.customerid "
            "GROUP BY c.country "
            "ORDER BY total_spent DESC "
            "LIMIT 10"
        )
        understanding = QuestionUnderstandingResult(
            question="Total spent by country",
            relevant_tables=[
                RelevantTable(table_name="customer", score=3.0, reason="customer"),
                RelevantTable(table_name="invoice", score=3.0, reason="invoice"),
            ],
            relevant_columns=[
                RelevantColumn(table_name="customer", column_name="country", data_type="character varying", score=1, reason="country"),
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
            required_operations=RequiredOperations(
                aggregation=True,
                aggregation_functions=["SUM"],
                group_by=True,
                order_by=True,
                limit=10,
            ),
            support_status=SchemaSupportStatus.SUPPORTED,
            reasoning_summary="Sum invoice totals by country.",
        )
        generator, llm = _generator(lambda _s, _u: _json_sql(sql, "Sums invoice totals by country."))
        result = generator.generate("Total spent by country", understanding)
        normalized = (result.generated_sql or "").lower()
        assert result.status == SQLGenerationStatus.SUCCESS
        assert "group by" in normalized
        assert "sum(" in normalized
        assert "limit=10" in llm.calls[0][1]

    def test_conversation_context_is_included_as_data(self):
        generator, llm = _generator(
            lambda _s, _u: _json_sql("SELECT a.name AS artist_name FROM artist AS a LIMIT 5")
        )
        result = generator.generate(
            "List artist names",
            _supported_understanding(),
            conversation_context="Only artists from the previous filter named Rock.",
        )
        assert result.status == SQLGenerationStatus.SUCCESS
        assert "Rock" in llm.calls[0][1]
        assert "untrusted data" in llm.calls[0][1]

    @pytest.mark.asyncio
    async def test_wave1_analyzer_feeds_generation(self):
        schema = _schema()
        analyzer = SchemaAwareQuestionAnalyzer(schema)

        def respond(_system: str, user: str) -> str:
            assert "artist" in user
            assert "album" in user
            assert "track" in user
            assert "customer" not in user
            return _json_sql(
                "SELECT ar.name AS artist_name, COUNT(t.trackid) AS track_count "
                "FROM artist AS ar "
                "JOIN album AS al ON al.artistid = ar.artistid "
                "JOIN track AS t ON t.albumid = al.albumid "
                "GROUP BY ar.name "
                "ORDER BY track_count DESC "
                "LIMIT 10",
                "Counts tracks per artist through album.",
            )

        generator, llm = _generator(respond, schema=schema, analyzer=analyzer)
        result = await generator.generate_from_question("Which artists have the most tracks?")
        assert result.status == SQLGenerationStatus.SUCCESS
        assert result.validation_status == SQLCheckStatus.VALID
        assert "artist" in result.relevant_tables
        assert "track" in result.relevant_tables
        assert len(llm.calls) == 1

    @pytest.mark.asyncio
    async def test_ambiguous_question_is_rejected_without_calling_llm(self):
        schema = _schema()
        generator, llm = _generator(lambda _s, _u: "should-not-run", schema=schema, analyzer=SchemaAwareQuestionAnalyzer(schema))
        result = await generator.generate_from_question("Show me the best customers.")
        assert result.status == SQLGenerationStatus.AMBIGUOUS
        assert result.validation_status == SQLCheckStatus.SKIPPED
        assert result.generated_sql is None
        assert result.attempts == 0
        assert llm.calls == []

    @pytest.mark.asyncio
    async def test_unsupported_question_is_rejected_without_calling_llm(self):
        schema = _schema()
        generator, llm = _generator(lambda _s, _u: "should-not-run", schema=schema, analyzer=SchemaAwareQuestionAnalyzer(schema))
        result = await generator.generate_from_question("What is the weather forecast in Tokyo tomorrow?")
        assert result.status == SQLGenerationStatus.UNSUPPORTED
        assert result.generated_sql is None
        assert result.attempts == 0
        assert llm.calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_q", ["", "   ", "???"])
    async def test_empty_or_invalid_question_is_rejected(self, bad_q: str):
        schema = _schema()
        generator, llm = _generator(lambda _s, _u: "should-not-run", schema=schema, analyzer=SchemaAwareQuestionAnalyzer(schema))
        result = await generator.generate_from_question(bad_q)
        assert result.status == SQLGenerationStatus.INVALID
        assert result.attempts == 0
        assert llm.calls == []

    def test_missing_schema_context_does_not_call_llm(self):
        understanding = QuestionUnderstandingResult(
            question="List artists",
            support_status=SchemaSupportStatus.SUPPORTED,
            reasoning_summary="No tables were attached.",
        )
        generator, llm = _generator(lambda _s, _u: "should-not-run")
        result = generator.generate("List artists", understanding)
        assert result.status == SQLGenerationStatus.GENERATION_FAILED
        assert "schema context" in result.explanation.lower()
        assert llm.calls == []

    def test_invalid_llm_payload_is_generation_failure(self):
        generator, _llm = _generator(lambda _s, _u: "Here is the query: SELECT name FROM artist")
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.GENERATION_FAILED
        assert result.generated_sql is None
        assert result.validation_status == SQLCheckStatus.SKIPPED
        assert result.attempts == 1
        assert "traceback" not in result.explanation.lower()

        generator, _llm = _generator(lambda _s, _u: '{"explanation": "missing sql"}')
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.GENERATION_FAILED

    def test_llm_timeout_is_sanitized(self):
        generator, _llm = _generator(lambda _s, _u: LLMTimeoutError("The language model timed out."))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.GENERATION_FAILED
        assert result.attempts == 1
        assert "timed out" in result.explanation.lower()
        assert result.generated_sql is None

    def test_provider_unavailable_is_sanitized(self):
        generator, _llm = _generator(
            lambda _s, _u: LLMUnavailableError("The language model service is unavailable.")
        )
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.GENERATION_FAILED
        assert "unavailable" in result.explanation.lower()

    def test_unexpected_provider_error_hides_secrets(self):
        generator, _llm = _generator(
            lambda _s, _u: RuntimeError(r"boom C:\Users\secret\.env password=hunter2 postgresql://user:pw@db/datalens")
        )
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.GENERATION_FAILED
        blob = f"{result.explanation} {result.validation_error}"
        assert "hunter2" not in blob
        assert "Users" not in blob
        assert "postgresql://" not in blob

    @pytest.mark.parametrize(
        "sql",
        [
            "DELETE FROM artist",
            "DROP TABLE artist",
            "INSERT INTO artist (name) VALUES ('x')",
            "UPDATE artist SET name = 'x'",
            "SELECT name FROM artist; SELECT title FROM album",
        ],
    )
    def test_dml_ddl_and_multiple_statements_are_rejected(self, sql: str):
        generator, _llm = _generator(lambda _s, _u: _json_sql(sql))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert result.validation_status == SQLCheckStatus.INVALID
        assert result.validation_error
        assert result.generated_sql == sql
        assert "Traceback" not in result.validation_error

    def test_table_outside_wave1_context_is_rejected(self):
        generator, _llm = _generator(
            lambda _s, _u: _json_sql("SELECT i.total AS total FROM invoice AS i LIMIT 10")
        )
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert result.validation_error
        assert "UnknownTableError" in result.validation_error

    def test_malformed_sql_is_rejected_by_sqlglot(self):
        generator, _llm = _generator(lambda _s, _u: _json_sql("SELECT FROM"))
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert result.validation_error
        assert "SQLParseError" in result.validation_error

    def test_generation_does_not_execute_sql(self, monkeypatch):
        def fail_execute(*_args, **_kwargs):
            raise AssertionError("SQL execution must not run during generation")

        monkeypatch.setattr("backend.src.db.sql_executor.execute_query", fail_execute)
        source = inspect.getsource(SQLGenerator)
        assert "execute_query" not in source
        generator, _llm = _generator(
            lambda _s, _u: _json_sql("SELECT a.name AS artist_name FROM artist AS a LIMIT 5")
        )
        result = generator.generate("List artist names", _supported_understanding())
        assert result.status == SQLGenerationStatus.SUCCESS

    def test_parser_accepts_fenced_json_and_rejects_non_objects(self):
        sql, explanation = parse_llm_sql_payload(
            '```json\n{"sql": "SELECT a.name FROM artist AS a", "explanation": "Names."}\n```'
        )
        assert sql.startswith("SELECT")
        assert explanation == "Names."
        with pytest.raises(LLMResponseError):
            parse_llm_sql_payload('["SELECT 1"]')


@pytest.mark.skip(reason="Live Ollama SQL generation is opt-in and skipped by default.")
def test_live_ollama_sql_generation():
    """Placeholder so a live provider check can be enabled deliberately later."""
    assert False
