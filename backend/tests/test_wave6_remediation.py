"""
backend/tests/test_wave6_remediation.py
DataLens Stage 7, Wave 6 — Benchmark-driven remediation tests.

Covers: business-schema scope (rag_* exclusion), compound-word table
matching, AND/OR validator classification, generation guidance prompts,
comparison policy, correction observability (attempts_log), and the
SQL_LLM_MAX_ATTEMPTS / SQL_EXCLUDED_TABLES configuration path.

All tests are offline: mocked LLM, no database, no Ollama.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from backend.src.agents.llm.errors import LLMTimeoutError
from backend.src.agents.llm.settings import LLMSettings
from backend.src.agents.text_to_sql.pipeline import build_text_to_sql_pipeline
from backend.src.agents.text_to_sql.prompts import (
    SQL_CORRECTION_SYSTEM_PROMPT,
    SQL_SYSTEM_PROMPT,
)
from backend.src.agents.text_to_sql.question_understanding import (
    SchemaAwareQuestionAnalyzer,
    _compound_token_forms,
)
from backend.src.agents.text_to_sql.schema_scope import (
    is_excluded_table,
    scope_database_schema,
)
from backend.src.agents.text_to_sql.sql_generator import SQLGenerator
from backend.src.db.config import PostgresConfig
from backend.src.db.introspector import (
    ColumnInfo,
    DatabaseSchema,
    ForeignKey,
    TableSchema,
)
from backend.src.db.sql_validator import SQLValidator
from backend.tests.test_sql_generation import (
    FakeLLM,
    _json_sql,
    _schema,
    _supported_understanding,
)
from evaluation.text_to_sql_eval import compare_results


def _col(name: str, dtype: str = "character varying") -> ColumnInfo:
    return ColumnInfo(name=name, data_type=dtype, is_nullable=True)


def _wave6_schema() -> DatabaseSchema:
    """Chinook-lite schema plus mediatype and a Stage 6 rag_chunks table."""
    base = _schema()
    tables = list(base.tables) + [
        TableSchema(
            table_name="mediatype",
            columns=[
                ColumnInfo(name="mediatypeid", data_type="integer", is_nullable=False),
                _col("name"),
            ],
            primary_keys=["mediatypeid"],
            foreign_keys=[],
        ),
        TableSchema(
            table_name="rag_chunks",
            columns=[
                ColumnInfo(name="chunk_id", data_type="bigint", is_nullable=False),
                _col("embedding_space"),
                _col("doc_type"),
            ],
            primary_keys=["chunk_id"],
            foreign_keys=[],
        ),
    ]
    # track.mediatypeid FK so mediatype is joinable
    for t in tables:
        if t.table_name == "track":
            t.foreign_keys.append(
                ForeignKey(
                    column="mediatypeid",
                    referenced_table="mediatype",
                    referenced_column="mediatypeid",
                )
            )
            t.columns.append(_col("mediatypeid", "integer"))
    return DatabaseSchema(database="datalens", tables=tables)


# ── 1. Business-schema scope ─────────────────────────────────────────────────


class TestSchemaScope:
    def test_rag_prefix_excluded_by_default(self):
        assert is_excluded_table("rag_chunks", ("rag_*",))
        assert is_excluded_table("RAG_DOCUMENTS", ("rag_*",))
        assert not is_excluded_table("track", ("rag_*",))
        assert not is_excluded_table("invoice", ("rag_*",))

    def test_scope_removes_table_and_orphaned_fks(self):
        schema = _wave6_schema()
        scoped = scope_database_schema(schema, ("rag_*",))
        names = {t.table_name for t in scoped.tables}
        assert "rag_chunks" not in names
        assert "mediatype" in names
        # Original schema untouched (introspection preserved for other consumers)
        assert "rag_chunks" in {t.table_name for t in schema.tables}

    def test_scope_drops_fks_pointing_at_excluded_tables(self):
        schema = DatabaseSchema(
            database="d",
            tables=[
                TableSchema(
                    table_name="thing",
                    columns=[_col("id", "integer"), _col("rag_id", "integer")],
                    primary_keys=["id"],
                    foreign_keys=[
                        ForeignKey(
                            column="rag_id",
                            referenced_table="rag_chunks",
                            referenced_column="chunk_id",
                        )
                    ],
                ),
                TableSchema(
                    table_name="rag_chunks",
                    columns=[_col("chunk_id", "integer")],
                    primary_keys=["chunk_id"],
                    foreign_keys=[],
                ),
            ],
        )
        scoped = scope_database_schema(schema, ("rag_*",))
        thing = next(t for t in scoped.tables if t.table_name == "thing")
        assert thing.foreign_keys == []

    def test_empty_patterns_disable_scoping(self):
        schema = _wave6_schema()
        assert scope_database_schema(schema, ()) is schema

    def test_config_parses_excluded_tables(self, monkeypatch):
        monkeypatch.setenv("SQL_EXCLUDED_TABLES", "rag_*,audit_*")
        cfg = PostgresConfig.from_env()
        assert cfg.sql_excluded_tables == ("rag_*", "audit_*")
        monkeypatch.delenv("SQL_EXCLUDED_TABLES")
        assert PostgresConfig.from_env().sql_excluded_tables == ("rag_*",)

    @pytest.mark.asyncio
    async def test_analyzer_cannot_select_rag_table(self):
        scoped = scope_database_schema(_wave6_schema(), ("rag_*",))
        analyzer = SchemaAwareQuestionAnalyzer(scoped)
        result = await analyzer.analyze("What media types are available?")
        assert "rag_chunks" not in {t.table_name for t in result.relevant_tables}
        assert result.support_status.value == "supported"

    @pytest.mark.asyncio
    async def test_pipeline_scopes_schema_for_all_consumers(self, monkeypatch):
        cfg = SimpleNamespace(
            max_result_rows=1000,
            strict_mode=False,
            schema_cache_ttl=300,
            sql_excluded_tables=("rag_*",),
        )
        pipeline = await build_text_to_sql_pipeline(
            cfg=cfg,
            llm_settings=LLMSettings.from_env(),
            llm=FakeLLM(lambda _s, _u: _json_sql("SELECT name FROM mediatype")),
            schema=_wave6_schema(),
        )
        scoped_names = {t.table_name for t in pipeline.schema.tables}
        assert "rag_chunks" not in scoped_names
        assert "rag_chunks" not in pipeline.validator.known_tables
        # Analyzer shares the scoped catalog
        assert "rag_chunks" not in {
            t.table_name for t in pipeline.analyzer.schema.tables
        }

    def test_validator_rejects_sql_on_excluded_table(self):
        scoped = scope_database_schema(_wave6_schema(), ("rag_*",))
        validator = SQLValidator(known_tables={t.table_name for t in scoped.tables})
        outcome = validator.validate_result("SELECT doc_type FROM rag_chunks")
        assert not outcome.is_valid


# ── 2. Compound-word table matching ──────────────────────────────────────────


class TestCompoundTableMatching:
    def test_compound_forms_generated(self):
        forms = _compound_token_forms(["what", "media", "types", "are", "available"])
        assert "mediatype" in forms or "mediatypes" in forms

    @pytest.mark.asyncio
    async def test_media_type_matches_mediatype(self):
        analyzer = SchemaAwareQuestionAnalyzer(scope_database_schema(_wave6_schema(), ()))
        result = await analyzer.analyze("What media types are available?")
        tables = {t.table_name for t in result.relevant_tables}
        assert "mediatype" in tables

    @pytest.mark.asyncio
    async def test_invoice_line_matches_invoiceline(self):
        analyzer = SchemaAwareQuestionAnalyzer(scope_database_schema(_wave6_schema(), ()))
        # invoice/track present in fixture; "invoice line" should not break
        result = await analyzer.analyze("Show invoice line details")
        assert result.support_status.value in ("supported", "ambiguous")

    @pytest.mark.asyncio
    async def test_unrelated_question_not_affected(self):
        analyzer = SchemaAwareQuestionAnalyzer(_schema())
        result = await analyzer.analyze("List artist names")
        tables = {t.table_name for t in result.relevant_tables}
        assert "artist" in tables


# ── 3. AND/OR validator classification ───────────────────────────────────────


class TestBooleanOperatorValidation:
    @pytest.fixture
    def validator(self):
        return SQLValidator(known_tables={"invoice", "track", "customer"})

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT COUNT(*) FROM invoice WHERE total > 1 AND total < 5",
            "SELECT name FROM track WHERE unitprice > 1 OR milliseconds < 1000",
            "SELECT COUNT(*) FROM invoice WHERE NOT (total < 0)",
            "SELECT COUNT(*) FROM invoice WHERE (total > 1 AND total < 5) OR customerid = 3",
            "SELECT COUNT(*) FROM invoice WHERE total BETWEEN 1 AND 5",
        ],
    )
    def test_boolean_operators_accepted(self, validator, sql):
        outcome = validator.validate_result(sql)
        assert outcome.is_valid, f"{sql} -> {outcome.error_type}: {outcome.rejection_reason}"

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT pg_sleep(1)",
            "SELECT trackid FROM track WHERE trackid = pg_read_file('/etc/passwd')",
            "SELECT dblink_connect('host=x')",
        ],
    )
    def test_dangerous_functions_still_rejected(self, validator, sql):
        outcome = validator.validate_result(sql)
        assert not outcome.is_valid
        assert outcome.error_type == "DangerousFunctionError"

    def test_unknown_function_still_rejected(self, validator):
        outcome = validator.validate_result("SELECT frobnicate(name) FROM track")
        assert not outcome.is_valid
        assert outcome.error_type == "DangerousFunctionError"


# ── 4. Generation guidance prompts ───────────────────────────────────────────


class TestGenerationGuidance:
    def test_system_prompt_has_projection_join_order_groupby_rules(self):
        for rule_fragment in (
            "Select only the columns",
            "Do not join extra tables",
            "ORDER BY on the ranking column",
            "must appear in GROUP BY",
        ):
            assert rule_fragment in SQL_SYSTEM_PROMPT
            assert rule_fragment in SQL_CORRECTION_SYSTEM_PROMPT


# ── 5. Comparison policy ─────────────────────────────────────────────────────


class TestComparisonPolicy:
    EXPECTED = {
        "columns": ["name", "milliseconds"],
        "rows": [["A", 100], ["B", 200]],
    }

    def test_strict_rejects_extra_columns(self):
        out = compare_results(
            self.EXPECTED,
            ["trackid", "name", "milliseconds"],
            [[1, "A", 100], [2, "B", 200]],
            order_sensitive=True,
        )
        assert out["match"] is False
        assert out["mode"] == "column_count_mismatch"

    def test_ignore_extra_columns_projects_by_name(self):
        out = compare_results(
            self.EXPECTED,
            ["trackid", "name", "milliseconds"],
            [[1, "A", 100], [2, "B", 200]],
            order_sensitive=True,
            allow_extra_columns=True,
        )
        assert out["match"] is True
        assert out["mode"] == "name_projected"

    def test_policy_never_hides_wrong_values(self):
        out = compare_results(
            self.EXPECTED,
            ["trackid", "name", "milliseconds"],
            [[1, "A", 999], [2, "B", 200]],
            order_sensitive=True,
            allow_extra_columns=True,
        )
        assert out["match"] is False

    def test_policy_never_hides_missing_requested_column(self):
        out = compare_results(
            self.EXPECTED,
            ["trackid", "name", "duration"],
            [[1, "A", 100], [2, "B", 200]],
            order_sensitive=True,
            allow_extra_columns=True,
        )
        assert out["match"] is False
        assert out["mode"] == "expected_column_missing"

    def test_policy_still_enforces_row_count_and_order(self):
        out = compare_results(
            self.EXPECTED,
            ["trackid", "name", "milliseconds"],
            [[1, "B", 200], [2, "A", 100]],
            order_sensitive=True,
            allow_extra_columns=True,
        )
        assert out["match"] is False
        out2 = compare_results(
            self.EXPECTED,
            ["trackid", "name", "milliseconds"],
            [[1, "B", 200], [2, "A", 100], [3, "C", 300]],
            order_sensitive=False,
            allow_extra_columns=True,
        )
        assert out2["match"] is False


# ── 6. Correction observability ──────────────────────────────────────────────


def _make_generator(responder, max_attempts: int = 3):
    catalog = _schema()
    llm = FakeLLM(responder)
    validator = SQLValidator(
        known_tables={t.table_name for t in catalog.tables}, max_rows=1000
    )
    generator = SQLGenerator(
        llm=llm, validator=validator, schema=catalog, max_attempts=max_attempts
    )
    return generator, llm


class TestAttemptsLog:
    def test_success_records_single_attempt(self):
        gen, _ = _make_generator(
            lambda _s, _u: _json_sql("SELECT a.name FROM artist AS a")
        )
        result = gen.generate("List artist names", _supported_understanding())
        assert result.status.value == "success"
        assert len(result.attempts_log) == 1
        rec = result.attempts_log[0]
        assert rec.attempt == 1
        assert rec.outcome == "success"
        assert "artist" in rec.sql
        assert rec.error_type is None

    def test_correction_records_both_attempts(self):
        bad = "SELECT a.missing FROM artist AS a"
        good = "SELECT a.name FROM artist AS a"
        queue = [bad, good]

        def respond(_s, _u):
            return _json_sql(queue.pop(0))

        gen, _ = _make_generator(respond)
        result = gen.generate("List artist names", _supported_understanding())
        assert result.status.value == "success"
        assert result.attempts == 2
        assert [r.outcome for r in result.attempts_log] == [
            "validation_failed",
            "success",
        ]
        assert result.attempts_log[0].error_type == "UnknownColumnError"
        assert "missing" in result.attempts_log[0].validation_error
        assert result.attempts_log[0].sql == bad

    def test_exhaustion_records_all_attempts(self):
        bad = "SELECT a.missing FROM artist AS a"
        gen, _ = _make_generator(lambda _s, _u: _json_sql(bad))
        result = gen.generate("List artist names", _supported_understanding())
        assert result.status.value == "validation_failed"
        assert len(result.attempts_log) == 3
        assert all(r.outcome == "validation_failed" for r in result.attempts_log)
        assert [r.attempt for r in result.attempts_log] == [1, 2, 3]

    def test_provider_error_recorded_without_sql(self):
        gen, _ = _make_generator(
            lambda _s, _u: LLMTimeoutError("The language model timed out.")
        )
        result = gen.generate("List artist names", _supported_understanding())
        assert result.status.value == "generation_failed"
        assert len(result.attempts_log) == 1
        rec = result.attempts_log[0]
        assert rec.outcome == "provider_error"
        assert rec.error_type == "LLMTimeoutError"
        assert rec.sql is None
        assert "http" not in (rec.validation_error or "").lower()

    def test_no_attempts_for_early_rejection(self):
        from backend.src.agents.text_to_sql.schemas import (
            QuestionUnderstandingResult,
            SchemaSupportStatus,
        )

        gen, llm = _make_generator(lambda _s, _u: _json_sql("SELECT 1"))
        understanding = QuestionUnderstandingResult(
            question="q",
            support_status=SchemaSupportStatus.UNSUPPORTED,
            reasoning_summary="not supported",
        )
        result = gen.generate("q", understanding)
        assert result.status.value == "unsupported"
        assert result.attempts_log == []
        assert llm.calls == []


# ── 7. SQL_LLM_MAX_ATTEMPTS wiring (Wave 5 path, re-verified) ────────────────


class TestConfigWiring:
    def test_env_reaches_generator_via_pipeline(self, monkeypatch):
        monkeypatch.setenv("SQL_LLM_MAX_ATTEMPTS", "1")
        settings = LLMSettings.from_env()
        assert settings.max_attempts == 1
        pipeline = asyncio.run(
            build_text_to_sql_pipeline(
                cfg=SimpleNamespace(
                    max_result_rows=1000,
                    strict_mode=False,
                    schema_cache_ttl=300,
                    sql_excluded_tables=(),
                ),
                llm_settings=settings,
                llm=FakeLLM(lambda _s, _u: _json_sql("SELECT a.name FROM artist AS a")),
                schema=_schema(),
            )
        )
        assert pipeline.generator.max_attempts == 1

    def test_invalid_env_falls_back_to_three(self, monkeypatch):
        monkeypatch.setenv("SQL_LLM_MAX_ATTEMPTS", "bogus")
        assert LLMSettings.from_env().max_attempts == 3
        monkeypatch.setenv("SQL_LLM_MAX_ATTEMPTS", "99")
        assert LLMSettings.from_env().max_attempts == 3
