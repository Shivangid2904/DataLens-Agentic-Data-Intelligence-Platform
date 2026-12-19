"""
backend/tests/test_text_to_sql_benchmark.py
DataLens Stage 7, Wave 5 — Benchmark dataset, evaluation logic, pipeline
integration, and SQL_LLM_MAX_ATTEMPTS configuration wiring.

All tests are offline: the LLM is mocked and SQL execution is monkeypatched.
No API keys, Ollama process, model downloads, or live database required.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.src.agents.llm.settings import LLMSettings
from backend.src.agents.text_to_sql.pipeline import build_text_to_sql_pipeline
from backend.src.agents.text_to_sql.sql_generator import SQLGenerator
from backend.src.db.sql_executor import QueryResult
from backend.src.db.sql_validator import SQLValidator
from backend.tests.test_sql_generation import (
    FakeLLM,
    _json_sql,
    _schema,
    _supported_understanding,
)
from evaluation.text_to_sql_eval import (
    EXPECTED_CATEGORY_COUNTS,
    aggregate_metrics,
    categorize_failure,
    compare_results,
    failure_analysis,
    load_benchmark_dataset,
    parse_chinook_schema_ddl,
    validate_dataset,
)
from evaluation.run_text_to_sql_benchmark import run_case

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = REPO_ROOT / "evaluation" / "datasets" / "text_to_sql_benchmark.json"


# ── Dataset tests ─────────────────────────────────────────────────────────────


class TestBenchmarkDataset:
    def test_exactly_30_unique_questions(self):
        dataset = load_benchmark_dataset(DATASET_PATH)
        cases = dataset["cases"]
        assert len(cases) == 30
        ids = [c["id"] for c in cases]
        assert len(ids) == len(set(ids))
        for case in cases:
            assert case["question"].strip()
            assert case["reference_sql"].strip()

    def test_category_distribution(self):
        dataset = load_benchmark_dataset(DATASET_PATH)
        counts = {}
        for case in dataset["cases"]:
            counts[case["category"]] = counts.get(case["category"], 0) + 1
        assert counts == EXPECTED_CATEGORY_COUNTS
        assert sum(counts.values()) == 30

    def test_structural_validation_passes(self):
        dataset = load_benchmark_dataset(DATASET_PATH)
        issues = validate_dataset(dataset)
        assert issues == []

    def test_no_unknown_tables_or_columns(self):
        dataset = load_benchmark_dataset(DATASET_PATH)
        catalog = parse_chinook_schema_ddl()
        issues = validate_dataset(
            dataset,
            known_tables=catalog["tables"].keys(),
            known_columns=catalog["tables"],
        )
        assert issues == []
        # Sanity: the parser found the real Chinook catalog.
        assert set(catalog["tables"]) == {
            "artist", "album", "track", "genre", "mediatype",
            "playlist", "playlisttrack", "employee", "customer",
            "invoice", "invoiceline",
        }
        assert "name" in catalog["tables"]["artist"]
        assert "milliseconds" in catalog["tables"]["track"]
        assert catalog["foreign_keys"]

    def test_reference_sql_validates_against_full_validator(self):
        from backend.src.db.sql_validator import SQLValidator

        catalog = parse_chinook_schema_ddl()
        validator = SQLValidator(
            known_tables=set(catalog["tables"].keys()),
            known_columns=catalog["tables"],
            foreign_keys=catalog["foreign_keys"],
        )
        dataset = load_benchmark_dataset(DATASET_PATH)
        for case in dataset["cases"]:
            outcome = validator.validate_result(case["reference_sql"])
            assert outcome.is_valid, (
                f"{case['id']} reference_sql rejected: "
                f"{outcome.error_type}: {outcome.rejection_reason}"
            )


# ── Result comparison tests ──────────────────────────────────────────────────


class TestResultComparison:
    EXPECTED = {
        "columns": ["name", "total"],
        "rows": [["AC/DC", 10.5], ["Accept", 5.0], [None, 1.25]],
    }

    def test_exact_ordered_match(self):
        out = compare_results(
            self.EXPECTED, ["name", "total"],
            [["AC/DC", 10.5], ["Accept", 5.0], [None, 1.25]],
            order_sensitive=True,
        )
        assert out["match"] is True

    def test_numeric_tolerance(self):
        out = compare_results(
            self.EXPECTED, ["name", "total"],
            [["AC/DC", 10.5000001], ["Accept", 5.0], [None, 1.25]],
            order_sensitive=True,
        )
        assert out["match"] is True

    def test_null_handling(self):
        out = compare_results(
            self.EXPECTED, ["name", "total"],
            [["AC/DC", 10.5], ["Accept", 5.0], ["x", 1.25]],
            order_sensitive=True,
        )
        assert out["match"] is False

    def test_order_insensitive_multiset(self):
        out = compare_results(
            self.EXPECTED, ["name", "total"],
            [[None, 1.25], ["Accept", 5.0], ["AC/DC", 10.5]],
            order_sensitive=False,
        )
        assert out["match"] is True
        ordered = compare_results(
            self.EXPECTED, ["name", "total"],
            [[None, 1.25], ["Accept", 5.0], ["AC/DC", 10.5]],
            order_sensitive=True,
        )
        assert ordered["match"] is False

    def test_column_reorder_and_rename(self):
        # Same order, different labels -> positional comparison.
        out = compare_results(
            self.EXPECTED, ["label", "amount"],
            [["AC/DC", 10.5], ["Accept", 5.0], [None, 1.25]],
            order_sensitive=True,
        )
        assert out["match"] is True
        assert out["mode"] == "positional"
        # Reordered same-name columns align by name.
        out2 = compare_results(
            self.EXPECTED, ["total", "name"],
            [[10.5, "AC/DC"], [5.0, "Accept"], [1.25, None]],
            order_sensitive=True,
        )
        assert out2["match"] is True
        assert out2["mode"] == "name_reordered"

    def test_row_and_column_count_mismatch(self):
        out = compare_results(self.EXPECTED, ["name"], [["AC/DC"]])
        assert out["match"] is False
        assert "column count" in out["reason"]
        out2 = compare_results(
            self.EXPECTED, ["name", "total"], [["AC/DC", 10.5]]
        )
        assert out2["match"] is False
        assert "row count" in out2["reason"]

    def test_scalar_single_value(self):
        expected = {"columns": ["count"], "rows": [[203]]}
        assert compare_results(expected, ["n"], [[203]])["match"] is True
        assert compare_results(expected, ["n"], [[202]])["match"] is False


# ── Metrics & failure analysis tests ─────────────────────────────────────────


def _case(**overrides) -> dict:
    base = {
        "id": "c1",
        "question": "q",
        "category": "simple_select",
        "expected_status": "supported",
        "expected_tables": ["artist"],
        "expected_columns": ["artist.name"],
        "evaluated": True,
        "status": "success",
        "attempts": 1,
        "correction_attempted": False,
        "duration_ms": 100.0,
        "e2e_ms": 150.0,
        "relevant_tables": ["artist"],
        "relevant_columns": ["artist.name"],
        "validation_status": "valid",
        "executed": True,
        "result_match": True,
        "semantic_match": True,
    }
    base.update(overrides)
    return base


class TestMetrics:
    def test_aggregate_metrics_denominators(self):
        cases = [
            _case(id="ok"),
            _case(
                id="corr",
                status="success",
                attempts=2,
                correction_attempted=True,
                duration_ms=300.0,
                e2e_ms=350.0,
            ),
            _case(
                id="fail",
                status="validation_failed",
                attempts=3,
                correction_attempted=True,
                validation_status="invalid",
                validation_error="UnknownColumnError: missing",
                executed=False,
                result_match=False,
                relevant_tables=[],
                relevant_columns=[],
            ),
            _case(
                id="skip",
                evaluated=False,
                status="unsupported",
                attempts=0,
            ),
        ]
        m = aggregate_metrics(cases)
        assert m["totals"] == {"cases": 4, "evaluated": 3, "skipped": 1}
        assert m["question_understanding"]["supported_detection_rate"] == 1.0
        assert m["sql_generation"]["generation_success_rate"] == round(2 / 3, 4)
        assert m["correction_loop"]["questions_requiring_correction"] == 2
        assert m["correction_loop"]["questions_exhausting_attempts"] == 1
        assert m["correction_loop"]["average_attempts"] == 2.0
        assert m["execution_results"]["end_to_end_success_rate"] == round(2 / 3, 4)
        assert m["performance"]["avg_generation_latency_ms"] == 166.667
        assert "simple_select" in m["per_category"]

    def test_empty_denominators_return_none_not_zero(self):
        m = aggregate_metrics([])
        assert m["question_understanding"]["supported_detection_rate"] is None
        assert m["execution_results"]["end_to_end_success_rate"] is None

    def test_failure_categorization(self):
        assert categorize_failure(_case(result_match=True)) == "success"
        assert categorize_failure(_case(status="ambiguous", result_match=False)) == (
            "question_understanding_or_classification"
        )
        assert categorize_failure(
            _case(status="generation_failed", result_match=False)
        ) == "llm_generation_failure"
        assert categorize_failure(
            _case(
                status="validation_failed",
                validation_status="invalid",
                validation_error="UnknownColumnError: x",
                result_match=False,
            )
        ) == "missing_column"
        assert categorize_failure(
            _case(
                status="validation_failed",
                validation_status="invalid",
                validation_error="InvalidRelationshipError: bad join",
                result_match=False,
            )
        ) == "incorrect_join"
        assert categorize_failure(
            _case(executed=True, execution_error="DatabaseQueryError: x", result_match=False)
        ) == "execution_failure"
        assert categorize_failure(
            _case(
                status="success",
                executed=True,
                result_match=False,
                semantic_match=False,
            )
        ) == "result_mismatch"

    def test_failure_analysis_groups_cases(self):
        cases = [
            _case(id="a", result_match=True),
            _case(
                id="b",
                status="validation_failed",
                validation_status="invalid",
                validation_error="UnknownTableError: nope",
                result_match=False,
            ),
            _case(id="c", status="ambiguous", result_match=False),
        ]
        analysis = failure_analysis(cases)
        assert analysis["missing_or_disallowed_table"]["cases"] == ["b"]
        assert analysis["question_understanding_or_classification"]["cases"] == ["c"]
        assert "success" not in analysis


# ── Pipeline integration tests (mocked LLM, monkeypatched executor) ───────────


def _make_pipeline(responder, max_attempts: int = 3):
    catalog = _schema()
    llm = FakeLLM(responder)
    validator = SQLValidator(
        known_tables={t.table_name for t in catalog.tables}, max_rows=1000
    )
    generator = SQLGenerator(
        llm=llm, validator=validator, schema=catalog, max_attempts=max_attempts
    )

    async def _generate(question: str, **_kwargs):
        return generator.generate(question, _supported_understanding())

    pipe = SimpleNamespace(
        validator=validator, generator=generator, generate=_generate
    )
    return pipe, llm


def _case_for_run(**overrides) -> dict:
    case = {
        "id": "t1",
        "question": "List artist names",
        "category": "simple_select",
        "difficulty": "easy",
        "expected_status": "supported",
        "expected_tables": ["artist"],
        "expected_columns": ["artist.name"],
        "order_sensitive": False,
        "expected_result": {
            "columns": ["artist_name"],
            "rows": [["AC/DC"]],
        },
    }
    case.update(overrides)
    return case


@pytest.mark.asyncio
class TestRunCaseIntegration:
    async def test_successful_generation_executes_and_matches(
        self, monkeypatch
    ):
        async def fake_execute(sql, *, cfg, validator, **_kw):
            assert "artist" in sql.lower()
            return QueryResult(
                sql=sql,
                columns=["artist_name"],
                rows=[["AC/DC"]],
                row_count=1,
                sql_hash="x",
            )

        monkeypatch.setattr(
            "backend.src.db.sql_executor.execute_query", fake_execute
        )
        pipeline, _llm = _make_pipeline(lambda _s, _u: _json_sql(
            "SELECT a.name AS artist_name FROM artist AS a LIMIT 5"
        ))
        record = await run_case(pipeline, _case_for_run(), cfg=object())
        assert record["status"] == "success"
        assert record["executed"] is True
        assert record["result_match"] is True
        assert record["failure_category"] == "success"

    async def test_validation_failure_never_executes(self, monkeypatch):
        calls = []

        async def fake_execute(sql, *, cfg, validator, **_kw):
            calls.append(sql)
            raise AssertionError("unvalidated SQL must not execute")

        monkeypatch.setattr(
            "backend.src.db.sql_executor.execute_query", fake_execute
        )
        bad = "SELECT a.missing FROM artist AS a"
        pipeline, llm = _make_pipeline(lambda _s, _u: _json_sql(bad))
        record = await run_case(pipeline, _case_for_run(), cfg=object())
        assert record["status"] == "validation_failed"
        assert record.get("executed") is not True
        assert calls == []
        assert record["failure_category"] == "missing_column"

    async def test_successful_correction_reaches_execution(self, monkeypatch):
        async def fake_execute(sql, *, cfg, validator, **_kw):
            return QueryResult(
                sql=sql, columns=["artist_name"], rows=[["AC/DC"]],
                row_count=1, sql_hash="x",
            )

        monkeypatch.setattr(
            "backend.src.db.sql_executor.execute_query", fake_execute
        )
        bad = "SELECT a.missing FROM artist AS a"
        good = "SELECT a.name AS artist_name FROM artist AS a LIMIT 5"
        queue = [bad, good]

        def respond(_s, _u):
            return _json_sql(queue.pop(0) if len(queue) > 1 else queue[0])

        pipeline, llm = _make_pipeline(respond)
        record = await run_case(pipeline, _case_for_run(), cfg=object())
        assert record["status"] == "success"
        assert record["attempts"] == 2
        assert record["correction_attempted"] is True
        assert record["result_match"] is True
        assert len(llm.calls) == 2

    async def test_exhausted_correction_is_validation_failure(self, monkeypatch):
        async def fake_execute(sql, *, cfg, validator, **_kw):
            raise AssertionError("must not execute")

        monkeypatch.setattr(
            "backend.src.db.sql_executor.execute_query", fake_execute
        )
        bad = "SELECT a.missing FROM artist AS a"
        pipeline, llm = _make_pipeline(lambda _s, _u: _json_sql(bad))
        record = await run_case(pipeline, _case_for_run(), cfg=object())
        assert record["status"] == "validation_failed"
        assert record["attempts"] == 3
        assert record["failure_category"] == "missing_column"
        assert len(llm.calls) == 3

    async def test_execution_failure_is_reported(self, monkeypatch):
        async def fake_execute(sql, *, cfg, validator, **_kw):
            raise RuntimeError("db exploded")

        monkeypatch.setattr(
            "backend.src.db.sql_executor.execute_query", fake_execute
        )
        pipeline, _llm = _make_pipeline(lambda _s, _u: _json_sql(
            "SELECT a.name AS artist_name FROM artist AS a LIMIT 5"
        ))
        record = await run_case(pipeline, _case_for_run(), cfg=object())
        assert record["status"] == "success"
        assert record["executed"] is True
        assert "execution_error" in record
        assert record["result_match"] is False
        assert record["failure_category"] == "execution_failure"

    async def test_result_mismatch_is_reported(self, monkeypatch):
        async def fake_execute(sql, *, cfg, validator, **_kw):
            return QueryResult(
                sql=sql, columns=["artist_name"], rows=[["Wrong"]],
                row_count=1, sql_hash="x",
            )

        monkeypatch.setattr(
            "backend.src.db.sql_executor.execute_query", fake_execute
        )
        pipeline, _llm = _make_pipeline(lambda _s, _u: _json_sql(
            "SELECT a.name AS artist_name FROM artist AS a LIMIT 5"
        ))
        record = await run_case(pipeline, _case_for_run(), cfg=object())
        assert record["result_match"] is False
        assert record["failure_category"] == "result_mismatch"

    async def test_failed_generation_never_executes(self, monkeypatch):
        async def fake_execute(sql, *, cfg, validator, **_kw):
            raise AssertionError("must not execute")

        monkeypatch.setattr(
            "backend.src.db.sql_executor.execute_query", fake_execute
        )
        from backend.src.agents.llm.errors import LLMTimeoutError

        pipeline, llm = _make_pipeline(
            lambda _s, _u: LLMTimeoutError("The language model timed out.")
        )
        record = await run_case(pipeline, _case_for_run(), cfg=object())
        assert record["status"] == "generation_failed"
        assert record.get("executed") is not True
        assert record["failure_category"] == "llm_generation_failure"
        assert len(llm.calls) == 1


# ── SQL_LLM_MAX_ATTEMPTS wiring tests ────────────────────────────────────────


class TestAttemptConfigurationWiring:
    def _settings(self, monkeypatch, value: str) -> LLMSettings:
        monkeypatch.setenv("SQL_LLM_MAX_ATTEMPTS", value)
        return LLMSettings.from_env()

    @pytest.mark.parametrize(
        "env_value,expected",
        [("1", 1), ("2", 2), ("3", 3), ("0", 1), ("-4", 1), ("99", 3), ("abc", 3)],
    )
    def test_env_reaches_settings_and_generator(self, monkeypatch, env_value, expected):
        settings = self._settings(monkeypatch, env_value)
        assert settings.max_attempts == expected

        catalog = _schema()
        llm = FakeLLM(lambda _s, _u: _json_sql("SELECT a.name FROM artist AS a"))
        pipeline = asyncio.run(
            build_text_to_sql_pipeline(
                cfg=SimpleNamespace(
                    max_result_rows=1000, strict_mode=False, schema_cache_ttl=300
                ),
                llm_settings=settings,
                llm=llm,
                schema=catalog,
            )
        )
        assert pipeline.generator.max_attempts == expected
        assert pipeline.llm_settings.max_attempts == expected

    def test_default_attempt_limit_is_three(self, monkeypatch):
        monkeypatch.delenv("SQL_LLM_MAX_ATTEMPTS", raising=False)
        settings = LLMSettings.from_env()
        assert settings.max_attempts == 3

    @pytest.mark.asyncio
    async def test_runtime_attempt_count_follows_settings(self, monkeypatch):
        monkeypatch.setenv("SQL_LLM_MAX_ATTEMPTS", "1")
        settings = LLMSettings.from_env()
        catalog = _schema()
        bad = "SELECT a.missing FROM artist AS a"
        llm = FakeLLM(lambda _s, _u: _json_sql(bad))
        pipeline = await build_text_to_sql_pipeline(
            cfg=SimpleNamespace(
                max_result_rows=1000, strict_mode=False, schema_cache_ttl=300
            ),
            llm_settings=settings,
            llm=llm,
            schema=catalog,
        )
        result = await pipeline.generate("List artist names")
        assert result.status.value == "validation_failed"
        assert result.attempts == 1
        assert len(llm.calls) == 1

    @pytest.mark.asyncio
    async def test_runtime_two_attempts_when_configured(self, monkeypatch):
        monkeypatch.setenv("SQL_LLM_MAX_ATTEMPTS", "2")
        settings = LLMSettings.from_env()
        catalog = _schema()
        bad = "SELECT a.missing FROM artist AS a"
        good = "SELECT a.name AS artist_name FROM artist AS a LIMIT 5"
        queue = [bad, good, good]

        def respond(_s, _u):
            return _json_sql(queue.pop(0) if len(queue) > 1 else queue[0])

        llm = FakeLLM(respond)
        pipeline = await build_text_to_sql_pipeline(
            cfg=SimpleNamespace(
                max_result_rows=1000, strict_mode=False, schema_cache_ttl=300
            ),
            llm_settings=settings,
            llm=llm,
            schema=catalog,
        )
        result = await pipeline.generate("List artist names")
        assert result.status.value == "success"
        assert result.attempts == 2
        assert len(llm.calls) == 2

    def test_constructor_still_backward_compatible(self):
        # Existing call signature without max_attempts keeps default 3.
        generator = SQLGenerator(
            llm=FakeLLM(lambda _s, _u: _json_sql("SELECT a.name FROM artist AS a")),
            validator=SQLValidator(known_tables={"artist"}),
        )
        assert generator.max_attempts == 3
