"""
evaluation/run_text_to_sql_benchmark.py
DataLens Stage 7, Wave 5 — Text-to-SQL benchmark runner.

Runs the 30-question Chinook benchmark through the real Wave 1–4 pipeline
(question understanding -> LLM generation -> correction loop -> SQLGlot
validation) and the Stage 5 safe executor, then compares results against
materialized ground truth.

Modes:
    # Full live benchmark (requires PostgreSQL on datalens-net + Ollama):
    python evaluation/run_text_to_sql_benchmark.py

    # Execute each reference_sql via the safe executor and write
    # expected_result back into the dataset (ground-truth authoring):
    python evaluation/run_text_to_sql_benchmark.py --emit-expected

    # Offline dataset + reference-SQL validation (no DB, no LLM):
    python evaluation/run_text_to_sql_benchmark.py --validate-only

    # Limit cases / custom output dir:
    python evaluation/run_text_to_sql_benchmark.py --limit 5 --output-dir /tmp/out

Outputs (evaluation/results/ by default):
    text_to_sql_benchmark.json  — machine-readable full results
    text_to_sql_summary.csv     — per-question tabular summary
    text_to_sql_report.md       — human-readable report

The benchmark never executes unvalidated SQL: only SQLGenerationResult rows
with status=success and validation_status=valid reach execute_query(),
which re-validates through the same Stage 5 SQLValidator.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure repo root on sys.path when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.text_to_sql_eval import (  # noqa: E402
    DATASET_PATH,
    aggregate_metrics,
    categorize_failure,
    compare_results,
    failure_analysis,
    load_benchmark_dataset,
    parse_chinook_schema_ddl,
    parse_schema_ddl,
    validate_dataset,
)


def _dataset_key(dataset: Dict[str, Any]) -> Optional[str]:
    """Return the dataset profile key declared by the benchmark file."""
    key = dataset.get("dataset")
    return key if isinstance(key, str) and key else None


def _schema_catalog(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """
    Resolve the offline DDL catalog for a benchmark dataset.

    The dataset may declare "schema_ddl" (repo-relative path); otherwise the
    original Chinook catalog is used.
    """
    ddl = dataset.get("schema_ddl")
    if isinstance(ddl, str) and ddl:
        return parse_schema_ddl(_REPO_ROOT / ddl)
    return parse_chinook_schema_ddl()


def _dataset_config(dataset: Dict[str, Any]):
    """
    Return the PostgresConfig for the benchmark's dataset (Stage 13).

    Falls back to the legacy single-database config when the dataset does
    not declare a `dataset` key (the original Chinook benchmark).
    """
    from backend.src.db.config import PostgresConfig, load_database_configs

    key = _dataset_key(dataset)
    if key:
        configs = load_database_configs()
        cfg = configs.get(key)
        if cfg is not None:
            return cfg
    return PostgresConfig.from_env()


def _dataset_pipeline_kwargs(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Dataset-scoped analyzer vocabularies for pipeline construction."""
    from backend.src.datasets import DATASET_PROFILES

    key = _dataset_key(dataset)
    if not key or key not in DATASET_PROFILES:
        return {}
    profile = DATASET_PROFILES[key]
    return {
        "metric_synonyms": profile.metric_synonyms or None,
        "concrete_disambiguators": profile.concrete_disambiguators or None,
    }

RESULTS_DIR = _REPO_ROOT / "evaluation" / "results"


# ── Git / environment metadata ────────────────────────────────────────────────


def _git_hash() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT, stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return None


# ── Offline validation ────────────────────────────────────────────────────────


def run_validate_only(dataset_path: Path) -> int:
    """Validate dataset structure and every reference SQL offline."""
    dataset = load_benchmark_dataset(dataset_path)
    catalog = _schema_catalog(dataset)
    issues = validate_dataset(
        dataset,
        known_tables=catalog["tables"].keys(),
        known_columns=catalog["tables"],
    )

    from backend.src.db.sql_validator import SQLValidator

    validator = SQLValidator(
        known_tables=set(catalog["tables"].keys()),
        known_columns=catalog["tables"],
        foreign_keys=catalog["foreign_keys"],
    )
    for case in dataset.get("cases", []):
        outcome = validator.validate_result(case.get("reference_sql", ""))
        if not outcome.is_valid:
            issues.append(
                f"{case.get('id')}: reference_sql failed validation: "
                f"{outcome.error_type}: {outcome.rejection_reason}"
            )

    if issues:
        print("Dataset validation FAILED:")
        for issue in issues:
            print(f"  - {issue}")
        return 1
    catalog_name = (
        dataset.get("schema_ddl") or "db/init/03_chinook_schema.sql"
    )
    print(
        f"Dataset validation OK: {len(dataset['cases'])} cases, "
        f"all reference SQL valid against the {catalog_name} catalog."
    )
    return 0


# ── Ground-truth emission ─────────────────────────────────────────────────────


async def run_emit_expected(dataset_path: Path) -> int:
    """
    Execute every reference_sql through the Stage 5 safe executor and store
    the resulting columns/rows as expected_result in the dataset file.
    """
    from backend.src.agents.text_to_sql.pipeline import build_text_to_sql_pipeline
    from backend.src.db.sql_executor import execute_query

    dataset = load_benchmark_dataset(dataset_path)
    cfg = _dataset_config(dataset)
    if not cfg.enabled or not cfg.reader_dsn:
        print("PostgreSQL is not configured/reachable; cannot emit ground truth.")
        return 2

    pipeline = await build_text_to_sql_pipeline(
        cfg=cfg, **_dataset_pipeline_kwargs(dataset)
    )

    for case in dataset.get("cases", []):
        if case.get("expected_status") != "supported":
            continue
        sql = case.get("reference_sql", "")
        pre = pipeline.validator.validate_result(sql)
        if not pre.is_valid:
            print(f"  {case['id']}: reference_sql INVALID ({pre.error_type}) — skipped")
            continue
        try:
            result = await execute_query(sql, cfg=cfg, validator=pipeline.validator)
        except Exception as exc:  # noqa: BLE001
            print(f"  {case['id']}: execution failed: {type(exc).__name__}")
            continue
        case["expected_result"] = {
            "columns": result.columns,
            "rows": result.rows,
            "row_count": result.row_count,
            "truncated": result.truncated,
        }
        print(f"  {case['id']}: {result.row_count} rows captured")

    dataset_path.write_text(
        json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Ground truth written to {dataset_path}")
    return 0


# ── Live benchmark ────────────────────────────────────────────────────────────


async def _probe_llm(llm) -> Optional[str]:
    """Return None when the provider answers, else an error description."""
    try:
        await asyncio.to_thread(
            llm.generate,
            system_prompt="Reply with the JSON object {\"ok\": true}.",
            user_prompt="ping",
        )
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"


async def run_case(
    pipeline, case: Dict[str, Any], cfg, comparison_policy: str = "strict"
) -> Dict[str, Any]:
    """Run one benchmark case through the full pipeline."""
    from backend.src.db.sql_executor import (
        DatabaseConnectionError,
        DatabaseQueryError,
        QueryTimeoutError,
        execute_query,
    )

    record: Dict[str, Any] = {
        "id": case["id"],
        "question": case["question"],
        "category": case.get("category"),
        "difficulty": case.get("difficulty"),
        "expected_status": case.get("expected_status", "supported"),
        "expected_tables": case.get("expected_tables", []),
        "expected_columns": case.get("expected_columns", []),
        "evaluated": True,
    }

    t0 = time.perf_counter()
    try:
        gen = await pipeline.generate(case["question"])
    except Exception as exc:  # noqa: BLE001
        record.update(
            {
                "status": "pipeline_error",
                "error": f"{type(exc).__name__}: {exc}",
                "e2e_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )
        return record

    record.update(
        {
            "status": gen.status.value,
            "attempts": gen.attempts,
            "correction_attempted": gen.correction_attempted,
            "duration_ms": round(gen.duration_ms, 2),
            "provider": gen.provider,
            "model": gen.model,
            "relevant_tables": gen.relevant_tables,
            "relevant_columns": gen.relevant_columns,
            "validation_status": gen.validation_status.value,
            "validation_error": gen.validation_error,
            "generated_sql": gen.generated_sql,
            "explanation": gen.explanation,
            "attempts_log": [
                a.model_dump() for a in getattr(gen, "attempts_log", [])
            ],
        }
    )

    # Execute ONLY fully validated SQL through the Stage 5 executor.
    if gen.status.value == "success" and gen.validation_status.value == "valid":
        try:
            qr = await execute_query(
                gen.generated_sql, cfg=cfg, validator=pipeline.validator
            )
            record["executed"] = True
            record["execution_time_ms"] = qr.execution_time_ms
            record["result_columns"] = qr.columns
            record["result_rows"] = qr.rows
            record["result_truncated"] = qr.truncated
        except (QueryTimeoutError, DatabaseConnectionError, DatabaseQueryError) as exc:
            record["executed"] = True
            record["execution_error"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001
            record["executed"] = True
            record["execution_error"] = f"{type(exc).__name__}: {exc}"

    # Ground-truth comparison.
    expected = case.get("expected_result")
    allow_extra = comparison_policy == "ignore_extra_columns"
    if expected and record.get("executed") and not record.get("execution_error"):
        ordered = compare_results(
            expected,
            record.get("result_columns", []),
            record.get("result_rows", []),
            order_sensitive=bool(case.get("order_sensitive")),
            allow_extra_columns=allow_extra,
        )
        unordered = compare_results(
            expected,
            record.get("result_columns", []),
            record.get("result_rows", []),
            order_sensitive=False,
            allow_extra_columns=allow_extra,
        )
        record["result_match"] = ordered["match"]
        record["semantic_match"] = unordered["match"]
        record["comparison"] = ordered
    elif expected:
        record["result_match"] = False
        record["semantic_match"] = False

    record["e2e_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    record["failure_category"] = categorize_failure(record)
    return record


async def run_benchmark(args) -> Dict[str, Any]:
    from backend.src.agents.text_to_sql.pipeline import build_text_to_sql_pipeline

    dataset = load_benchmark_dataset(args.dataset)
    cases = dataset.get("cases", [])

    # Resume: reuse completed case records from a previous run so batches do
    # not regenerate results. `--no-resume` starts fresh.
    prior_cases: Dict[str, Dict[str, Any]] = {}
    prior_meta: Dict[str, Any] = {}
    out_json = args.output_dir / "text_to_sql_benchmark.json"
    if args.resume and out_json.exists():
        try:
            prior = json.loads(out_json.read_text(encoding="utf-8"))
            prior_cases = {c["id"]: c for c in prior.get("cases", [])}
            prior_meta = prior.get("meta", {})
        except Exception:
            prior_cases, prior_meta = {}, {}
        # Results are policy-dependent: never resume across policies.
        if prior_meta.get("comparison_policy", "strict") != args.comparison_policy:
            prior_cases = {}

    pending = [c for c in cases if c["id"] not in prior_cases]
    if args.limit:
        pending = pending[: args.limit]
    n_prior = len(prior_cases)

    cfg = _dataset_config(dataset)
    if not cfg.enabled:
        return {
            "status": "not_executed",
            "reason": "PostgreSQL is not configured (POSTGRES_* / DATABASE_URL).",
            "prior_cases": list(prior_cases.values()),
        }
    if not cfg.reader_dsn:
        return {
            "status": "not_executed",
            "reason": "Reader DSN not configured; safe execution unavailable.",
            "prior_cases": list(prior_cases.values()),
        }

    pipeline = await build_text_to_sql_pipeline(
        cfg=cfg, **_dataset_pipeline_kwargs(dataset)
    )

    llm_error = await _probe_llm(pipeline.generator.llm)
    if llm_error:
        return {
            "status": "not_executed",
            "reason": f"LLM provider unavailable: {llm_error}",
            "prior_cases": list(prior_cases.values()),
        }

    case_results: List[Dict[str, Any]] = list(prior_cases.values())
    done_ids = set(prior_cases)
    total_planned = len(case_results) + len(pending)

    def _checkpoint() -> None:
        """Persist partial results after every completed case."""
        partial = {
            "status": "partial" if len(case_results) < total_planned else "ok",
            "meta": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "git_hash": _git_hash(),
                "python_version": platform.python_version(),
                "dataset_version": dataset.get("dataset_version"),
                "dataset_path": str(args.dataset),
                "case_count": len(case_results),
                "cases_planned": total_planned,
                "provider": getattr(pipeline.generator.llm, "provider_name", "unknown"),
                "model": getattr(pipeline.generator.llm, "model", "unknown"),
                "max_attempts": pipeline.generator.max_attempts,
                "max_result_rows": cfg.max_result_rows,
                "query_timeout_seconds": cfg.query_timeout_seconds,
                "resumed_from": n_prior,
                "comparison_policy": args.comparison_policy,
            },
            "metrics": aggregate_metrics(case_results),
            "failure_analysis": failure_analysis(case_results),
            "cases": case_results,
        }
        save_json(partial, out_json)
        save_csv(case_results, args.output_dir / "text_to_sql_summary.csv")
        generate_markdown(partial, args.output_dir / "text_to_sql_report.md")

    for i, case in enumerate(pending, 1):
        record = await run_case(pipeline, case, cfg, args.comparison_policy)
        case_results.append(record)
        done_ids.add(case["id"])
        print(
            f"[{len(done_ids)}/{total_planned}] {case['id']}: "
            f"status={record.get('status')} attempts={record.get('attempts')} "
            f"match={record.get('result_match')}",
            flush=True,
        )
        _checkpoint()
        if args.delay > 0 and i < len(pending):
            await asyncio.sleep(args.delay)

    metrics = aggregate_metrics(case_results)
    analysis = failure_analysis(case_results)

    covered = len(case_results)
    total_dataset = len(cases)
    return {
        "status": "ok" if covered >= total_dataset else "partial",
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_hash": _git_hash(),
            "python_version": platform.python_version(),
            "dataset_version": dataset.get("dataset_version"),
            "dataset_path": str(args.dataset),
            "case_count": covered,
            "dataset_case_count": total_dataset,
            "cases_planned": total_planned,
            "provider": getattr(pipeline.generator.llm, "provider_name", "unknown"),
            "model": getattr(pipeline.generator.llm, "model", "unknown"),
            "max_attempts": pipeline.generator.max_attempts,
            "max_result_rows": cfg.max_result_rows,
            "query_timeout_seconds": cfg.query_timeout_seconds,
            "resumed_from": n_prior,
            "comparison_policy": args.comparison_policy,
        },
        "metrics": metrics,
        "failure_analysis": analysis,
        "cases": case_results,
    }


# ── Output writers ────────────────────────────────────────────────────────────


def save_json(results: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"  → {path}", flush=True)


def save_csv(case_results: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id",
        "category",
        "difficulty",
        "status",
        "attempts",
        "correction_attempted",
        "validation_status",
        "validation_error",
        "executed",
        "execution_error",
        "result_match",
        "semantic_match",
        "failure_category",
        "duration_ms",
        "e2e_ms",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for c in case_results:
            writer.writerow({k: c.get(k) for k in fields})
    print(f"  → {path}", flush=True)


def generate_markdown(results: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = results.get("meta", {})
    metrics = results.get("metrics", {})
    lines = [
        "# DataLens Stage 7 — Text-to-SQL Benchmark Report",
        "",
        "## Run metadata",
        f"- **Timestamp**: {meta.get('timestamp', 'n/a')}",
        f"- **Git commit**: {meta.get('git_hash', 'unavailable')}",
        f"- **Python**: {meta.get('python_version', 'n/a')}",
        f"- **Dataset**: {meta.get('dataset_version', 'n/a')} ({meta.get('dataset_path', 'n/a')})",
        f"- **Provider / model**: {meta.get('provider', 'n/a')} / {meta.get('model', 'n/a')}",
        f"- **Max attempts**: {meta.get('max_attempts', 'n/a')}",
        f"- **Cases**: {meta.get('case_count', 'n/a')}",
        "",
    ]
    if results.get("status") == "not_executed":
        lines += [
            f"**Benchmark not executed**: {results.get('reason', 'unknown')}",
            "",
        ]
        path.write_text("\n".join(lines), encoding="utf-8")
        print(f"  → {path}", flush=True)
        return

    qu = metrics.get("question_understanding", {})
    sg = metrics.get("sql_generation", {})
    cl = metrics.get("correction_loop", {})
    er = metrics.get("execution_results", {})
    pf = metrics.get("performance", {})

    lines += [
        "## Metrics",
        "",
        "### Question understanding",
        f"- Supported-question detection rate: {qu.get('supported_detection_rate')} "
        f"({qu.get('reached_generation')}/{qu.get('supported_cases')} supported cases reached generation)",
        f"- Relevant table accuracy: {qu.get('relevant_table_accuracy')} "
        f"({qu.get('relevant_table_hits')}/{qu.get('reached_generation')})",
        f"- Relevant column accuracy: {qu.get('relevant_column_accuracy')} "
        f"({qu.get('relevant_column_hits')}/{qu.get('reached_generation')})",
        f"- Classification accuracy: {qu.get('classification_accuracy')} "
        f"({qu.get('classified_cases')} non-supported cases)",
        "",
        "### SQL generation",
        f"- Generation success rate: {sg.get('generation_success_rate')} (denominator: {metrics['totals']['evaluated']} evaluated cases)",
        f"- Validation success rate: {sg.get('validation_success_rate')} (denominator: {sg.get('llm_calls')} cases that invoked the LLM)",
        "",
        "### Correction loop",
        f"- Initial generation success rate: {cl.get('initial_generation_success_rate')}",
        f"- Correction success rate: {cl.get('correction_success_rate')} "
        f"({cl.get('questions_requiring_correction')} cases needed correction)",
        f"- Questions exhausting max attempts: {cl.get('questions_exhausting_attempts')}",
        f"- Average attempts: {cl.get('average_attempts')} (max observed: {cl.get('max_attempts_observed')})",
        "",
        "### Execution & results",
        f"- Execution success rate: {er.get('execution_success_rate')} "
        f"({er.get('executed_count')}/{er.get('validated_sql_count')} validated queries)",
        f"- Exact result accuracy: {er.get('exact_result_accuracy')}",
        f"- Semantic result accuracy: {er.get('semantic_result_accuracy')}",
        f"- End-to-end success rate: {er.get('end_to_end_success_rate')}",
        "",
        "### Performance",
        f"- Avg generation latency: {pf.get('avg_generation_latency_ms')} ms "
        f"(p95: {pf.get('p95_generation_latency_ms')} ms)",
        f"- Avg end-to-end latency: {pf.get('avg_end_to_end_latency_ms')} ms "
        f"(p95: {pf.get('p95_end_to_end_latency_ms')} ms)",
        f"- Avg attempts: {pf.get('avg_attempts')}",
        f"- Correction overhead: {pf.get('correction_overhead_ms')} ms",
        "",
        "## Per-category end-to-end success",
        "",
        "| Category | Total | Success | Rate |",
        "|---|---|---|---|",
    ]
    for cat, b in metrics.get("per_category", {}).items():
        lines.append(f"| {cat} | {b['total']} | {b['success']} | {b['success_rate']} |")

    lines += ["", "## Failure analysis", ""]
    analysis = results.get("failure_analysis", {})
    if not analysis:
        lines.append("No failures.")
    else:
        for cat, info in analysis.items():
            lines.append(f"- **{cat}** ({info['count']}): {', '.join(info['cases'])}")

    lines += [
        "",
        "## Per-case results",
        "",
        "| ID | Status | Attempts | Match | Category |",
        "|---|---|---|---|---|",
    ]
    for c in results.get("cases", []):
        lines.append(
            f"| {c.get('id')} | {c.get('status')} | {c.get('attempts')} "
            f"| {c.get('result_match')} | {c.get('category')} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  → {path}", flush=True)


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--limit", type=int, default=0,
                        help="Run at most N pending (not-yet-completed) cases")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Seconds to wait between cases (throttles LLM load)")
    parser.add_argument(
        "--comparison-policy",
        choices=["strict", "ignore_extra_columns"],
        default="strict",
        help="Result comparison policy: 'strict' requires exact column-count "
             "equality (Wave 5 baseline); 'ignore_extra_columns' projects "
             "actual results onto expected columns by name when extras exist",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Reuse completed cases from existing results (default)",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Ignore prior results and rerun every case",
    )
    parser.add_argument(
        "--emit-expected",
        action="store_true",
        help="Execute reference SQL and write expected_result into the dataset",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Offline dataset + reference SQL validation (no DB, no LLM)",
    )
    args = parser.parse_args()

    if args.validate_only:
        return run_validate_only(args.dataset)

    if args.emit_expected:
        return asyncio.run(run_emit_expected(args.dataset))

    results = asyncio.run(run_benchmark(args))
    out = args.output_dir
    save_json(results, out / "text_to_sql_benchmark.json")
    if results.get("status") in ("ok", "partial"):
        save_csv(results["cases"], out / "text_to_sql_summary.csv")
    generate_markdown(results, out / "text_to_sql_report.md")

    if results.get("status") == "not_executed":
        print(f"Benchmark not executed: {results.get('reason')}")
        return 2
    print(
        "End-to-end success: "
        f"{results['metrics']['execution_results']['end_to_end_success_rate']} "
        f"({results['meta'].get('case_count')}/{results['meta'].get('dataset_case_count', '?')} cases)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
