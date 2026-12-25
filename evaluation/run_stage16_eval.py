"""
evaluation/run_stage16_eval.py
DataLens Stage 16 — Retrieval grounding, dataset isolation, and answer-
verification evaluation.

Modes:

  --retrieval   Run the per-dataset retrieval benchmarks (Recall@K,
                Precision@K, HitRate@K, nDCG@K, MRR, latency) through the
                live DatasetScopedRetriever + pgvector hybrid stack, and
                measure dataset isolation (fraction of returned chunks that
                belong to the queried dataset's corpus).

  --routing     Run each text-to-SQL benchmark question through the
                dataset's question analyzer and measure relevant-table
                accuracy (expected_tables ⊆ detected relevant_tables),
                matching the Stage 7 metric definition.

  --answer FILE Score a JSONL of graph responses containing
                `verified_answer` payloads: claim grounding rate, citation
                support, uncertainty rate. Produces no LLM calls itself.

  --graph-bench Run the text-to-SQL benchmark cases through the compiled
                LangGraph workflow under three ablation configurations:
                  baseline   — Stage 15 (no evidence injection, no composer)
                  retrieval  — evidence injected into prompts, no composer
                  verified   — evidence + composer/verifier
                Requires live Ollama + PostgreSQL. Slow; run deliberately.

Outputs land in evaluation/results/stage16_<mode>/ unless --output-dir is
given. Original Stage 15 artifacts are never overwritten.

Environment: POSTGRES_* / CHINOOK_* / ORBITIQ_* as usual; run inside the
backend container (or any host that can reach PostgreSQL + Ollama).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.retrieval_metrics import (
    all_metrics_at_k,
    latency_stats,
    macro_average,
)

DATASETS_DIR = _REPO_ROOT / "evaluation" / "datasets"
RESULTS_DIR = _REPO_ROOT / "evaluation" / "results"

RETRIEVAL_BENCHMARKS = {
    "chinook": DATASETS_DIR / "retrieval_benchmark.json",
    "orbitiq": DATASETS_DIR / "orbitiq_retrieval_benchmark.json",
}
SQL_BENCHMARKS = {
    "chinook": DATASETS_DIR / "text_to_sql_benchmark.json",
    "orbitiq": DATASETS_DIR / "orbitiq_benchmark.json",
}

TOP_K_VALUES = (1, 3, 5, 10)


# ── Dataset loading ───────────────────────────────────────────────────────────


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _benchmark_queries(path: Path) -> List[Dict[str, Any]]:
    data = _load_json(path)
    return data.get("queries") or data.get("cases") or []


# ── Retrieval evaluation ─────────────────────────────────────────────────────


async def _eval_retrieval_dataset(
    key: str,
    bench_path: Path,
    *,
    max_k: int,
) -> Dict[str, Any]:
    from backend.src.datasets import get_profile
    from backend.src.db.config import PostgresConfig
    from backend.src.mcp_servers.context import (
        _build_retriever_for,
        _prime_bm25,
    )
    from backend.src.rag.corpus import Corpus
    from backend.src.rag.scoped_retriever import DatasetScopedRetriever

    profile = get_profile(key)
    cfg = PostgresConfig.from_env(
        env_prefix=profile.env_prefix.upper(),
        legacy=(key == "chinook"),
    )
    if not cfg.enabled:
        return {"dataset": key, "error": "postgresql not configured"}

    inner = await _build_retriever_for(cfg, "hybrid_pgvector_bge")
    if inner is None:
        return {"dataset": key, "error": "retriever build failed"}
    _prime_bm25(inner, key)
    retriever = DatasetScopedRetriever(inner, key)

    corpus_ids = set(Corpus.load_dataset(key).chunk_ids())
    queries = _benchmark_queries(bench_path)

    per_query: List[Dict[str, float]] = []
    latencies: List[float] = []
    isolation_hits = 0
    isolation_total = 0
    rows_out: List[Dict[str, Any]] = []

    for q in queries:
        qid = q.get("query_id") or q.get("id")
        text = q.get("query") or q.get("question")
        relevant = q.get("relevant_chunks") or []
        t0 = time.perf_counter()
        hits = await retriever.search(text, top_k=max_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        retrieved_ids = [h.chunk.chunk_id for h in hits]
        for cid in retrieved_ids:
            isolation_total += 1
            if cid in corpus_ids:
                isolation_hits += 1

        metrics = all_metrics_at_k(retrieved_ids, relevant, TOP_K_VALUES)
        metrics["mrr"] = metrics.get("mrr", 0.0)
        per_query.append(metrics)
        rows_out.append(
            {
                "query_id": qid,
                "query": text,
                "retrieved_ids": retrieved_ids,
                "relevant_chunks": relevant,
                "latency_ms": round(elapsed_ms, 2),
                **{k: round(v, 4) for k, v in metrics.items()},
            }
        )

    return {
        "dataset": key,
        "strategy": "hybrid_pgvector_bge",
        "query_count": len(queries),
        "max_k": max_k,
        "metrics": macro_average(per_query),
        "latency": latency_stats(latencies),
        "dataset_isolation": {
            "hits": isolation_hits,
            "total": isolation_total,
            "rate": round(isolation_hits / isolation_total, 4)
            if isolation_total
            else None,
        },
        "per_query": rows_out,
    }


# ── Routing / analyzer evaluation ────────────────────────────────────────────


async def _eval_routing_dataset(
    key: str, bench_path: Path
) -> Dict[str, Any]:
    from backend.src.datasets import get_profile
    from backend.src.db.config import PostgresConfig
    from backend.src.mcp_servers.context import build_dataset_context

    profile = get_profile(key)
    cfg = PostgresConfig.from_env(
        env_prefix=profile.env_prefix.upper(),
        legacy=(key == "chinook"),
    )
    if not cfg.enabled:
        return {"dataset": key, "error": "postgresql not configured"}

    ctx = await build_dataset_context(profile, pg_config=cfg)
    if ctx.text_to_sql is None:
        return {"dataset": key, "error": "text_to_sql pipeline unavailable"}

    cases = _load_json(bench_path).get("cases", [])
    table_hits = 0
    column_hits = 0
    reached = 0
    supported = 0
    per_case: List[Dict[str, Any]] = []

    for case in cases:
        question = case.get("question", "")
        try:
            understanding = await ctx.text_to_sql.analyzer.analyze(question)
        except Exception as exc:
            per_case.append(
                {"id": case.get("id"), "error": type(exc).__name__}
            )
            continue
        reached += 1
        if understanding.support_status.value == "supported":
            supported += 1
        expected_tables = {t.lower() for t in case.get("expected_tables", [])}
        actual_tables = {
            t.table_name.lower() for t in understanding.relevant_tables
        }
        expected_cols = {c.lower() for c in case.get("expected_columns", [])}
        actual_cols = {
            f"{c.table_name}.{c.column_name}".lower()
            for c in understanding.relevant_columns
        }
        table_ok = expected_tables <= actual_tables if expected_tables else None
        col_ok = expected_cols <= actual_cols if expected_cols else None
        if table_ok:
            table_hits += 1
        if col_ok:
            column_hits += 1
        per_case.append(
            {
                "id": case.get("id"),
                "expected_tables": sorted(expected_tables),
                "actual_tables": sorted(actual_tables),
                "table_ok": table_ok,
                "column_ok": col_ok,
            }
        )

    return {
        "dataset": key,
        "case_count": len(cases),
        "analyzer_reached": reached,
        "supported_rate": round(supported / reached, 4) if reached else None,
        "relevant_table_accuracy": round(table_hits / reached, 4)
        if reached
        else None,
        "relevant_column_accuracy": round(column_hits / reached, 4)
        if reached
        else None,
        "table_hits": table_hits,
        "column_hits": column_hits,
        "per_case": per_case,
    }


# ── Answer-verification scoring (consumes recorded graph responses) ──────────


def _eval_answer_file(path: Path) -> Dict[str, Any]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    total = len(rows)
    with_va = 0
    status_counts: Dict[str, int] = {}
    claim_total = claim_supported = 0
    doc_claims = doc_supported = 0
    citation_supported = 0
    uncertainty = 0

    for r in rows:
        va = r.get("verified_answer")
        if not va:
            continue
        with_va += 1
        status_counts[va.get("status", "?")] = (
            status_counts.get(va.get("status", "?"), 0) + 1
        )
        if va.get("uncertainty"):
            uncertainty += 1
        for c in va.get("claims") or []:
            claim_total += 1
            if c.get("status") == "supported":
                claim_supported += 1
            if c.get("kind") == "documental":
                doc_claims += 1
                if c.get("status") == "supported":
                    doc_supported += 1
                    if c.get("citations"):
                        citation_supported += 1

    return {
        "responses": total,
        "with_verified_answer": with_va,
        "verified_answer_rate": round(with_va / total, 4) if total else None,
        "status_counts": status_counts,
        "claim_grounding_rate": round(claim_supported / claim_total, 4)
        if claim_total
        else None,
        "document_claim_support_rate": round(doc_supported / doc_claims, 4)
        if doc_claims
        else None,
        "citation_resolution_rate": round(
            citation_supported / doc_supported, 4
        )
        if doc_supported
        else None,
        "uncertainty_rate": round(uncertainty / with_va, 4) if with_va else None,
    }


# ── Graph ablation benchmark ─────────────────────────────────────────────────


ABLATIONS = {
    "baseline": {"inject_evidence": False, "composer": False},
    "retrieval": {"inject_evidence": True, "composer": False},
    "verified": {"inject_evidence": True, "composer": True},
}


def _understanding_fields(state: Dict[str, Any]) -> Dict[str, Any]:
    """Extract analyzer fields from the final graph state (object or dict)."""
    u = state.get("understanding")
    if u is None:
        return {}
    get = u.get if isinstance(u, dict) else lambda k, d=None: getattr(u, k, d)
    rel_tables = get("relevant_tables") or []
    rel_cols = get("relevant_columns") or []

    def _name(obj, *keys):
        for k in keys:
            v = obj.get(k) if isinstance(obj, dict) else getattr(obj, k, None)
            if v is not None:
                return v
        return None

    tables = [
        str(_name(t, "table_name", "name") or "") for t in rel_tables
    ]
    columns = []
    for c in rel_cols:
        t_name = _name(c, "table_name", "table")
        c_name = _name(c, "column_name", "column")
        if t_name is not None and c_name is not None:
            columns.append(f"{t_name}.{c_name}")
    support = get("support_status")
    support_val = getattr(support, "value", support)
    return {
        "support_status": support_val,
        "is_ambiguous": bool(get("is_ambiguous", False)),
        "relevant_tables": [t for t in tables if t],
        "relevant_columns": [c.lower() for c in columns],
    }


def _failure_category(status: Optional[str]) -> str:
    return {
        "completed": "none",
        "abstained": "unsupported_or_ambiguous",
        "generation_failed": "sql_generation_failure",
        "validation_failed": "sql_validation_failure",
        "semantic_failed": "semantic_verification_failure",
        "execution_failed": "execution_failure",
    }.get(status or "", "unknown")


def _aggregate_ablation(case_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-case rows into the Stage 16 ablation metric block.

    Denominators are explicit in every rate field name.
    """
    n = len(case_rows)
    if not n:
        return {"cases": 0}
    status_counts: Dict[str, int] = {}
    for r in case_rows:
        s = r.get("status") or "unknown"
        status_counts[s] = status_counts.get(s, 0) + 1

    completed = [r for r in case_rows if r.get("status") == "completed"]
    executed = [r for r in case_rows if r.get("executed")]
    reached_gen = [r for r in case_rows if r.get("reached_generation")]
    needed_corr = [r for r in case_rows if (r.get("attempts") or 0) > 1]

    table_hits = sum(1 for r in reached_gen if r.get("table_ok"))
    col_hits = sum(1 for r in reached_gen if r.get("col_ok"))
    result_hits = sum(1 for r in completed if r.get("result_match"))
    semantic_hits = sum(1 for r in completed if r.get("semantic_match"))

    latencies = [float(r["latency_ms"]) for r in case_rows]

    # Verified-answer stats (only the `verified` ablation populates these).
    with_va = [r for r in case_rows if r.get("verified_answer")]
    va_status: Dict[str, int] = {}
    claims_total = claims_supported = 0
    doc_total = doc_supported = 0
    citations_total = 0
    uncertainty = 0
    for r in with_va:
        va = r["verified_answer"] or {}
        st = va.get("status", "?")
        va_status[st] = va_status.get(st, 0) + 1
        if va.get("uncertainty"):
            uncertainty += 1
        citations_total += len(va.get("citations") or [])
        for c in va.get("claims") or []:
            claims_total += 1
            if c.get("status") == "supported":
                claims_supported += 1
            if c.get("kind") == "documental":
                doc_total += 1
                if c.get("status") == "supported":
                    doc_supported += 1

    return {
        "cases": n,
        "status_counts": status_counts,
        # Denominator for all *_of_cases rates is n.
        "completed_of_cases": len(completed),
        "e2e_success_rate_of_cases": round(len(completed) / n, 4),
        "executed": len(executed),
        "execution_errors": sum(
            1 for r in case_rows if r.get("status") == "execution_failed"
        ),
        "reached_generation": len(reached_gen),
        "result_match_of_completed": result_hits,
        "result_match_rate_of_completed": round(
            result_hits / len(completed), 4
        )
        if completed
        else None,
        "semantic_match_of_completed": semantic_hits,
        "semantic_match_rate_of_completed": round(
            semantic_hits / len(completed), 4
        )
        if completed
        else None,
        "relevant_table_accuracy_of_reached": round(
            table_hits / len(reached_gen), 4
        )
        if reached_gen
        else None,
        "relevant_column_accuracy_of_reached": round(
            col_hits / len(reached_gen), 4
        )
        if reached_gen
        else None,
        "correction_cases_attempts_gt1": len(needed_corr),
        "mean_attempts": round(
            sum(float(r.get("attempts") or 0) for r in case_rows) / n, 3
        ),
        "latency": latency_stats(latencies),
        "evidence_injected_rate_of_cases": round(
            sum(1 for r in case_rows if r.get("evidence_injected")) / n, 4
        ),
        "verified_answer": {
            "with_verified_answer": len(with_va),
            "fallback_completed_without_va": len(completed) - len(with_va),
            "status_counts": va_status,
            "claims_total": claims_total,
            "claims_supported": claims_supported,
            "claim_grounding_rate": round(
                claims_supported / claims_total, 4
            )
            if claims_total
            else None,
            "document_claims": doc_total,
            "document_claims_supported": doc_supported,
            "document_support_rate": round(doc_supported / doc_total, 4)
            if doc_total
            else None,
            "citations_total": citations_total,
            "uncertainty_count": uncertainty,
        },
    }


async def _eval_graph_bench(
    datasets: List[str],
    max_cases: Optional[int],
    out_dir: Optional[Path] = None,
    rep_index: int = 0,
) -> Dict[str, Any]:
    """Run benchmark cases through the compiled graph per ablation.

    Uses graph.ainvoke directly (rather than run_question) so the final
    state — including `understanding` — is available for analyzer accuracy
    metrics. Writes a partial JSON checkpoint and the verified-answer JSONL
    after every case so interrupted runs preserve results.
    """
    from backend.src.agents.answer import AnswerComposer
    from backend.src.datasets import get_profile
    from backend.src.db.config import load_database_configs
    from backend.src.graph.workflow import (
        _initial_state,
        build_datalens_graph,
    )
    from backend.src.mcp_servers.context import build_dataset_context
    from evaluation.text_to_sql_eval import compare_results

    configs = load_database_configs()
    out: Dict[str, Any] = {}
    va_rows: List[Dict[str, Any]] = []

    def _checkpoint() -> None:
        if out_dir is None:
            return
        # Refresh partial aggregates so checkpoints stay meaningful even
        # when the run is interrupted mid-dataset.
        for ds in out.values():
            if isinstance(ds, dict) and isinstance(ds.get("cases"), dict):
                ds["ablation"] = {
                    ab: _aggregate_ablation(rows)
                    for ab, rows in ds["cases"].items()
                }
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "graph_ablation_partial.json").write_text(
            json.dumps(
                {"stage": "stage16", "sections": {"graph_ablation": out}},
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        with open(
            out_dir / "verified_answers.jsonl", "w", encoding="utf-8"
        ) as fh:
            for r in va_rows:
                fh.write(json.dumps(r, default=str) + "\n")

    for key in datasets:
        profile = get_profile(key)
        cfg = configs.get(key)
        if cfg is None or not cfg.enabled:
            out[key] = {"error": "postgresql not configured"}
            continue
        ctx = await build_dataset_context(profile, pg_config=cfg)
        if ctx.text_to_sql is None:
            out[key] = {"error": "text_to_sql pipeline unavailable"}
            continue

        cases = _load_json(SQL_BENCHMARKS[key]).get("cases", [])
        if max_cases:
            cases = cases[:max_cases]

        llm = ctx.text_to_sql.generator.llm
        ablation_names = list(ABLATIONS)
        graphs: Dict[str, Any] = {}
        for ab_name, ab in ABLATIONS.items():
            composer = (
                AnswerComposer(llm=ctx.text_to_sql.generator.llm)
                if ab["composer"]
                else None
            )
            graphs[ab_name] = build_datalens_graph(
                ctx.text_to_sql,
                retriever=ctx.retriever,
                answer_composer=composer,
                inject_evidence=ab["inject_evidence"],
            )

        case_rows_by_ab: Dict[str, list] = {
            name: [] for name in ablation_names
        }
        dataset_out: Dict[str, Any] = {
            "meta": {
                "provider": getattr(llm, "provider_name", "unknown"),
                "model": getattr(llm, "model", "unknown"),
                "max_attempts": ctx.text_to_sql.llm_settings.max_attempts,
                "comparison_policy": "strict",
                "ablation_configs": ABLATIONS,
                "warmup": (
                    "one untimed baseline-config run of the first case per "
                    "dataset; excluded from all metrics"
                ),
                "execution_order": (
                    "per-case rotation over baseline/retrieval/verified "
                    "(A-B-C, B-C-A, C-A-B) offset by rep_index; every case "
                    "row records seq, started_at and finished_at"
                ),
                "rep_index": rep_index,
            },
            "ablation": {},
            "cases": case_rows_by_ab,
        }
        out[key] = dataset_out

        # Untimed warm-up: exercises analyzer/generator/executor/retriever
        # once so cold-start latency does not land on the first benchmark
        # case. The result is discarded and never recorded.
        if cases:
            try:
                await graphs["baseline"].ainvoke(
                    _initial_state(cases[0]["question"])
                )
            except Exception:
                pass
            _checkpoint()

        run_seq = 0
        for case_index, case in enumerate(cases):
            order = [
                ablation_names[
                    (case_index + rep_index + j) % len(ablation_names)
                ]
                for j in range(len(ablation_names))
            ]
            for ab_name in order:
                graph = graphs[ab_name]
                t0 = time.perf_counter()
                started_at = datetime.now(timezone.utc).isoformat()
                try:
                    final_state = await graph.ainvoke(
                        _initial_state(case["question"])
                    )
                    resp = final_state.get("response") or {}
                except Exception as exc:
                    final_state = {}
                    resp = {
                        "status": "error",
                        "error_message": type(exc).__name__,
                    }
                elapsed = (time.perf_counter() - t0) * 1000.0
                finished_at = datetime.now(timezone.utc).isoformat()
                expected = case.get("expected_result") or {}
                ordered = compare_results(
                    expected,
                    resp.get("columns") or [],
                    resp.get("rows") or [],
                    order_sensitive=bool(case.get("order_sensitive")),
                )
                unordered = compare_results(
                    expected,
                    resp.get("columns") or [],
                    resp.get("rows") or [],
                    order_sensitive=False,
                )
                va = resp.get("verified_answer") or None
                if va is not None:
                    va_rows.append(
                        {
                            "id": case.get("id"),
                            "dataset": key,
                            "ablation": ab_name,
                            "status": resp.get("status"),
                            "verified_answer": va,
                        }
                    )
                uf = _understanding_fields(final_state)
                attempts = resp.get("attempts") or 0
                status = resp.get("status")
                executed = status in ("completed", "execution_failed")
                rel_tables = [
                    t.lower() for t in uf.get("relevant_tables", [])
                ]
                rel_cols = [
                    c.lower() for c in uf.get("relevant_columns", [])
                ]
                exp_tables = {
                    t.lower() for t in case.get("expected_tables", [])
                }
                exp_cols = {
                    c.lower() for c in case.get("expected_columns", [])
                }
                table_ok = (
                    exp_tables <= set(rel_tables) if exp_tables else None
                )
                col_ok = exp_cols <= set(rel_cols) if exp_cols else None
                outcomes = [
                    e.get("outcome")
                    for e in resp.get("attempts_log") or []
                    if isinstance(e, dict)
                ]
                claims = (va or {}).get("claims") or []
                case_rows_by_ab[ab_name].append(
                    {
                        "id": case.get("id"),
                        "seq": run_seq,
                        "started_at": started_at,
                        "finished_at": finished_at,
                        "question": case.get("question"),
                        "status": status,
                        "failure_category": _failure_category(status),
                        "error_message": resp.get("error_message"),
                        "attempts": attempts,
                        "attempt_outcomes": outcomes,
                        "reached_generation": attempts > 0,
                        "support_status": uf.get("support_status"),
                        "is_ambiguous": uf.get("is_ambiguous"),
                        "relevant_tables": uf.get("relevant_tables", []),
                        "relevant_columns": uf.get("relevant_columns", []),
                        "expected_tables": sorted(exp_tables),
                        "expected_columns": sorted(exp_cols),
                        "table_ok": table_ok,
                        "col_ok": col_ok,
                        "executed": executed,
                        "execution_error": (
                            resp.get("error_message")
                            if status == "execution_failed"
                            else None
                        ),
                        "result_match": ordered.get("match"),
                        "result_match_reason": ordered.get("reason"),
                        "semantic_match": unordered.get("match"),
                        "latency_ms": round(elapsed, 1),
                        "evidence_injected": bool(resp.get("evidence_block")),
                        "selected_evidence_count": len(
                            resp.get("selected_evidence") or []
                        ),
                        "verified_status": (va or {}).get("status"),
                        "claims_total": len(claims),
                        "claims_supported": sum(
                            1
                            for c in claims
                            if c.get("status") == "supported"
                        ),
                        "unverified_claims": len(
                            (va or {}).get("unverified_claims") or []
                        ),
                        "verified_answer": va,
                    }
                )
                run_seq += 1
                _checkpoint()
        _checkpoint()

    _checkpoint()
    return out


# ── Reporting ─────────────────────────────────────────────────────────────────


def _write_report(
    out_dir: Path, payload: Dict[str, Any], title: str
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage16_eval.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    lines = [f"# {title}", ""]
    lines.append(f"- Timestamp: {payload.get('timestamp')}")
    lines.append("")
    for section, data in payload.get("sections", {}).items():
        lines.append(f"## {section}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(data, indent=2, default=str)[:8000])
        lines.append("```")
        lines.append("")
    (out_dir / "stage16_eval_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


async def _main_async(args: argparse.Namespace) -> int:
    timestamp = datetime.now(timezone.utc).isoformat()
    sections: Dict[str, Any] = {}
    out_dir = Path(args.output_dir) if args.output_dir else (
        RESULTS_DIR / f"stage16_{datetime.now():%Y%m%d_%H%M%S}"
    )

    if args.retrieval or args.routing:
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
        if args.retrieval:
            for key in datasets:
                bench = RETRIEVAL_BENCHMARKS.get(key)
                if bench is None or not bench.exists():
                    sections[f"retrieval:{key}"] = {
                        "error": "no retrieval benchmark dataset"
                    }
                    continue
                sections[f"retrieval:{key}"] = await _eval_retrieval_dataset(
                    key, bench, max_k=max(TOP_K_VALUES)
                )
        if args.routing:
            for key in datasets:
                bench = SQL_BENCHMARKS.get(key)
                if bench is None or not bench.exists():
                    sections[f"routing:{key}"] = {
                        "error": "no sql benchmark dataset"
                    }
                    continue
                sections[f"routing:{key}"] = await _eval_routing_dataset(
                    key, bench
                )

    if args.answer:
        sections["answer_verification"] = _eval_answer_file(
            Path(args.answer)
        )

    if args.graph_bench:
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
        sections["graph_ablation"] = await _eval_graph_bench(
            datasets, args.max_cases, out_dir=out_dir,
            rep_index=getattr(args, "rep_index", 0),
        )

    payload = {
        "stage": "stage16",
        "timestamp": timestamp,
        "modes": {
            "retrieval": args.retrieval,
            "routing": args.routing,
            "answer": args.answer,
            "graph_bench": args.graph_bench,
        },
        "sections": sections,
    }

    title = "DataLens Stage 16 — Evaluation"
    _write_report(out_dir, payload, title)
    # Also write the per-query CSV for retrieval sections.
    csv_path = out_dir / "retrieval_per_query.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset", "query_id", "query", "latency_ms"])
        for name, data in sections.items():
            if not name.startswith("retrieval:"):
                continue
            for row in data.get("per_query", []):
                writer.writerow(
                    [
                        data.get("dataset"),
                        row.get("query_id"),
                        row.get("query"),
                        row.get("latency_ms"),
                    ]
                )
    graph_csv = out_dir / "graph_ablation_cases.csv"
    with open(graph_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "dataset", "ablation", "id", "status", "failure_category",
                "attempts", "reached_generation", "table_ok", "col_ok",
                "executed", "result_match", "semantic_match",
                "verified_status", "claims_supported", "claims_total",
                "evidence_injected", "latency_ms",
            ]
        )
        ga = sections.get("graph_ablation") or {}
        for ds_key, ds_data in ga.items():
            if not isinstance(ds_data, dict):
                continue
            for ab_name, rows in (ds_data.get("cases") or {}).items():
                for r in rows:
                    writer.writerow(
                        [
                            ds_key, ab_name, r.get("id"), r.get("status"),
                            r.get("failure_category"), r.get("attempts"),
                            r.get("reached_generation"), r.get("table_ok"),
                            r.get("col_ok"), r.get("executed"),
                            r.get("result_match"), r.get("semantic_match"),
                            r.get("verified_status"),
                            r.get("claims_supported"), r.get("claims_total"),
                            r.get("evidence_injected"), r.get("latency_ms"),
                        ]
                    )
    print(f"Wrote {out_dir / 'stage16_eval.json'}")
    print(f"Wrote {out_dir / 'stage16_eval_report.md'}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {graph_csv}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retrieval",
        action="store_true",
        help="Run retrieval benchmarks (Recall/MRR/nDCG/latency/isolation).",
    )
    parser.add_argument(
        "--routing",
        action="store_true",
        help="Run analyzer relevant-table accuracy per dataset.",
    )
    parser.add_argument(
        "--answer",
        metavar="FILE.jsonl",
        help="Score recorded verified_answer payloads (JSONL).",
    )
    parser.add_argument(
        "--graph-bench",
        action="store_true",
        help="Run text-to-SQL cases through the graph in 3 ablations (slow).",
    )
    parser.add_argument(
        "--datasets",
        default="chinook,orbitiq",
        help="Comma-separated dataset keys (default: chinook,orbitiq).",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Limit cases per dataset for --graph-bench smoke runs.",
    )
    parser.add_argument(
        "--rep-index",
        type=int,
        default=0,
        help="Repetition index for --graph-bench; offsets the per-case "
        "A/B/C rotation so repeated runs do not share execution order.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: evaluation/results/stage16_<ts>).",
    )
    args = parser.parse_args()
    if not (args.retrieval or args.routing or args.answer or args.graph_bench):
        parser.error("select at least one mode")
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    sys.exit(main())
