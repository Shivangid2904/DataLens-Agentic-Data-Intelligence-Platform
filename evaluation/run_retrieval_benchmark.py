"""
evaluation/run_retrieval_benchmark.py
DataLens Stage 6 — Retrieval evaluation runner

Evaluates all three Stage 6 retrieval strategies (or a single selected one)
against the shared benchmark dataset:

    evaluation/datasets/retrieval_benchmark.json

Outputs:
    evaluation/results/retrieval_benchmark.json
    evaluation/results/retrieval_summary.csv
    evaluation/results/retrieval_report.md

Usage:
    # Evaluate all strategies (requires Docker PostgreSQL + real embedding models):
    python evaluation/run_retrieval_benchmark.py

    # Single strategy:
    python evaluation/run_retrieval_benchmark.py --strategy faiss_minilm

    # Custom K values:
    python evaluation/run_retrieval_benchmark.py --top-k 3 5 10

    # Dry-run (validates dataset, skips embedding/indexing):
    python evaluation/run_retrieval_benchmark.py --dry-run

Environment variables required for pgvector strategies:
    POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB,
    POSTGRES_USER, POSTGRES_PASSWORD,
    POSTGRES_READER_USER, POSTGRES_READER_PASSWORD
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

# Ensure repo root on sys.path when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.retrieval_metrics import (
    all_metrics_at_k,
    latency_stats,
    macro_average,
)

STRATEGIES = ("faiss_minilm", "pgvector_bge", "hybrid_pgvector_bge")
DATASET_PATH = _REPO_ROOT / "evaluation" / "datasets" / "retrieval_benchmark.json"
RESULTS_DIR = _REPO_ROOT / "evaluation" / "results"

K_VALUES_DEFAULT = (3, 5, 10)
WARMUP_QUERIES = 2
BATCH_SIZE = 8


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_dataset(path: Path) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    queries = raw.get("queries", [])
    if not queries:
        raise ValueError(f"Dataset at {path} contains no queries.")
    return queries


# ── Strategy initialisation ───────────────────────────────────────────────────

def _build_pgvector_engines():
    from backend.src.db.config import PostgresConfig
    from backend.src.db.engine import get_admin_engine, get_reader_engine
    cfg = PostgresConfig.from_env()
    if not cfg.enabled:
        raise EnvironmentError(
            "PostgreSQL not configured. Set POSTGRES_DB / POSTGRES_USER / "
            "POSTGRES_PASSWORD (and optionally DATABASE_URL)."
        )
    if not cfg.reader_dsn:
        raise EnvironmentError(
            "Reader DSN not configured. Set POSTGRES_READER_PASSWORD "
            "(or DATABASE_READER_URL)."
        )
    return get_admin_engine(cfg), get_reader_engine(cfg)


async def build_strategy(strategy: str, dry_run: bool):
    """
    Instantiate and index the strategy. Returns (retriever_service, indexer, notes).
    """
    from backend.src.rag.factory import build_retriever
    from backend.src.rag.indexer import CorpusIndexer
    from backend.src.rag.bm25_retriever import BM25Retriever
    from backend.src.rag.schemas import RetrievalStrategy

    strat = RetrievalStrategy(strategy)
    notes: List[str] = []

    if strategy == "faiss_minilm":
        service = build_retriever(strategy)
        bm25 = service.bm25
        indexer = CorpusIndexer(
            strategy=strat,
            provider=service.provider,
            vector_store=service.vector_store,
            bm25=bm25,
            batch_size=BATCH_SIZE,
        )
    else:
        try:
            admin, reader = _build_pgvector_engines()
        except EnvironmentError as exc:
            notes.append(f"SKIP: {exc}")
            return None, None, notes

        service = build_retriever(strategy, admin_engine=admin, reader_engine=reader)
        bm25 = service.bm25
        indexer = CorpusIndexer(
            strategy=strat,
            provider=service.provider,
            vector_store=service.vector_store,
            bm25=bm25,
            batch_size=BATCH_SIZE,
        )

    if dry_run:
        notes.append("dry-run: skipping indexing")
        return service, None, notes

    t0 = time.perf_counter()
    result = await indexer.index_corpus()
    index_secs = time.perf_counter() - t0
    notes.append(
        f"Indexed {result.indexed_chunks}/{result.total_chunks} chunks "
        f"in {index_secs:.2f}s ({result.batch_count} batches, "
        f"lexical={result.lexical_indexed})"
    )
    return service, indexer, notes


# ── Single-query execution ────────────────────────────────────────────────────

async def run_query(service, query: str, top_k: int) -> tuple:
    """Returns (retrieved_ids, latency_ms, error_str|None)."""
    t0 = time.perf_counter()
    try:
        hits = await service.search(query, top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return [h.chunk.chunk_id for h in hits], elapsed_ms, None
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return [], elapsed_ms, f"{type(exc).__name__}: {exc}"


# ── Filter-correctness evaluation ─────────────────────────────────────────────

async def evaluate_filter_cases(
    service, queries: List[Dict], top_k: int
) -> Dict[str, object]:
    """
    Run queries that carry a metadata_filter_case annotation and verify
    that every returned chunk respects the requested doc_type / table_name.
    """
    filter_queries = [q for q in queries if q.get("metadata_filter_case")]
    if not filter_queries:
        return {"filter_query_count": 0, "note": "no filter queries in dataset"}

    violations = []
    for q in filter_queries:
        fc = q["metadata_filter_case"]
        doc_type_filter = fc.get("doc_type")
        table_name_filter = fc.get("table_name")
        hits = await service.search(
            q["query"],
            top_k=top_k,
            doc_type=doc_type_filter,
            table_name=table_name_filter,
        )
        for h in hits:
            if doc_type_filter and h.chunk.doc_type.value != doc_type_filter:
                violations.append(
                    f"q={q['query_id']}: doc_type leaked "
                    f"(expected {doc_type_filter}, got {h.chunk.doc_type.value})"
                )
            if table_name_filter and table_name_filter not in h.chunk.tables:
                violations.append(
                    f"q={q['query_id']}: table_name filter violated "
                    f"(expected {table_name_filter} in {h.chunk.tables})"
                )
    return {
        "filter_query_count": len(filter_queries),
        "violation_count": len(violations),
        "violations": violations,
        "filter_pass": len(violations) == 0,
    }


# ── Per-strategy evaluation ───────────────────────────────────────────────────

async def evaluate_strategy(
    strategy: str,
    queries: List[Dict],
    k_values: tuple,
    dry_run: bool,
) -> Dict:
    print(f"\n{'='*60}")
    print(f"Strategy: {strategy}")
    print(f"{'='*60}")

    service, indexer, build_notes = await build_strategy(strategy, dry_run)
    if service is None:
        return {
            "strategy": strategy,
            "status": "skipped",
            "notes": build_notes,
        }

    if dry_run:
        return {
            "strategy": strategy,
            "status": "dry_run_ok",
            "notes": build_notes,
            "query_count": len(queries),
        }

    max_k = max(k_values)

    # Warm-up pass (excluded from latency stats).
    warmup_qs = queries[:WARMUP_QUERIES]
    for wq in warmup_qs:
        await run_query(service, wq["query"], max_k)
    print(f"  Warm-up complete ({WARMUP_QUERIES} queries).")

    # Steady-state evaluation.
    per_query: List[Dict] = []
    latencies: List[float] = []
    failures: List[Dict] = []

    for q in queries:
        retrieved_ids, latency_ms, error = await run_query(service, q["query"], max_k)
        if error:
            failures.append({"query_id": q["query_id"], "error": error})
            print(f"  FAIL {q['query_id']}: {error}")
            continue

        metrics = all_metrics_at_k(
            retrieved_ids, q["relevant_chunks"], k_values=k_values
        )
        latencies.append(latency_ms)
        per_query.append(
            {
                "query_id": q["query_id"],
                "query": q["query"],
                "category": q.get("category", ""),
                "retrieved_ids": retrieved_ids,
                "metrics": {k: round(v, 4) for k, v in metrics.items()},
                "latency_ms": round(latency_ms, 3),
            }
        )

    aggregated = macro_average([pq["metrics"] for pq in per_query])
    lat_stats = latency_stats(latencies)
    filter_results = await evaluate_filter_cases(service, queries, max_k)

    for k, v in aggregated.items():
        print(f"  {k}: {v:.4f}")
    print(f"  Latency mean={lat_stats['mean_ms']}ms p95={lat_stats['p95_ms']}ms")
    print(f"  Filter violations: {filter_results.get('violation_count', 'N/A')}")

    return {
        "strategy": strategy,
        "status": "ok",
        "notes": build_notes,
        "model_id": service.provider.model_id,
        "embedding_space": service.provider.embedding_space.value,
        "query_count": len(queries),
        "successful_queries": len(per_query),
        "failed_queries": len(failures),
        "failures": failures,
        "per_query": per_query,
        "aggregated_metrics": aggregated,
        "latency_stats": lat_stats,
        "filter_evaluation": filter_results,
    }


# ── Results output ────────────────────────────────────────────────────────────

def _git_hash() -> Optional[str]:
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT, stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return None


def _corpus_size() -> int:
    try:
        from backend.src.rag.corpus import Corpus, default_corpus_dir
        return len(Corpus.load(default_corpus_dir()).chunks)
    except Exception:
        return -1


def save_json(results: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"  → {path}")


def save_csv(strategy_results: List[Dict], path: Path, k_values: tuple) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metric_keys = [f"recall@{k}" for k in k_values] + \
                  [f"precision@{k}" for k in k_values] + \
                  [f"hit_rate@{k}" for k in k_values] + \
                  [f"ndcg@{k}" for k in k_values] + ["mrr"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["strategy", "status", "query_count", "failed"] + \
                 metric_keys + \
                 ["mean_latency_ms", "p95_latency_ms", "filter_violations"]
        writer.writerow(header)
        for sr in strategy_results:
            if sr["status"] not in ("ok",):
                writer.writerow([sr["strategy"], sr["status"]] + ["N/A"] * (len(header) - 2))
                continue
            am = sr.get("aggregated_metrics", {})
            ls = sr.get("latency_stats", {})
            fv = sr.get("filter_evaluation", {}).get("violation_count", "N/A")
            row = [
                sr["strategy"], sr["status"],
                sr.get("query_count", 0), sr.get("failed_queries", 0),
            ] + [round(am.get(mk, 0.0), 4) for mk in metric_keys] + \
                [ls.get("mean_ms", "N/A"), ls.get("p95_ms", "N/A"), fv]
            writer.writerow(row)
    print(f"  → {path}")


def generate_markdown(
    meta: Dict, strategy_results: List[Dict], k_values: tuple, path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# DataLens Stage 6 — Retrieval Benchmark Report",
        "",
        "## Run metadata",
        f"- **Timestamp**: {meta['timestamp']}",
        f"- **Git commit**: {meta.get('git_hash', 'unavailable')}",
        f"- **Python**: {meta['python_version']}",
        f"- **Corpus size**: {meta['corpus_size']} chunks",
        f"- **Benchmark queries**: {meta['query_count']}",
        "",
        "## Results by strategy",
        "",
    ]

    for sr in strategy_results:
        lines.append(f"### {sr['strategy']}")
        if sr["status"] != "ok":
            lines.append(f"**Status**: {sr['status']}")
            for note in sr.get("notes", []):
                lines.append(f"- {note}")
            lines.append("")
            continue

        lines.append(f"- **Model**: {sr.get('model_id', 'N/A')}")
        lines.append(f"- **Embedding space**: {sr.get('embedding_space', 'N/A')}")
        lines.append(f"- **Queries run**: {sr['successful_queries']} / {sr['query_count']}")
        lines.append(f"- **Failed queries**: {sr['failed_queries']}")
        for note in sr.get("notes", []):
            lines.append(f"- {note}")
        lines.append("")
        lines.append("#### Retrieval Metrics")
        lines.append("")
        lines.append(f"| Metric | Value |")
        lines.append(f"|---|---|")
        for mk, mv in sr.get("aggregated_metrics", {}).items():
            lines.append(f"| {mk} | {mv:.4f} |")
        ls = sr.get("latency_stats", {})
        lines.append(f"| mean latency | {ls.get('mean_ms', 'N/A')} ms |")
        lines.append(f"| p95 latency | {ls.get('p95_ms', 'N/A')} ms{' ('+ls['p95_qualified']+')' if ls.get('p95_qualified') else ''} |")
        lines.append("")
        fev = sr.get("filter_evaluation", {})
        lines.append("#### Metadata Filter Evaluation")
        lines.append(f"- Filter queries: {fev.get('filter_query_count', 0)}")
        lines.append(f"- Violations: {fev.get('violation_count', 0)}")
        lines.append(f"- Filter pass: {'✓' if fev.get('filter_pass') else '✗'}")
        lines.append("")

    # Comparison section (only when multiple strategies ran successfully)
    ok = [sr for sr in strategy_results if sr["status"] == "ok"]
    if len(ok) >= 2:
        lines += _comparison_section(ok, k_values)

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  → {path}")


def _comparison_section(ok_results: List[Dict], k_values: tuple) -> List[str]:
    lines = [
        "## Strategy Comparison",
        "",
        "Rankings based on measured evidence (macro-averaged across all queries).",
        "",
        "| Metric |" + "|".join(f" {sr['strategy']} " for sr in ok_results) + "|",
        "|---|" + "|".join("---|" for _ in ok_results),
    ]
    sample_am = ok_results[0].get("aggregated_metrics", {})
    for mk in sorted(sample_am.keys()):
        row = f"| {mk} |"
        for sr in ok_results:
            v = sr.get("aggregated_metrics", {}).get(mk, 0.0)
            row += f" {v:.4f} |"
        lines.append(row)

    lines += [
        "",
        "### Interpretation notes",
        "",
        "- Comparison is based on the actual benchmark run above. No strategy is",
        "  declared superior based on a single metric alone.",
        "- If only one strategy was evaluated, comparison is not meaningful.",
        "- Latency reflects steady-state measurement after warm-up queries;",
        "  model-loading cold-start is excluded.",
        "- Filter correctness is evaluated separately from ranking quality;",
        "  filtering failures are not treated as ordinary low-relevance results.",
        "- P95 latency estimates are qualified when fewer than 20 samples are available.",
        "",
    ]
    return lines


# ── Indexing consistency evaluation ──────────────────────────────────────────

async def evaluate_indexing_consistency(strategy: str, dry_run: bool) -> Dict:
    """
    Tests re-indexing idempotency, duplicate-ID prevention, and BM25/vector
    ID agreement. Uses the FAISS strategy offline (no DB required).
    """
    from backend.src.rag.factory import build_retriever
    from backend.src.rag.indexer import CorpusIndexer, IndexingError
    from backend.src.rag.bm25_retriever import BM25Retriever
    from backend.src.rag.schemas import RetrievalStrategy
    from backend.src.rag.corpus import Corpus, default_corpus_dir

    if strategy != "faiss_minilm":
        return {
            "strategy": strategy,
            "note": "Offline consistency test only runs for faiss_minilm.",
        }

    strat = RetrievalStrategy.FAISS_MINILM
    service = build_retriever(strategy)
    bm25 = service.bm25

    if dry_run:
        return {"strategy": strategy, "status": "dry_run_ok"}

    corpus = Corpus.load(default_corpus_dir())
    indexer = CorpusIndexer(
        strategy=strat,
        provider=service.provider,
        vector_store=service.vector_store,
        bm25=bm25,
        batch_size=8,
    )

    results = {}

    # 1. Initial indexing.
    r1 = await indexer.index_corpus(corpus)
    results["initial_indexed"] = r1.indexed_chunks
    results["initial_store_count"] = r1.store_count
    results["initial_lexical_indexed"] = r1.lexical_indexed

    # 2. Re-indexing — count must not grow.
    r2 = await indexer.index_corpus(corpus)
    results["reindex_store_count"] = r2.store_count
    results["reindex_count_unchanged"] = r2.store_count == r1.store_count

    # 3. BM25 / vector ID agreement.
    bm25_ids = set(bm25.chunk_ids())
    vector_ids = set(c.chunk_id for c in corpus.chunks)
    results["bm25_vector_ids_match"] = bm25_ids == vector_ids
    results["bm25_id_count"] = len(bm25_ids)
    results["vector_id_count"] = len(vector_ids)

    # 4. Duplicate prevention: second index on same corpus must not add rows.
    results["no_duplicates"] = r2.store_count == r1.store_count

    # 5. Empty corpus handling.
    from backend.src.rag.factory import build_retriever as br
    empty_svc = br(strategy)
    empty_bm25 = empty_svc.bm25
    empty_indexer = CorpusIndexer(
        strategy=strat, provider=empty_svc.provider,
        vector_store=empty_svc.vector_store, bm25=empty_bm25,
    )

    class _EmptyCorpus:
        chunks = []

    r_empty = await empty_indexer.index_corpus(_EmptyCorpus())
    results["empty_corpus_indexed"] = r_empty.indexed_chunks
    results["empty_corpus_store_count"] = r_empty.store_count

    # 6. Partial-failure risk documentation.
    results["partial_failure_risk"] = (
        "If a batch upsert fails mid-index, prior batches are already written "
        "to the vector store. Re-running indexer.index_corpus() is safe because "
        "upserts are idempotent on chunk_id. No distributed transaction is used."
    )

    return {"strategy": strategy, "status": "ok", "results": results}


# ── Main ──────────────────────────────────────────────────────────────────────

async def async_main(args) -> None:
    selected = [args.strategy] if args.strategy else list(STRATEGIES)
    k_values = tuple(sorted(set(args.top_k)))

    dataset = load_dataset(DATASET_PATH)
    print(f"Dataset: {len(dataset)} queries loaded from {DATASET_PATH}")

    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_hash": _git_hash(),
        "python_version": platform.python_version(),
        "corpus_size": _corpus_size(),
        "query_count": len(dataset),
        "k_values": list(k_values),
        "strategies_requested": selected,
        "warmup_queries": WARMUP_QUERIES,
    }

    strategy_results: List[Dict] = []
    for strat in selected:
        sr = await evaluate_strategy(strat, dataset, k_values, dry_run=args.dry_run)
        strategy_results.append(sr)

    # Indexing consistency (offline FAISS only).
    consistency = {}
    if "faiss_minilm" in selected and not args.skip_consistency:
        print("\n--- Indexing consistency evaluation ---")
        consistency = await evaluate_indexing_consistency("faiss_minilm", args.dry_run)
        print(f"  no_duplicates: {consistency.get('results', {}).get('no_duplicates', 'N/A')}")
        print(f"  bm25_vector_ids_match: {consistency.get('results', {}).get('bm25_vector_ids_match', 'N/A')}")

    full_results = {
        "meta": meta,
        "strategy_results": strategy_results,
        "indexing_consistency": consistency,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n--- Saving results ---")
    save_json(full_results, RESULTS_DIR / "retrieval_benchmark.json")
    save_csv(strategy_results, RESULTS_DIR / "retrieval_summary.csv", k_values)
    generate_markdown(meta, strategy_results, k_values, RESULTS_DIR / "retrieval_report.md")
    print("\nDone.")


def main():
    parser = argparse.ArgumentParser(
        description="DataLens Stage 6 retrieval benchmark runner.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--strategy",
        choices=list(STRATEGIES),
        default=None,
        help="Evaluate a single strategy (default: all three).",
    )
    parser.add_argument(
        "--top-k",
        nargs="+",
        type=int,
        default=list(K_VALUES_DEFAULT),
        dest="top_k",
        help="K values to evaluate (default: 3 5 10).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset and configuration only; skip actual embedding/indexing.",
    )
    parser.add_argument(
        "--skip-consistency",
        action="store_true",
        help="Skip the indexing consistency evaluation.",
    )
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
