"""
evaluation/retrieval_metrics.py
DataLens Stage 6 — Retrieval evaluation metrics for chunk-ID-based retrieval.

This module is NEW and distinct from the legacy evaluation/metrics.py which
operates on page-number / evidence-span relevance for the PDF-RAG pipeline.
Here relevance is determined by chunk_id membership: a retrieved chunk is
relevant when its chunk_id appears in the query's `relevant_chunks` list.

Graded relevance (nDCG):
  - Each benchmark query may carry per-chunk relevance grades 0–3.
  - When grades are present they are used for nDCG; binary relevance (grade > 0)
    is used for Recall, Precision, MRR and Hit Rate.
  - If a retrieved chunk_id is not in the benchmark annotation it has grade 0.

All metrics are defined for a single query and can be aggregated (macro-
average) over a query set by the caller.

Conventions:
  - retrieved_ids: ordered list of chunk IDs from rank-1 downward.
  - relevant_chunks: list of dicts with keys "chunk_id" and optional "grade".
  - K: cut-off depth; asserted to be >= 1.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple


# ── Type aliases ──────────────────────────────────────────────────────────────

RelevantChunk = Dict  # {"chunk_id": str, "grade": int (0-3)}
QueryResult = Dict    # {query_id, query, retrieved_ids, relevant_chunks, ...}


# ── Grade extraction helpers ─────────────────────────────────────────────────

def _grade_map(relevant_chunks: Sequence[RelevantChunk]) -> Dict[str, int]:
    """Return {chunk_id: grade} from a benchmark annotation list."""
    return {rc["chunk_id"]: int(rc.get("grade", 1)) for rc in relevant_chunks}


def _relevant_ids(relevant_chunks: Sequence[RelevantChunk]) -> set:
    """Return the set of chunk IDs with grade > 0."""
    return {rc["chunk_id"] for rc in relevant_chunks if int(rc.get("grade", 1)) > 0}


# ── Individual metrics ────────────────────────────────────────────────────────

def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_chunks: Sequence[RelevantChunk],
    k: int,
) -> float:
    """
    Recall@K = |relevant ∩ top-K retrieved| / |relevant|.

    Returns 1.0 when relevant_chunks is empty (vacuously true).
    Returns 0.0 when retrieved_ids is empty and relevant_chunks is non-empty.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    rel_ids = _relevant_ids(relevant_chunks)
    if not rel_ids:
        return 1.0
    top_k = set(retrieved_ids[:k])
    return len(rel_ids & top_k) / len(rel_ids)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_chunks: Sequence[RelevantChunk],
    k: int,
) -> float:
    """
    Precision@K = |relevant ∩ top-K retrieved| / K.

    Returns 0.0 for empty retrieved list or k < 1.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not retrieved_ids:
        return 0.0
    rel_ids = _relevant_ids(relevant_chunks)
    top_k = list(retrieved_ids[:k])
    return sum(1 for cid in top_k if cid in rel_ids) / k


def hit_rate_at_k(
    retrieved_ids: Sequence[str],
    relevant_chunks: Sequence[RelevantChunk],
    k: int,
) -> float:
    """
    Hit Rate@K = 1.0 iff any relevant chunk appears in top-K, else 0.0.
    Returns 1.0 when relevant_chunks is empty.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    rel_ids = _relevant_ids(relevant_chunks)
    if not rel_ids:
        return 1.0
    return 1.0 if any(cid in rel_ids for cid in retrieved_ids[:k]) else 0.0


def mrr(
    retrieved_ids: Sequence[str],
    relevant_chunks: Sequence[RelevantChunk],
    max_k: int = 10,
) -> float:
    """
    MRR = 1 / (rank of first relevant result within top max_k).
    Returns 0.0 if no relevant result is found within max_k.
    """
    if max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {max_k}")
    rel_ids = _relevant_ids(relevant_chunks)
    for rank, cid in enumerate(retrieved_ids[:max_k], start=1):
        if cid in rel_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_chunks: Sequence[RelevantChunk],
    k: int,
) -> float:
    """
    nDCG@K using graded relevance from the benchmark annotation.

    DCG@K  = Σ_{i=1}^{K} (2^grade_i - 1) / log2(i + 1)
    IDCG@K = DCG@K of the ideal ranking (grades sorted descending).
    nDCG@K = DCG@K / IDCG@K  (0.0 when IDCG == 0).

    Retrieved chunk IDs not in relevant_chunks get grade 0.
    Binary relevance (grade ∈ {0,1}) and graded relevance (grade ∈ {0,1,2,3})
    both work; binary nDCG == a normalised version of AP.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    grades = _grade_map(relevant_chunks)
    actual = [grades.get(cid, 0) for cid in retrieved_ids[:k]]
    ideal = sorted(grades.values(), reverse=True)[:k]

    def dcg(scores: List[int]) -> float:
        return sum(
            (2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(scores)
        )

    idcg = dcg(ideal)
    return dcg(actual) / idcg if idcg > 0 else 0.0


# ── Multi-K convenience wrapper ───────────────────────────────────────────────

def all_metrics_at_k(
    retrieved_ids: Sequence[str],
    relevant_chunks: Sequence[RelevantChunk],
    k_values: Sequence[int] = (1, 3, 5, 10),
    mrr_max_k: int = 10,
) -> Dict[str, float]:
    """
    Compute every metric at each K value and MRR.

    Returns a flat dict keyed like:
        "recall@3", "precision@5", "hit_rate@1", "ndcg@10", "mrr"
    """
    for k in k_values:
        if k < 1:
            raise ValueError(f"All k_values must be >= 1; got {k}")
    result: Dict[str, float] = {}
    for k in k_values:
        result[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_chunks, k)
        result[f"precision@{k}"] = precision_at_k(retrieved_ids, relevant_chunks, k)
        result[f"hit_rate@{k}"] = hit_rate_at_k(retrieved_ids, relevant_chunks, k)
        result[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, relevant_chunks, k)
    result["mrr"] = mrr(retrieved_ids, relevant_chunks, max_k=mrr_max_k)
    return result


# ── Macro-average aggregation ─────────────────────────────────────────────────

def macro_average(per_query_metrics: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """
    Compute macro-averaged (simple mean) metrics over all queries.

    Each key in the output corresponds to the arithmetic mean across queries;
    all queries are weighted equally regardless of |relevant_chunks|.
    Returns {} for an empty input.
    """
    if not per_query_metrics:
        return {}
    keys = per_query_metrics[0].keys()
    n = len(per_query_metrics)
    return {
        k: round(sum(qm[k] for qm in per_query_metrics) / n, 6)
        for k in keys
    }


# ── Latency statistics ────────────────────────────────────────────────────────

def latency_stats(latencies_ms: Sequence[float]) -> Dict[str, object]:
    """
    Summary statistics for query latency samples (all in milliseconds).

    Returns:
        count, mean_ms, median_ms, p95_ms, min_ms, max_ms.
        When n < 20, qualifies the p95 estimate as unreliable.
    """
    if not latencies_ms:
        return {
            "count": 0,
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "p95_qualified": "insufficient samples",
            "min_ms": None,
            "max_ms": None,
        }
    s = sorted(float(x) for x in latencies_ms)
    n = len(s)
    mean = sum(s) / n
    median = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0
    p95_idx = max(0, min(n - 1, math.ceil(0.95 * n) - 1))
    p95 = s[p95_idx]
    p95_note = None if n >= 20 else f"based on only {n} sample(s); estimate unreliable"
    return {
        "count": n,
        "mean_ms": round(mean, 3),
        "median_ms": round(median, 3),
        "p95_ms": round(p95, 3),
        "p95_qualified": p95_note,
        "min_ms": round(s[0], 3),
        "max_ms": round(s[-1], 3),
    }
