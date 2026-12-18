"""
IntelliAsk Research — Retrieval Evaluation Package
Provides metrics computation, relevance verification, and reproducible benchmarking
for dense and hybrid retrieval pipelines.

Stage 1–4 (PDF-RAG baseline):  evaluation/metrics.py, evaluation/evaluator.py
Stage 6 (chunk-ID retrieval):  evaluation/retrieval_metrics.py, evaluation/run_retrieval_benchmark.py
"""

try:
    from .metrics import (
        compute_recall_at_k,
        compute_precision_at_k,
        compute_mrr,
        compute_ndcg_at_k,
        compute_latency_stats,
        is_chunk_relevant,
    )
    from .evaluator import DenseRetrievalEvaluator

    __all__ = [
        "compute_recall_at_k",
        "compute_precision_at_k",
        "compute_mrr",
        "compute_ndcg_at_k",
        "compute_latency_stats",
        "is_chunk_relevant",
        "DenseRetrievalEvaluator",
    ]
except ImportError:
    # Legacy PDF-RAG evaluation modules not present in this environment
    # (e.g. Stage 6 container image pre-dates evaluation/metrics.py).
    # Stage 6 evaluation/retrieval_metrics.py is imported directly.
    __all__ = []
