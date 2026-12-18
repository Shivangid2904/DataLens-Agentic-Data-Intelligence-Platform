"""
backend/src/rag/rrf.py
DataLens Stage 6 — Reciprocal Rank Fusion over the common retrieval schema

Algorithm and determinism contract are a faithful port of the proven baseline
implementation ``backend.src.baseline.qa_engine.reciprocal_rank_fusion``:

    RRF_score(chunk) = sum_{m in M} 1.0 / (rrf_k + rank_m(chunk))

with 1-based ranks, per-list duplicate suppression, global deduplication by
chunk id, and the baseline's deterministic tie-breaking:

    1. RRF score descending,
    2. earliest cross-list discovery order,
    3. chunk_id ascending.

The baseline function itself is left untouched (it serves the legacy FAISS
pipeline and mutates a `.score` attribute on legacy Chunk objects, which the
pydantic v2 DocumentChunk model forbids).  This module applies the identical
fusion semantics to Stage 6 `RetrievedChunk` / `DocumentChunk` inputs and
returns new RetrievedChunk instances whose `score` is the fused RRF score,
`rank` is the fused 1-based position, and whose underlying DocumentChunk
objects are reused untouched — every metadata field survives fusion.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

from backend.src.rag.schemas import (
    DocumentChunk,
    RetrievalStrategy,
    RetrievedChunk,
)

DEFAULT_RRF_K: int = 60

# Inputs may be component results (RetrievedChunk) or bare corpus chunks
# (DocumentChunk, e.g. fusing raw store hits before scoring).
FusableItem = Union[RetrievedChunk, DocumentChunk]


def rrf_score(rank: int, rrf_k: int = DEFAULT_RRF_K) -> float:
    """Single-list reciprocal-rank contribution for a 1-based `rank`."""
    if rank < 1:
        raise ValueError(f"rank must be >= 1 (1-based), got {rank}")
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k}")
    return 1.0 / (rrf_k + rank)


def _chunk_of(item: FusableItem) -> DocumentChunk:
    """Return the DocumentChunk carried by either input shape."""
    if isinstance(item, RetrievedChunk):
        return item.chunk
    if isinstance(item, DocumentChunk):
        return item
    raise TypeError(
        f"RRF inputs must be RetrievedChunk or DocumentChunk; "
        f"got {type(item).__name__}"
    )


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[FusableItem]],
    top_k: int = 10,
    rrf_k: int = DEFAULT_RRF_K,
    strategy: Optional[RetrievalStrategy] = RetrievalStrategy.HYBRID_PGVECTOR_BGE,
) -> List[RetrievedChunk]:
    """
    Fuse two or more ranked lists into one deterministic ranking.

    Behaviour (mirrors the baseline exactly):
      - Empty lists are skipped; all-empty input yields [].
      - A chunk appearing multiple times within ONE list contributes only its
        best (earliest) rank term from that list.
      - A chunk appearing in several lists accumulates one term per list.
      - Each unique chunk_id appears at most once in the output.
      - Output order: fused score desc, then discovery order, then chunk_id.
      - `top_k` is clamped to [1, number of unique candidates].
      - The original DocumentChunk objects are reused (never copied or
        mutated), so all metadata — tables, columns, doc_type, source,
        embedding_space — is preserved verbatim.

    Args:
        ranked_lists: Ranked candidate sequences (dense hits, BM25 hits, ...).
        top_k: Maximum fused results to return.
        rrf_k: RRF smoothing constant (default 60).
        strategy: Strategy tag stamped on fused RetrievedChunk results; this
            is where the executing strategy identity is attached.

    Returns:
        List of RetrievedChunk sorted by fused RRF score descending.
    """
    if not ranked_lists:
        return []

    scores: Dict[str, float] = {}
    chunk_map: Dict[str, DocumentChunk] = {}
    first_seen: Dict[str, int] = {}
    discovery_counter = 0

    for ranked_list in ranked_lists:
        if not ranked_list:
            continue
        seen_in_current_list: set = set()
        for rank, item in enumerate(ranked_list, start=1):
            chunk = _chunk_of(item)
            chunk_id = chunk.chunk_id
            if chunk_id in seen_in_current_list:
                # Duplicate inside one list: only its best rank counts.
                continue
            seen_in_current_list.add(chunk_id)

            term = rrf_score(rank, rrf_k)
            if chunk_id not in scores:
                scores[chunk_id] = term
                chunk_map[chunk_id] = chunk
                first_seen[chunk_id] = discovery_counter
                discovery_counter += 1
            else:
                scores[chunk_id] += term

    if not scores:
        return []

    ordered_ids = sorted(
        scores.keys(),
        key=lambda cid: (-scores[cid], first_seen[cid], cid),
    )

    effective_k = min(max(1, top_k), len(ordered_ids))

    results: List[RetrievedChunk] = []
    for position, cid in enumerate(ordered_ids[:effective_k], start=1):
        results.append(
            RetrievedChunk(
                chunk=chunk_map[cid],
                score=float(scores[cid]),
                rank=position,
                strategy=strategy,
                retriever="rrf",
            )
        )
    return results
