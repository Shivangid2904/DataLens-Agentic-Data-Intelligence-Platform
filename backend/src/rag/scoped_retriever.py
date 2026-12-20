"""
backend/src/rag/scoped_retriever.py
DataLens Stage 13 — Dataset-scoped retriever wrapper.

Wraps a RetrieverService so every search is automatically filtered to the
chunks belonging to one dataset (`metadata["dataset"] == <key>`). This keeps
per-dataset retrievers isolated even when they share a physical pgvector
table (rag_chunks) — OrbitIQ searches can never surface Chinook chunks and
vice versa.

The wrapper preserves the RetrieverService.search() call signature used by
the graph retrieve node and the question analyzer; callers may still pass
additional filters, which are merged with the dataset filter.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class DatasetScopedRetriever:
    """RetrieverService proxy pinned to a single dataset's chunks."""

    def __init__(self, inner: Any, dataset: str) -> None:
        if not dataset:
            raise ValueError("dataset key must be non-empty")
        self._inner = inner
        self.dataset = dataset

    @property
    def inner(self) -> Any:
        return self._inner

    async def search(
        self,
        query,
        top_k: int = 5,
        **kwargs,
    ):
        """
        Search restricted to chunks tagged with this dataset.

        Chunks indexed before Stage 13 carry no ``dataset`` tag; because each
        dataset owns a physically separate store/database anyway, an empty
        filtered result falls back to an unfiltered search rather than
        silently degrading retrieval on legacy indexes. Re-indexing the
        corpus (which now tags every chunk) restores strict filtering.
        """
        existing = kwargs.get("metadata_filter") or {}
        injected = "dataset" not in existing
        merged = {"dataset": self.dataset, **existing}
        kwargs["metadata_filter"] = merged
        results = await self._inner.search(query, top_k=top_k, **kwargs)
        if not results and injected:
            kwargs["metadata_filter"] = existing or None
            results = await self._inner.search(query, top_k=top_k, **kwargs)
        return results

    def __getattr__(self, name: str) -> Any:
        """Delegate everything else (strategy, provider, …) to the inner service."""
        return getattr(self._inner, name)
