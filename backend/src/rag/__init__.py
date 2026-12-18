"""
backend.src.rag
DataLens Stage 6 retrieval layer package.

Public interfaces are exported lazily (PEP 562) so importing the package —
or any single submodule — never eagerly imports faiss, torch-backed legacy
modules, or sentence-transformers. Heavyweight modules (stores) are reachable
explicitly as backend.src.rag.stores.* and are intentionally NOT re-exported
here; every lightweight name below resolves on first attribute access.
"""

import importlib

# name -> (module path, attribute name)
_LAZY_EXPORTS = {
    # Wave 1 — schemas & corpus
    "DocumentChunk": ("backend.src.rag.schemas", "DocumentChunk"),
    "DocType": ("backend.src.rag.schemas", "DocType"),
    "EmbeddingSpace": ("backend.src.rag.schemas", "EmbeddingSpace"),
    "RetrievalStrategy": ("backend.src.rag.schemas", "RetrievalStrategy"),
    "RetrievedChunk": ("backend.src.rag.schemas", "RetrievedChunk"),
    "RetrievalRequest": ("backend.src.rag.schemas", "RetrievalRequest"),
    "Corpus": ("backend.src.rag.corpus", "Corpus"),
    "CorpusValidationError": ("backend.src.rag.corpus", "CorpusValidationError"),
    "CHINOOK_TABLES": ("backend.src.rag.corpus", "CHINOOK_TABLES"),
    # Wave 2 — embeddings, BM25, RRF
    "EmbeddingProvider": ("backend.src.rag.embeddings", "EmbeddingProvider"),
    "MiniLMProvider": ("backend.src.rag.embeddings", "MiniLMProvider"),
    "BGEProvider": ("backend.src.rag.embeddings", "BGEProvider"),
    "ensure_space_compatibility": ("backend.src.rag.embeddings", "ensure_space_compatibility"),
    "EmbeddingSpaceMismatchError": ("backend.src.rag.embeddings", "EmbeddingSpaceMismatchError"),
    "EmbeddingDimensionError": ("backend.src.rag.embeddings", "EmbeddingDimensionError"),
    "EmbeddingInputError": ("backend.src.rag.embeddings", "EmbeddingInputError"),
    "BM25Retriever": ("backend.src.rag.bm25_retriever", "BM25Retriever"),
    "tokenize_for_bm25": ("backend.src.rag.bm25_retriever", "tokenize_for_bm25"),
    "reciprocal_rank_fusion": ("backend.src.rag.rrf", "reciprocal_rank_fusion"),
    "rrf_score": ("backend.src.rag.rrf", "rrf_score"),
    "DEFAULT_RRF_K": ("backend.src.rag.rrf", "DEFAULT_RRF_K"),
    # Wave 4 — unified retriever, factory, indexer
    "RetrieverService": ("backend.src.rag.retriever", "RetrieverService"),
    "RetrievalError": ("backend.src.rag.retriever", "RetrievalError"),
    "StrategyConfigurationError": ("backend.src.rag.retriever", "StrategyConfigurationError"),
    "build_retriever": ("backend.src.rag.factory", "build_retriever"),
    "UnknownStrategyError": ("backend.src.rag.factory", "UnknownStrategyError"),
    "CorpusIndexer": ("backend.src.rag.indexer", "CorpusIndexer"),
    "IndexingResult": ("backend.src.rag.indexer", "IndexingResult"),
    "IndexingError": ("backend.src.rag.indexer", "IndexingError"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name):
    try:
        module_path, attr = _LAZY_EXPORTS[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None
    module = importlib.import_module(module_path)
    return getattr(module, attr)
