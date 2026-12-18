"""
backend/src/rag/embeddings.py
DataLens Stage 6 — Embedding provider abstraction

Two providers with strictly separated embedding-space identities:

    ┌──────────────────────────────┬──────────────┬───────────────┬──────────┐
    │ Model                        │ model_id     │ embedding     │ dimension│
    │                              │              │ space         │          │
    ├──────────────────────────────┼──────────────┼───────────────┼──────────┤
    │ all-MiniLM-L6-v2             │ sentence-    │ minilm_384    │ 384      │
    │ (legacy FAISS baseline)      │ transformers/ │               │          │
    │                              │ all-MiniLM-  │               │          │
    │                              │ L6-v2        │               │          │
    ├──────────────────────────────┼──────────────┼───────────────┼──────────┤
    │ BAAI/bge-small-en-v1.5       │ BAAI/bge-    │ bge_small_384 │ 384      │
    │ (pgvector store)             │ small-en-v1.5│               │          │
    └──────────────────────────────┴──────────────┴───────────────┴──────────┘

Both dimensions are 384 — the spaces are STILL incompatible.  Vector equality
of dimensionality never implies comparability; every provider therefore
exposes `embedding_space`, and `ensure_space_compatibility` refuses to pair a
provider with a store or corpus tagged with a different space.

Model loading is lazy: importing this module and constructing providers never
imports sentence-transformers or touches the network.  The heavy model is only
acquired on the first embed call, then cached.  Tests inject a fake model (or
a model factory) so no download ever happens offline.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from typing import Callable, List, Optional, Sequence

from backend.src.rag.schemas import EmbeddingSpace

logger = logging.getLogger(__name__)

# BGE query-side instruction prefix (documents are embedded without it).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# ── Errors ────────────────────────────────────────────────────────────────────

class EmbeddingInputError(ValueError):
    """Raised for empty/invalid embedding input."""


class EmbeddingDimensionError(RuntimeError):
    """Raised when a model emits vectors whose length disagrees with the
    provider's declared dimension (or two mismatched spaces are combined)."""


class EmbeddingSpaceMismatchError(ValueError):
    """Raised when a provider is paired with a store/corpus from a different
    embedding space (e.g. MiniLM vectors into a BGE index)."""


# ── Interface ─────────────────────────────────────────────────────────────────

class EmbeddingProvider(ABC):
    """
    Common embedding interface for documents and queries.

    Contract:
      - `model_id`, `dimension`, `embedding_space` are explicit class-level
        identity; never inferred from vectors.
      - `embed_documents(texts)` embeds corpus text verbatim (no prefix).
      - `embed_query(text)` embeds a user query; BGE applies its instruction
        prefix here, MiniLM does not.
      - Output vectors are always L2-normalized lists of Python floats.
      - `embed_documents` returns one vector per input, preserving order.
      - Empty batch / empty query raise EmbeddingInputError.
      - Vectors whose length != `dimension` raise EmbeddingDimensionError.
      - The underlying model is loaded lazily and exactly once.
    """

    model_id: str
    dimension: int
    embedding_space: EmbeddingSpace

    def __init__(
        self,
        model: Optional[object] = None,
        model_factory: Optional[Callable[[], object]] = None,
    ) -> None:
        """
        Args:
            model: Pre-built model instance (dependency injection for tests).
            model_factory: Zero-arg callable producing the model on first use;
                cached afterwards.  Ignored when `model` is provided.
        """
        self._injected_model = model
        self._model_factory = model_factory
        self._model: Optional[object] = None

    # ── Identity helpers ──────────────────────────────────────────────────

    @property
    def model_loaded(self) -> bool:
        """True once the underlying model has been acquired."""
        return self._model is not None or self._injected_model is not None

    def describe(self) -> str:
        return (
            f"{type(self).__name__}(model={self.model_id}, "
            f"space={self.embedding_space.value}, dim={self.dimension})"
        )

    # ── Model acquisition (lazy, cached) ─────────────────────────────────

    def _get_model(self) -> object:
        if self._model is not None:
            return self._model
        if self._injected_model is not None:
            self._model = self._injected_model
            return self._model
        if self._model_factory is not None:
            self._model = self._model_factory()
            logger.info("Loaded embedding model via factory: %s", self.model_id)
            return self._model
        self._model = self._load_model()
        logger.info("Loaded embedding model: %s", self.model_id)
        return self._model

    def _load_model(self) -> object:
        """Heavy path — only reached without injection. Imports lazily."""
        from sentence_transformers import SentenceTransformer  # noqa: WPS433

        return SentenceTransformer(self.model_id)

    # ── Encoding ─────────────────────────────────────────────────────────

    def _encode_raw(self, texts: Sequence[str]) -> List[List[float]]:
        """Run the model over `texts` and return raw (unvalidated) vectors."""
        model = self._get_model()
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]

    def _validate_and_normalise(self, vectors: List[List[float]]) -> List[List[float]]:
        """Dimension check + L2 normalisation (idempotent for unit vectors)."""
        for vec in vectors:
            if len(vec) != self.dimension:
                raise EmbeddingDimensionError(
                    f"{type(self).__name__} declares dimension {self.dimension} "
                    f"(space {self.embedding_space.value}) but the model emitted "
                    f"a vector of length {len(vec)}."
                )
        return [l2_normalize(vec) for vec in vectors]

    @abstractmethod
    def _prepare_query(self, query: str) -> str:
        """Provider-specific query transformation (BGE prefix, MiniLM none)."""

    # ── Public API ───────────────────────────────────────────────────────

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a batch of corpus documents.  Order-preserving."""
        if not texts:
            raise EmbeddingInputError("embed_documents received an empty batch")
        for t in texts:
            if not isinstance(t, str) or not t.strip():
                raise EmbeddingInputError(
                    "embed_documents received an empty or non-string document"
                )
        raw = self._encode_raw(texts)
        return self._validate_and_normalise(raw)

    def embed_query(self, query: str) -> List[float]:
        """Embed a single user query, applying any provider prefix."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingInputError("embed_query received an empty query")
        prepared = self._prepare_query(query)
        raw = self._encode_raw([prepared])
        return self._validate_and_normalise(raw)[0]


# ── Concrete providers ────────────────────────────────────────────────────────

class MiniLMProvider(EmbeddingProvider):
    """
    Legacy baseline embedder backing the `faiss_minilm` strategy.

    Model: sentence-transformers/all-MiniLM-L6-v2 — 384-d, minilm_384 space.
    Queries are embedded verbatim; there is no instruction prefix.
    """

    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    dimension = 384
    embedding_space = EmbeddingSpace.MINILM_384

    def _prepare_query(self, query: str) -> str:
        return query


class BGEProvider(EmbeddingProvider):
    """
    Modern dense embedder backing the `pgvector_bge` and
    `hybrid_pgvector_bge` strategies.

    Model: BAAI/bge-small-en-v1.5 — 384-d, bge_small_384 space.
    Queries carry the BGE instruction prefix; documents do not.
    """

    model_id = "BAAI/bge-small-en-v1.5"
    dimension = 384
    embedding_space = EmbeddingSpace.BGE_SMALL_384

    def _prepare_query(self, query: str) -> str:
        return BGE_QUERY_PREFIX + query


# ── Space compatibility enforcement ────────────────────────────────────────────

def l2_normalize(vec: List[float]) -> List[float]:
    """Return an L2-normalised copy; a zero vector is returned unchanged."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return list(vec)
    return [x / norm for x in vec]


def ensure_space_compatibility(
    provider_space: EmbeddingSpace, expected_space: EmbeddingSpace
) -> None:
    """
    Refuse to combine components from different embedding spaces.

    Dimension equality is deliberately NOT consulted: minilm_384 and
    bge_small_384 are both 384-dimensional yet mutually incomparable.
    """
    if provider_space is not expected_space:
        raise EmbeddingSpaceMismatchError(
            f"Embedding space mismatch: component tagged "
            f"'{provider_space.value}' cannot be combined with a store or "
            f"corpus tagged '{expected_space.value}'. Embedding spaces are "
            f"incompatible even when their dimensions match."
        )
