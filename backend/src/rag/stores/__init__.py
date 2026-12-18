"""DataLens Stage 6 vector store backends (FAISS adapter, PostgreSQL pgvector)."""

from backend.src.rag.stores.base import VectorStore, VectorStoreError
from backend.src.rag.stores.faiss_store import FaissVectorStore
from backend.src.rag.stores.pgvector_store import PgVectorStore

__all__ = [
    "VectorStore",
    "VectorStoreError",
    "FaissVectorStore",
    "PgVectorStore",
]
