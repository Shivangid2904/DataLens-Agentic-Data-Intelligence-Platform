"""
backend/src/rag/schemas.py
DataLens Stage 6 — Retrieval Engineering Pydantic v2 schemas

Defines the canonical data model shared by all three retrieval strategies
(`faiss_minilm`, `pgvector_bge`, `hybrid_pgvector_bge`) and by the corpus
loader in backend/src/rag/corpus.py.

Embedding-space isolation rule
------------------------------
MiniLM (`all-MiniLM-L6-v2`) and BGE (`BAAI/bge-small-en-v1.5`) both emit
384-dimensional vectors but occupy DIFFERENT embedding spaces.  They must
never be mixed in one store or compared against each other.  The
`EmbeddingSpace` enum is the single source of truth for that tag and every
persisted chunk carries exactly one of these values.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── Enumerations ──────────────────────────────────────────────────────────────

class DocType(str, Enum):
    """
    Corpus document category.

    Stage 6 taxonomy (normalised):
      schema_table      — one document per Chinook table (columns live inside it)
      business_glossary — metric/business definitions
      sql_example       — verified natural-language → SQL pairs
    """

    SCHEMA_TABLE = "schema_table"
    GLOSSARY = "business_glossary"
    SQL_EXAMPLE = "sql_example"


class EmbeddingSpace(str, Enum):
    """
    Embedding space tag.  Vectors from different spaces are never comparable,
    even when their dimensionalities match (both are 384-d here).
    """

    MINILM_384 = "minilm_384"      # sentence-transformers all-MiniLM-L6-v2
    BGE_SMALL_384 = "bge_small_384"  # BAAI/bge-small-en-v1.5


class RetrievalStrategy(str, Enum):
    """Selectable retrieval configurations exposed by the strategy factory."""

    FAISS_MINILM = "faiss_minilm"
    PGVECTOR_BGE = "pgvector_bge"
    HYBRID_PGVECTOR_BGE = "hybrid_pgvector_bge"


# ── Corpus source documents ───────────────────────────────────────────────────

class ColumnDoc(BaseModel):
    """One column of a Chinook table as documented in the corpus."""

    name: str
    data_type: str
    nullable: bool = True
    description: str = ""
    is_primary_key: bool = False


class ForeignKeyDoc(BaseModel):
    """One foreign-key relationship."""

    column: str
    referenced_table: str
    referenced_column: str


class TableSchemaDoc(BaseModel):
    """Documentation chunk source for one Chinook table."""

    table_name: str
    description: str
    columns: List[ColumnDoc] = Field(default_factory=list)
    primary_keys: List[str] = Field(default_factory=list)
    foreign_keys: List[ForeignKeyDoc] = Field(default_factory=list)
    join_paths: List[str] = Field(default_factory=list)


class GlossaryTerm(BaseModel):
    """One business glossary entry."""

    term: str
    definition: str
    formula: Optional[str] = None
    related_tables: List[str] = Field(default_factory=list)
    related_columns: List[str] = Field(default_factory=list)


class NLtoSQLExample(BaseModel):
    """One verified natural-language → SQL pair grounded in the Chinook schema."""

    example_id: str
    question: str
    sql: str
    tables: List[str] = Field(default_factory=list)
    columns: List[str] = Field(default_factory=list)
    notes: str = ""


# ── Unified chunk representation ──────────────────────────────────────────────

class DocumentChunk(BaseModel):
    """
    Canonical retrieval unit shared by every store and strategy.

    `chunk_id` is deterministic (derived from doc_type + doc_id), so repeated
    corpus loads and re-indexing runs are idempotent.
    """

    chunk_id: str
    doc_id: str
    doc_type: DocType
    source: str
    content: str
    tables: List[str] = Field(default_factory=list)
    columns: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # Assigned at index time — never inferred from content.
    embedding_space: Optional[EmbeddingSpace] = None


# ── Retrieval result ──────────────────────────────────────────────────────────

class RetrievedChunk(BaseModel):
    """
    A chunk plus retrieval provenance.  `score` semantics differ per retriever
    (cosine similarity for dense, BM25 score for lexical, fused reciprocal-rank
    score for RRF) so consumers must treat it as retriever-relative.

    `strategy` is None for component-level results (e.g. raw BM25 output) and
    is set to the executing strategy by the unified retriever / RRF fusion.
    `retriever` labels which component produced this result.
    """

    chunk: DocumentChunk
    score: float
    rank: int
    strategy: Optional[RetrievalStrategy] = None
    retriever: Optional[str] = None


class RetrievalRequest(BaseModel):
    """Strategy-agnostic retrieval query."""

    query: str = Field(..., min_length=1)
    strategy: RetrievalStrategy = RetrievalStrategy.HYBRID_PGVECTOR_BGE
    top_k: int = Field(default=5, ge=1, le=50)
    # Optional table/column scoping hints for future Text-to-SQL agents.
    table_filter: Optional[List[str]] = None
