"""
backend/src/rag/corpus.py
DataLens Stage 6 — Deterministic corpus loader and validator

Loads the three curated Chinook corpus files:

    data/corpus/chinook_schema_docs.json
    data/corpus/business_glossary.json
    data/corpus/nl_to_sql_examples.json

and converts them into a deterministic list of `DocumentChunk` objects shared
by every retrieval strategy.  The loader is pure (no network, no model calls)
so it is fully unit-testable offline.

Determinism guarantees
----------------------
1. chunk_id is a pure function of (doc_type, doc_id) — never a UUID or a
   counter — so repeated loads produce byte-identical chunk IDs.
2. Chunks are emitted in sorted chunk_id order, so the chunk sequence is
   stable across runs and machines.
3. Loading the same corpus twice yields identical chunk lists (verified by
   tests), which makes re-indexing idempotent in Wave 4.

Validation rules enforced by Corpus.validate()
---------------------------------------------
Rules come from the dataset `DatasetProfile` (backend/src/datasets.py):
- Schema docs must cover exactly the profile's expected tables.
- Every table doc must declare at least one column and at least one primary
  key column; playlisttrack legitimately has a composite key.
- Every foreign key must reference a table that is itself documented.
- The business glossary must be non-empty and must contain the profile's
  required metric terms.
- The NL-to-SQL example set must satisfy the profile's cardinality bounds.
- Every example must declare at least one table, and all declared tables must
  be expected tables for the profile.
- Chunk IDs must be unique across the whole corpus (duplicate detection).
- No corpus text may contain the profile's forbidden markers (legacy
  IntelliAsk markers are banned everywhere; each dataset bans the other's
  name to prevent cross-dataset contamination).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

from backend.src.datasets import CHINOOK_PROFILE, DatasetProfile
from backend.src.rag.schemas import (
    ColumnDoc,
    DocumentChunk,
    DocType,
    ForeignKeyDoc,
    GlossaryTerm,
    NLtoSQLExample,
    TableSchemaDoc,
)

# ── Constants ─────────────────────────────────────────────────────────────────

#: Stage 6 corpus rules — retained as the Chinook profile's public constants
#: for backward compatibility (tests and __init__ exports reference them).
CHINOOK_TABLES: frozenset[str] = CHINOOK_PROFILE.expected_tables

REQUIRED_GLOSSARY_TERMS: tuple[str, ...] = CHINOOK_PROFILE.required_glossary_terms

FORBIDDEN_CONTENT_MARKERS: tuple[str, ...] = CHINOOK_PROFILE.forbidden_markers

MIN_EXAMPLES: int = CHINOOK_PROFILE.min_examples
MAX_EXAMPLES: int = CHINOOK_PROFILE.max_examples

SCHEMA_DOCS_FILE = CHINOOK_PROFILE.schema_docs_file
GLOSSARY_FILE = CHINOOK_PROFILE.glossary_file
EXAMPLES_FILE = CHINOOK_PROFILE.examples_file


# ── Errors ────────────────────────────────────────────────────────────────────

class CorpusValidationError(ValueError):
    """Raised when the loaded corpus violates Stage 6 corpus rules."""

    def __init__(self, issues: List[str]) -> None:
        self.issues = list(issues)
        preview = "; ".join(self.issues[:5])
        more = "" if len(self.issues) <= 5 else f" (+{len(self.issues) - 5} more)"
        super().__init__(f"Corpus validation failed ({len(self.issues)} issue(s)): {preview}{more}")


# ── Deterministic chunk IDs ──────────────────────────────────────────────────

def build_chunk_id(doc_type: DocType, doc_id: str) -> str:
    """
    Deterministic chunk identifier.

    sha256 over 'doc_type|doc_id' truncated to 16 hex chars.  Stable across
    processes, machines and runs; collisions across distinct (doc_type, doc_id)
    pairs are practically impossible and are additionally caught by the
    duplicate-detection rule in Corpus.validate().
    """
    digest = hashlib.sha256(f"{doc_type.value}|{doc_id}".encode("utf-8")).hexdigest()
    return f"{doc_type.value}_{digest[:16]}"


# ── Chunk builders ───────────────────────────────────────────────────────────

def _slugify(term: str) -> str:
    """Lowercase, hyphen-free identifier for glossary doc_ids."""
    return term.strip().lower().replace(" ", "_").replace("-", "_")


def build_schema_chunk(
    doc: TableSchemaDoc, source: str = SCHEMA_DOCS_FILE
) -> DocumentChunk:
    """Convert one TableSchemaDoc into its retrieval chunk."""
    lines: List[str] = [
        f"Table: {doc.table_name}",
        f"Description: {doc.description}",
        "Columns:",
    ]
    for col in doc.columns:
        nullable = "NULL" if col.nullable else "NOT NULL"
        pk = ", PRIMARY KEY" if col.is_primary_key else ""
        desc = f" — {col.description}" if col.description else ""
        lines.append(f"  - {col.name} ({col.data_type}, {nullable}{pk}){desc}")

    if doc.primary_keys:
        lines.append(f"Primary Key: {', '.join(doc.primary_keys)}")
    if doc.foreign_keys:
        lines.append("Foreign Keys:")
        for fk in doc.foreign_keys:
            lines.append(f"  - {doc.table_name}.{fk.column} → {fk.referenced_table}.{fk.referenced_column}")
    if doc.join_paths:
        lines.append("Join Paths:")
        for jp in doc.join_paths:
            lines.append(f"  - {jp}")

    columns = [c.name for c in doc.columns]
    return DocumentChunk(
        chunk_id=build_chunk_id(DocType.SCHEMA_TABLE, doc.table_name),
        doc_id=doc.table_name,
        doc_type=DocType.SCHEMA_TABLE,
        source=source,
        content="\n".join(lines),
        tables=[doc.table_name],
        columns=[f"{doc.table_name}.{c}" for c in columns],
        metadata={
            "primary_keys": list(doc.primary_keys),
            "foreign_keys": [
                {
                    "column": fk.column,
                    "referenced_table": fk.referenced_table,
                    "referenced_column": fk.referenced_column,
                }
                for fk in doc.foreign_keys
            ],
            "column_count": len(columns),
            "join_path_count": len(doc.join_paths),
        },
    )


def build_glossary_chunk(
    term: GlossaryTerm, source: str = GLOSSARY_FILE
) -> DocumentChunk:
    """Convert one GlossaryTerm into its retrieval chunk."""
    doc_id = _slugify(term.term)
    lines: List[str] = [
        f"Term: {term.term}",
        f"Definition: {term.definition}",
    ]
    if term.formula:
        lines.append(f"Formula: {term.formula}")
    if term.related_tables:
        lines.append(f"Related tables: {', '.join(term.related_tables)}")
    if term.related_columns:
        lines.append(f"Related columns: {', '.join(term.related_columns)}")

    return DocumentChunk(
        chunk_id=build_chunk_id(DocType.GLOSSARY, doc_id),
        doc_id=doc_id,
        doc_type=DocType.GLOSSARY,
        source=source,
        content="\n".join(lines),
        tables=list(term.related_tables),
        columns=list(term.related_columns),
        metadata={"term": term.term},
    )


def build_example_chunk(
    ex: NLtoSQLExample, source: str = EXAMPLES_FILE
) -> DocumentChunk:
    """Convert one NL-to-SQL example into its retrieval chunk."""
    lines: List[str] = [
        f"Question: {ex.question}",
        f"SQL: {ex.sql}",
    ]
    if ex.tables:
        lines.append(f"Tables: {', '.join(ex.tables)}")
    if ex.columns:
        lines.append(f"Columns: {', '.join(ex.columns)}")
    if ex.notes:
        lines.append(f"Notes: {ex.notes}")

    return DocumentChunk(
        chunk_id=build_chunk_id(DocType.SQL_EXAMPLE, ex.example_id),
        doc_id=ex.example_id,
        doc_type=DocType.SQL_EXAMPLE,
        source=source,
        content="\n".join(lines),
        tables=list(ex.tables),
        columns=list(ex.columns),
        metadata={"question": ex.question},
    )


# ── Corpus container ─────────────────────────────────────────────────────────

class Corpus:
    """
    Validated corpus with its deterministic chunk representation.

    Construct directly for tests, or via Corpus.load(corpus_dir). `profile`
    selects the dataset-specific validation rules and chunk metadata tag;
    it defaults to the Chinook profile so existing behaviour is unchanged.
    """

    def __init__(
        self,
        schema_docs: List[TableSchemaDoc],
        glossary_terms: List[GlossaryTerm],
        examples: List[NLtoSQLExample],
        profile: Optional[DatasetProfile] = None,
    ) -> None:
        self.profile = profile or CHINOOK_PROFILE
        self.schema_docs = schema_docs
        self.glossary_terms = glossary_terms
        self.examples = examples
        self.chunks: List[DocumentChunk] = self._build_chunks()

    # ── Construction ──────────────────────────────────────────────────────

    def _build_chunks(self) -> List[DocumentChunk]:
        chunks: List[DocumentChunk] = []
        for doc in self.schema_docs:
            chunks.append(build_schema_chunk(doc, self.profile.schema_docs_file))
        for term in self.glossary_terms:
            chunks.append(build_glossary_chunk(term, self.profile.glossary_file))
        for ex in self.examples:
            chunks.append(build_example_chunk(ex, self.profile.examples_file))
        # Deterministic ordering: always sort by chunk_id.
        chunks.sort(key=lambda c: c.chunk_id)
        # Dataset tag: lets per-dataset retrievers isolate chunks that share
        # a physical vector store (metadata_filter {"dataset": <key>}).
        for chunk in chunks:
            chunk.metadata["dataset"] = self.profile.key
        return chunks

    # ── Loading from disk ─────────────────────────────────────────────────

    @classmethod
    def load(
        cls,
        corpus_dir: Optional[Path] = None,
        *,
        profile: Optional[DatasetProfile] = None,
    ) -> "Corpus":
        """
        Load and validate a corpus from `corpus_dir`.

        Defaults to <repo root>/data/corpus with the Chinook profile —
        identical to the Stage 6 behaviour. Pass `profile` (e.g.
        ORBITIQ_PROFILE with corpus_dir=data/corpus/orbitiq) to load an
        independent dataset corpus. Raises FileNotFoundError when a corpus
        file is missing and CorpusValidationError when content rules
        are violated.
        """
        prof = profile or CHINOOK_PROFILE
        directory = Path(corpus_dir) if corpus_dir else default_corpus_dir()
        if corpus_dir is None and prof.corpus_subdir:
            directory = directory / prof.corpus_subdir

        schema_path = directory / prof.schema_docs_file
        glossary_path = directory / prof.glossary_file
        examples_path = directory / prof.examples_file

        for p in (schema_path, glossary_path, examples_path):
            if not p.exists():
                raise FileNotFoundError(f"Corpus file not found: {p}")

        schema_raw = json.loads(schema_path.read_text(encoding="utf-8"))
        glossary_raw = json.loads(glossary_path.read_text(encoding="utf-8"))
        examples_raw = json.loads(examples_path.read_text(encoding="utf-8"))

        schema_docs = [
            TableSchemaDoc.model_validate(t) for t in schema_raw.get("tables", [])
        ]
        glossary_terms = [
            GlossaryTerm.model_validate(t) for t in glossary_raw.get("terms", [])
        ]
        examples = [
            NLtoSQLExample.model_validate(e) for e in examples_raw.get("examples", [])
        ]

        corpus = cls(schema_docs, glossary_terms, examples, profile=prof)
        corpus.validate()
        return corpus

    @classmethod
    def load_dataset(cls, key: str) -> "Corpus":
        """Load the validated corpus for a registered dataset profile."""
        from backend.src.datasets import DATASET_PROFILES

        profile = DATASET_PROFILES[key]
        directory = default_corpus_dir()
        if profile.corpus_subdir:
            directory = directory / profile.corpus_subdir
        return cls.load(directory, profile=profile)

    # ── Introspection helpers ─────────────────────────────────────────────

    @property
    def table_coverage(self) -> frozenset[str]:
        """Set of tables documented by schema chunks."""
        return frozenset(
            chunk.doc_id for chunk in self.chunks
            if chunk.doc_type is DocType.SCHEMA_TABLE
        )

    def chunks_for_table(self, table: str) -> List[DocumentChunk]:
        """All chunks whose `tables` list includes `table`."""
        return [c for c in self.chunks if table in c.tables]

    def chunk_ids(self) -> List[str]:
        return [c.chunk_id for c in self.chunks]

    # ── Validation ────────────────────────────────────────────────────────

    def validate(self) -> None:
        """
        Enforce the dataset profile's corpus rules; raise
        CorpusValidationError on failure. With the default Chinook profile
        the rules are identical to the original Stage 6 validation.
        """
        prof = self.profile
        issues: List[str] = []

        # 1. Schema-doc coverage of the profile's expected tables.
        documented = {
            doc.table_name for doc in self.schema_docs
        }
        expected = prof.expected_tables
        missing = sorted(expected - documented)
        extra = sorted(documented - expected)
        if missing:
            issues.append(f"schema docs missing tables: {missing}")
        if extra:
            issues.append(
                f"schema docs contain non-{prof.display_name} tables: {extra}"
            )

        # 2. Per-table structural sanity.
        for doc in self.schema_docs:
            if not doc.columns:
                issues.append(f"table '{doc.table_name}' has no documented columns")
            if not doc.primary_keys:
                issues.append(f"table '{doc.table_name}' has no primary keys")
            for fk in doc.foreign_keys:
                if fk.referenced_table not in documented:
                    issues.append(
                        f"table '{doc.table_name}' FK '{fk.column}' references "
                        f"undocumented table '{fk.referenced_table}'"
                    )
            pk_set = set(doc.primary_keys)
            for col in doc.columns:
                if col.is_primary_key and col.name not in pk_set:
                    issues.append(
                        f"table '{doc.table_name}' column '{col.name}' flagged PK "
                        f"but absent from primary_keys list"
                    )

        # 3. Glossary presence and required metric terms.
        if not self.glossary_terms:
            issues.append("business glossary is empty")
        else:
            terms_blob = " ".join(t.term.lower() for t in self.glossary_terms)
            for required in prof.required_glossary_terms:
                if required not in terms_blob:
                    issues.append(f"glossary missing required term '{required}'")

        # 4. Example cardinality and grounding.
        n_examples = len(self.examples)
        if not (prof.min_examples <= n_examples <= prof.max_examples):
            issues.append(
                f"expected between {prof.min_examples} and {prof.max_examples} "
                f"NL-to-SQL examples, found {n_examples}"
            )
        seen_example_ids: set[str] = set()
        for ex in self.examples:
            if ex.example_id in seen_example_ids:
                issues.append(f"duplicate example_id '{ex.example_id}'")
            seen_example_ids.add(ex.example_id)
            if not ex.sql.strip():
                issues.append(f"example '{ex.example_id}' has empty SQL")
            elif ex.sql.strip().lower().rstrip(";").split(None, 1)[0] not in ("select", "with"):
                issues.append(f"example '{ex.example_id}' SQL is not a SELECT/WITH query")
            if not ex.tables:
                issues.append(f"example '{ex.example_id}' declares no tables")
            unknown_tables = sorted(set(ex.tables) - expected)
            if unknown_tables:
                issues.append(
                    f"example '{ex.example_id}' references "
                    f"non-{prof.display_name} tables {unknown_tables}"
                )

        # 5. Duplicate chunk IDs (deterministic-ID collision detection).
        ids = self.chunk_ids()
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            issues.append(f"duplicate chunk ids: {duplicates}")

        # 6. Forbidden cross-dataset/legacy markers anywhere in corpus text.
        for chunk in self.chunks:
            haystack = (chunk.content or "").lower()
            for marker in prof.forbidden_markers:
                if marker in haystack:
                    issues.append(
                        f"chunk '{chunk.chunk_id}' contains forbidden marker '{marker}'"
                    )

        if issues:
            raise CorpusValidationError(issues)


# ── Default corpus directory resolution ──────────────────────────────────────

def default_corpus_dir() -> Path:
    """
    Resolve <repo root>/data/corpus without depending on the caller's cwd.

    The repo root is three parents above this file:
        backend/src/rag/corpus.py -> rag -> src -> backend -> repo root
    is actually four levels: file -> rag -> src -> backend, then the parent of
    backend is the repo root.
    """
    return Path(__file__).resolve().parents[3] / "data" / "corpus"
