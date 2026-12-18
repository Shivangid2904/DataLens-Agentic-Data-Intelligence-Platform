"""
backend/tests/test_rag_schemas_and_corpus.py
DataLens Stage 6 Wave 1 — offline unit tests for retrieval schemas and corpus.

No network, no model downloads, no database.  Everything runs against the
curated JSON corpus in data/corpus/ and pure Pydantic model behaviour.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pytest

from backend.src.rag.corpus import (
    CHINOOK_TABLES,
    Corpus,
    CorpusValidationError,
    build_chunk_id,
    default_corpus_dir,
)
from backend.src.rag.schemas import (
    ColumnDoc,
    DocumentChunk,
    DocType,
    EmbeddingSpace,
    ForeignKeyDoc,
    GlossaryTerm,
    NLtoSQLExample,
    RetrievalStrategy,
    RetrievedChunk,
    RetrievalRequest,
    TableSchemaDoc,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return Corpus.load(default_corpus_dir())


@pytest.fixture(scope="module")
def raw_corpus_dir() -> Path:
    return default_corpus_dir()


# ── Schema tests ──────────────────────────────────────────────────────────────

class TestSchemas:
    def test_doc_type_values(self):
        assert DocType.SCHEMA_TABLE.value == "schema_table"
        assert DocType.GLOSSARY.value == "business_glossary"
        assert DocType.SQL_EXAMPLE.value == "sql_example"

    def test_embedding_spaces_are_distinct_tags(self):
        # Both are 384-d spaces but MUST carry different identity tags.
        assert EmbeddingSpace.MINILM_384.value == "minilm_384"
        assert EmbeddingSpace.BGE_SMALL_384.value == "bge_small_384"
        assert EmbeddingSpace.MINILM_384 != EmbeddingSpace.BGE_SMALL_384

    def test_retrieval_strategy_values(self):
        assert RetrievalStrategy.FAISS_MINILM.value == "faiss_minilm"
        assert RetrievalStrategy.PGVECTOR_BGE.value == "pgvector_bge"
        assert RetrievalStrategy.HYBRID_PGVECTOR_BGE.value == "hybrid_pgvector_bge"

    def test_document_chunk_roundtrip(self):
        chunk = DocumentChunk(
            chunk_id="schema_table_abc",
            doc_id="artist",
            doc_type=DocType.SCHEMA_TABLE,
            source="chinook_schema_docs.json",
            content="Table: artist",
            tables=["artist"],
            columns=["artist.artistid"],
            metadata={"primary_keys": ["artistid"]},
        )
        dumped = chunk.model_dump()
        restored = DocumentChunk.model_validate(dumped)
        assert restored == chunk
        assert restored.embedding_space is None

    def test_document_chunk_accepts_embedding_space(self):
        chunk = DocumentChunk(
            chunk_id="x",
            doc_id="x",
            doc_type=DocType.GLOSSARY,
            source="business_glossary.json",
            content="c",
            embedding_space=EmbeddingSpace.BGE_SMALL_384,
        )
        assert chunk.embedding_space is EmbeddingSpace.BGE_SMALL_384

    def test_retrieval_request_defaults_and_bounds(self):
        req = RetrievalRequest(query="top artists")
        assert req.strategy is RetrievalStrategy.HYBRID_PGVECTOR_BGE
        assert req.top_k == 5
        assert req.table_filter is None
        with pytest.raises(ValueError):
            RetrievalRequest(query="q", top_k=0)
        with pytest.raises(ValueError):
            RetrievalRequest(query="")

    def test_retrieved_chunk_model(self):
        chunk = DocumentChunk(
            chunk_id="c", doc_id="d", doc_type=DocType.SQL_EXAMPLE,
            source="nl_to_sql_examples.json", content="q",
        )
        rc = RetrievedChunk(
            chunk=chunk, score=0.42, rank=1,
            strategy=RetrievalStrategy.PGVECTOR_BGE,
        )
        assert rc.strategy.value == "pgvector_bge"

    def test_table_schema_doc_model(self):
        doc = TableSchemaDoc(
            table_name="album",
            description="d",
            columns=[ColumnDoc(name="albumid", data_type="integer", nullable=False, is_primary_key=True)],
            primary_keys=["albumid"],
            foreign_keys=[ForeignKeyDoc(column="artistid", referenced_table="artist", referenced_column="artistid")],
            join_paths=["album.artistid = artist.artistid"],
        )
        assert doc.columns[0].is_primary_key is True
        assert doc.foreign_keys[0].referenced_table == "artist"


# ── Deterministic chunk IDs ───────────────────────────────────────────────────

class TestDeterministicChunkIds:
    def test_same_inputs_same_id(self):
        a = build_chunk_id(DocType.SCHEMA_TABLE, "artist")
        b = build_chunk_id(DocType.SCHEMA_TABLE, "artist")
        assert a == b

    def test_different_doc_types_different_ids(self):
        # Same doc_id under different doc types must not collide.
        a = build_chunk_id(DocType.SCHEMA_TABLE, "revenue")
        b = build_chunk_id(DocType.GLOSSARY, "revenue")
        assert a != b

    def test_different_doc_ids_different_ids(self):
        assert build_chunk_id(DocType.SCHEMA_TABLE, "album") != build_chunk_id(DocType.SCHEMA_TABLE, "artist")

    def test_id_format_carries_doc_type(self):
        cid = build_chunk_id(DocType.SQL_EXAMPLE, "ex01")
        assert cid.startswith("sql_example_")


# ── Corpus loading and determinism ────────────────────────────────────────────

class TestCorpusLoading:
    def test_loads_without_error(self, corpus):
        assert isinstance(corpus, Corpus)

    def test_chunk_counts_match_sources(self, corpus):
        expected = len(corpus.schema_docs) + len(corpus.glossary_terms) + len(corpus.examples)
        assert len(corpus.chunks) == expected

    def test_chunks_sorted_deterministically(self, corpus):
        ids = corpus.chunk_ids()
        assert ids == sorted(ids)

    def test_double_load_is_identical(self, corpus):
        second = Corpus.load(default_corpus_dir())
        assert corpus.chunk_ids() == second.chunk_ids()
        assert [c.content for c in corpus.chunks] == [c.content for c in second.chunks]
        assert [c.doc_type for c in corpus.chunks] == [c.doc_type for c in second.chunks]

    def test_no_duplicate_chunk_ids(self, corpus):
        ids = corpus.chunk_ids()
        assert len(ids) == len(set(ids))

    def test_all_chunk_types_present(self, corpus):
        types = {c.doc_type for c in corpus.chunks}
        assert types == {DocType.SCHEMA_TABLE, DocType.GLOSSARY, DocType.SQL_EXAMPLE}

    def test_every_chunk_has_content_and_source(self, corpus):
        for c in corpus.chunks:
            assert c.content.strip()
            assert c.source in (
                "chinook_schema_docs.json",
                "business_glossary.json",
                "nl_to_sql_examples.json",
            )


# ── Coverage requirements ────────────────────────────────────────────────────

class TestChinookCoverage:
    def test_all_eleven_tables_documented(self, corpus):
        assert corpus.table_coverage == CHINOOK_TABLES

    def test_schema_chunk_per_table_has_columns_and_pk(self, corpus):
        for table in CHINOOK_TABLES:
            chunk = next(
                c for c in corpus.chunks
                if c.doc_type is DocType.SCHEMA_TABLE and c.doc_id == table
            )
            assert chunk.metadata["column_count"] >= 1, f"{table} has no columns"
            assert chunk.metadata["primary_keys"], f"{table} has no primary keys"

    def test_playlisttrack_composite_pk(self, corpus):
        chunk = next(c for c in corpus.chunks if c.doc_id == "playlisttrack")
        assert chunk.metadata["primary_keys"] == ["playlistid", "trackid"]

    def test_employee_self_fk_present(self, corpus):
        chunk = next(c for c in corpus.chunks if c.doc_id == "employee")
        fks = chunk.metadata["foreign_keys"]
        assert any(
            fk["column"] == "reportsto" and fk["referenced_table"] == "employee"
            for fk in fks
        )

    def test_fk_targets_are_documented_tables(self, corpus):
        documented = corpus.table_coverage
        for chunk in corpus.chunks:
            if chunk.doc_type is not DocType.SCHEMA_TABLE:
                continue
            for fk in chunk.metadata["foreign_keys"]:
                assert fk["referenced_table"] in documented

    def test_join_paths_present_for_join_heavy_tables(self, corpus):
        for table in ("track", "invoiceline", "employee", "customer", "invoice"):
            chunk = next(c for c in corpus.chunks if c.doc_id == table)
            assert chunk.metadata["join_path_count"] >= 1, f"{table} lacks join paths"


# ── Glossary requirements ──────────────────────────────────────────────────────

class TestGlossary:
    def test_glossary_non_empty_and_reasonable_size(self, corpus):
        assert len(corpus.glossary_terms) >= 8

    def test_required_metric_terms_present(self, corpus):
        terms_blob = " ".join(t.term.lower() for t in corpus.glossary_terms)
        for required in ("revenue", "invoice total", "customer lifetime spend",
                         "track duration", "employee reporting hierarchy"):
            assert required in terms_blob, f"missing glossary term '{required}'"

    def test_glossary_chunks_reference_only_chinook_tables(self, corpus):
        for chunk in corpus.chunks:
            if chunk.doc_type is DocType.GLOSSARY:
                for t in chunk.tables:
                    assert t in CHINOOK_TABLES


# ── NL-to-SQL example requirements ────────────────────────────────────────────

class TestNLtoSQLExamples:
    def test_example_count_in_range(self, corpus):
        assert 15 <= len(corpus.examples) <= 20

    def test_examples_declare_chinook_tables_only(self, corpus):
        for ex in corpus.examples:
            assert ex.tables, f"{ex.example_id} declares no tables"
            for t in ex.tables:
                assert t in CHINOOK_TABLES, f"{ex.example_id} references {t}"

    def test_all_examples_are_select_or_with(self, corpus):
        for ex in corpus.examples:
            head = ex.sql.strip().lower().rstrip(";").split(None, 1)[0]
            assert head in ("select", "with"), f"{ex.example_id} starts with '{head}'"

    def test_examples_declare_columns(self, corpus):
        for ex in corpus.examples:
            assert ex.columns, f"{ex.example_id} declares no columns"

    def test_example_ids_unique(self, corpus):
        ids = [e.example_id for e in corpus.examples]
        assert len(ids) == len(set(ids))

    def test_cte_example_exists(self, corpus):
        assert any(e.sql.strip().lower().startswith("with") for e in corpus.examples)

    def test_date_filtering_example_exists(self, corpus):
        assert any("invoicedate" in e.sql.lower() for e in corpus.examples)

    def test_country_breakdown_example_exists(self, corpus):
        assert any("billingcountry" in e.sql.lower() for e in corpus.examples)

    def test_genre_analysis_example_exists(self, corpus):
        assert any("genre" in " ".join(e.tables) for e in corpus.examples)

    def test_multi_table_example_exists(self, corpus):
        assert any(len(e.tables) >= 3 for e in corpus.examples)


# ── Forbidden content ──────────────────────────────────────────────────────────

class TestForbiddenContent:
    def test_no_pothole_or_orbitiq_content(self, corpus):
        for chunk in corpus.chunks:
            low = chunk.content.lower()
            assert "pothole" not in low
            assert "orbitiq" not in low

    def test_raw_corpus_files_free_of_forbidden_markers(self, raw_corpus_dir):
        for name in ("chinook_schema_docs.json", "business_glossary.json", "nl_to_sql_examples.json"):
            text = (raw_corpus_dir / name).read_text(encoding="utf-8").lower()
            assert "pothole" not in text, f"{name} contains pothole content"
            assert "orbitiq" not in text, f"{name} contains orbitiq content"


# ── Corpus helper behaviour ───────────────────────────────────────────────────

class TestCorpusHelpers:
    def test_chunks_for_table_returns_schema_chunk(self, corpus):
        hits = corpus.chunks_for_table("invoice")
        doc_ids = {c.doc_id for c in hits}
        assert "invoice" in doc_ids

    def test_chunks_for_table_includes_examples_and_glossary(self, corpus):
        # invoice is referenced by glossary terms and several examples too.
        hits = corpus.chunks_for_table("invoice")
        types = {c.doc_type for c in hits}
        assert DocType.SCHEMA_TABLE in types
        assert DocType.GLOSSARY in types or DocType.SQL_EXAMPLE in types

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            Corpus.load(tmp_path)


# ── Validation failure paths (negative tests) ────────────────────────────────

def _valid_table_doc(name: str = "artist") -> TableSchemaDoc:
    return TableSchemaDoc(
        table_name=name,
        description="d",
        columns=[ColumnDoc(name="artistid", data_type="integer", nullable=False, is_primary_key=True)],
        primary_keys=["artistid"],
    )


def _valid_glossary() -> List[GlossaryTerm]:
    return [
        GlossaryTerm(term="Revenue", definition="d", related_tables=["invoice"]),
        GlossaryTerm(term="Invoice total", definition="d", related_tables=["invoice"]),
        GlossaryTerm(term="Customer lifetime spend", definition="d", related_tables=["customer", "invoice"]),
        GlossaryTerm(term="Track duration", definition="d", related_tables=["track"]),
        GlossaryTerm(term="Employee reporting hierarchy", definition="d", related_tables=["employee"]),
    ]


def _valid_examples() -> List[NLtoSQLExample]:
    return [
        NLtoSQLExample(
            example_id=f"ex{i:02d}",
            question=f"q{i}",
            sql="SELECT COUNT(*) FROM invoice;",
            tables=["invoice"],
            columns=["invoice.invoiceid"],
        )
        for i in range(1, 16)
    ]


def _all_table_docs() -> List[TableSchemaDoc]:
    return [_valid_table_doc(t) for t in sorted(CHINOOK_TABLES)]


class TestValidationFailures:
    def _corpus_with(self, schema_docs=None, glossary=None, examples=None) -> Corpus:
        return Corpus(
            schema_docs if schema_docs is not None else _all_table_docs(),
            glossary if glossary is not None else _valid_glossary(),
            examples if examples is not None else _valid_examples(),
        )

    def test_missing_table_fails(self):
        docs = [d for d in _all_table_docs() if d.table_name != "invoice"]
        with pytest.raises(CorpusValidationError) as exc:
            self._corpus_with(schema_docs=docs).validate()
        assert any("missing tables" in i for i in exc.value.issues)

    def test_extra_table_fails(self):
        docs = _all_table_docs() + [_valid_table_doc("orphan_table")]
        with pytest.raises(CorpusValidationError) as exc:
            self._corpus_with(schema_docs=docs).validate()
        assert any("non-Chinook tables" in i for i in exc.value.issues)

    def test_too_few_examples_fail(self):
        examples = _valid_examples()[:5]
        with pytest.raises(CorpusValidationError) as exc:
            self._corpus_with(examples=examples).validate()
        assert any("NL-to-SQL examples" in i for i in exc.value.issues)

    def test_too_many_examples_fail(self):
        base = _valid_examples()
        extra = [
            NLtoSQLExample(
                example_id=f"zz{i}",
                question="q", sql="SELECT 1;",
                tables=["invoice"], columns=["invoice.total"],
            )
            for i in range(6)
        ]
        with pytest.raises(CorpusValidationError):
            self._corpus_with(examples=base + extra).validate()

    def test_example_with_unknown_table_fails(self):
        examples = _valid_examples()
        examples[0] = examples[0].model_copy(deep=True)
        examples[0].tables = ["orbitiq_events"]
        with pytest.raises(CorpusValidationError) as exc:
            self._corpus_with(examples=examples).validate()
        assert any("non-Chinook tables" in i for i in exc.value.issues)

    def test_example_with_non_select_sql_fails(self):
        examples = _valid_examples()
        examples[0] = examples[0].model_copy(deep=True)
        examples[0].sql = "DELETE FROM invoice;"
        with pytest.raises(CorpusValidationError) as exc:
            self._corpus_with(examples=examples).validate()
        assert any("not a SELECT/WITH query" in i for i in exc.value.issues)

    def test_missing_required_glossary_term_fails(self):
        glossary = [
            GlossaryTerm(term="Revenue", definition="d", related_tables=["invoice"]),
        ]
        with pytest.raises(CorpusValidationError) as exc:
            self._corpus_with(glossary=glossary).validate()
        assert any("missing required term" in i for i in exc.value.issues)

    def test_table_without_primary_key_fails(self):
        docs = _all_table_docs()
        no_pk = TableSchemaDoc(
            table_name="genre",
            description="d",
            columns=[ColumnDoc(name="genreid", data_type="integer", nullable=False)],
            primary_keys=[],
        )
        docs = [no_pk if d.table_name == "genre" else d for d in docs]
        with pytest.raises(CorpusValidationError) as exc:
            self._corpus_with(schema_docs=docs).validate()
        assert any("no primary keys" in i for i in exc.value.issues)

    def test_fk_to_undocumented_table_fails(self):
        docs = _all_table_docs()
        with_fk = TableSchemaDoc(
            table_name="album",
            description="d",
            columns=[ColumnDoc(name="albumid", data_type="integer", nullable=False, is_primary_key=True)],
            primary_keys=["albumid"],
            foreign_keys=[ForeignKeyDoc(column="artistid", referenced_table="orbitiq_docs", referenced_column="id")],
        )
        docs = [with_fk if d.table_name == "album" else d for d in docs]
        with pytest.raises(CorpusValidationError) as exc:
            self._corpus_with(schema_docs=docs).validate()
        assert any("undocumented table" in i for i in exc.value.issues)

    def test_forbidden_marker_in_chunk_content_fails(self):
        glossary = _valid_glossary()
        poisoned = GlossaryTerm(
            term="Pothole severity", definition="legacy research metric",
            related_tables=["invoice"],
        )
        with pytest.raises(CorpusValidationError) as exc:
            self._corpus_with(glossary=glossary + [poisoned]).validate()
        assert any("forbidden marker" in i for i in exc.value.issues)

    def test_valid_minimal_corpus_passes(self):
        # Sanity: the synthetic minimal corpus itself must validate cleanly.
        self._corpus_with().validate()
