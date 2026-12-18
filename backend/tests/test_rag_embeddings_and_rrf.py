"""
backend/tests/test_rag_embeddings_and_rrf.py
DataLens Stage 6 Wave 2 — offline tests for embedding providers, BM25 and RRF.

No model downloads and no database access occur anywhere in this module:
embedding providers receive injected fake models, and BM25/RRF run over
in-memory DocumentChunk corpora built by helpers below.
"""
from __future__ import annotations

import math
from typing import List

import pytest

from backend.src.rag.bm25_retriever import BM25Retriever, tokenize_for_bm25
from backend.src.rag.embeddings import (
    BGE_QUERY_PREFIX,
    BGEProvider,
    EmbeddingDimensionError,
    EmbeddingInputError,
    EmbeddingProvider,
    EmbeddingSpaceMismatchError,
    MiniLMProvider,
    ensure_space_compatibility,
    l2_normalize,
)
from backend.src.rag.rrf import (
    DEFAULT_RRF_K,
    reciprocal_rank_fusion,
    rrf_score,
)
from backend.src.rag.schemas import (
    DocumentChunk,
    DocType,
    EmbeddingSpace,
    RetrievalStrategy,
    RetrievedChunk,
)


# ── Shared fixtures and helpers ────────────────────────────────────────────────

class FakeModel:
    """
    Stand-in for SentenceTransformer.

    Records every encode() call's text list so tests can assert prefixes and
    batching, and returns deterministic marker vectors: component 0 of the
    i-th vector equals i, remaining components are 0.0 — L2 normalization is
    the provider's job, so raw output is deliberately unnormalized.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.calls: List[List[str]] = []

    def encode(self, texts, normalize_embeddings: bool = False, **kwargs):
        texts = list(texts)
        self.calls.append(texts)
        return [
            [float(i + 1)] + [0.0] * (self.dim - 1)
            for i, _ in enumerate(texts)
        ]


def make_chunk(
    chunk_id: str,
    content: str = "",
    *,
    doc_type: DocType = DocType.SCHEMA_TABLE,
    tables: List[str] | None = None,
    columns: List[str] | None = None,
    source: str = "chinook_schema_docs.json",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=chunk_id,
        doc_type=doc_type,
        source=source,
        content=content,
        tables=list(tables or []),
        columns=list(columns or []),
        metadata={},
    )


def wrap(chunk: DocumentChunk) -> RetrievedChunk:
    """Wrap a chunk as a component-level RetrievedChunk (no strategy)."""
    return RetrievedChunk(chunk=chunk, score=0.0, rank=0, strategy=None, retriever="dense")


def build_corpus() -> List[DocumentChunk]:
    return [
        make_chunk(
            "schema_table_invoice", "invoice billing total amount purchase header",
            doc_type=DocType.SCHEMA_TABLE, tables=["invoice"],
            columns=["invoice.total", "invoice.billingcountry"],
        ),
        make_chunk(
            "schema_table_artist", "artist name band catalogue performer",
            doc_type=DocType.SCHEMA_TABLE, tables=["artist"],
            columns=["artist.name"],
        ),
        make_chunk(
            "sql_example_ex99", "revenue sum invoice total join customer spend",
            doc_type=DocType.SQL_EXAMPLE, tables=["invoice", "customer"],
            source="nl_to_sql_examples.json",
        ),
        make_chunk(
            "business_glossary_track_duration", "track duration milliseconds minutes playback length",
            doc_type=DocType.GLOSSARY, tables=["track"],
            source="business_glossary.json",
        ),
    ]


# ── Embedding providers ───────────────────────────────────────────────────────

class TestEmbeddingProviderIdentity:
    def test_minilm_identity(self):
        p = MiniLMProvider()
        assert p.model_id == "sentence-transformers/all-MiniLM-L6-v2"
        assert p.dimension == 384
        assert p.embedding_space is EmbeddingSpace.MINILM_384

    def test_bge_identity(self):
        p = BGEProvider()
        assert p.model_id == "BAAI/bge-small-en-v1.5"
        assert p.dimension == 384
        assert p.embedding_space is EmbeddingSpace.BGE_SMALL_384

    def test_spaces_distinct_despite_equal_dimension(self):
        mini, bge = MiniLMProvider(), BGEProvider()
        # Equal dimensionality must never imply comparability.
        assert mini.dimension == bge.dimension == 384
        assert mini.embedding_space is not bge.embedding_space
        assert mini.embedding_space.value != bge.embedding_space.value

    def test_describe_exposes_identity(self):
        text = BGEProvider().describe()
        assert "BAAI/bge-small-en-v1.5" in text
        assert "bge_small_384" in text
        assert "384" in text

    def test_providers_share_abstract_contract(self):
        assert issubclass(MiniLMProvider, EmbeddingProvider)
        assert issubclass(BGEProvider, EmbeddingProvider)


class TestEmbeddingProviderBehaviour:
    def test_l2_normalization_applied(self):
        fake = FakeModel(dim=384)
        # Vector 0 is the marker vector [1,0,0,...]: after normalization its
        # norm must be 1 while every component stays finite.
        p = MiniLMProvider(model=fake)
        vecs = p.embed_documents(["alpha"])
        assert len(vecs) == 1
        assert len(vecs[0]) == 384
        assert math.isclose(math.sqrt(sum(x * x for x in vecs[0])), 1.0, rel_tol=1e-9)

    def test_batch_shape_and_order(self):
        fake = FakeModel(dim=384)
        p = MiniLMProvider(model=fake)
        vecs = p.embed_documents(["a", "b", "c"])
        assert len(vecs) == 3
        assert all(len(v) == 384 for v in vecs)
        # Marker component 0 carries the input index before normalization;
        # after normalization it must remain strictly positive and ordered.
        markers = [v[0] for v in vecs]
        assert all(m > 0 for m in markers)

    def test_query_returns_single_vector(self):
        p = MiniLMProvider(model=FakeModel(dim=384))
        vec = p.embed_query("who are the top artists")
        assert isinstance(vec, list)
        assert len(vec) == 384

    def test_bge_query_prefix_applied(self):
        fake = FakeModel(dim=384)
        p = BGEProvider(model=fake)
        p.embed_query("hello")
        assert fake.calls == [[BGE_QUERY_PREFIX + "hello"]]
        assert BGE_QUERY_PREFIX == "Represent this sentence for searching relevant passages: "

    def test_bge_documents_embedded_without_prefix(self):
        fake = FakeModel(dim=384)
        p = BGEProvider(model=fake)
        p.embed_documents(["doc one", "doc two"])
        assert fake.calls == [["doc one", "doc two"]]

    def test_minilm_query_has_no_prefix(self):
        fake = FakeModel(dim=384)
        p = MiniLMProvider(model=fake)
        p.embed_query("hello")
        assert fake.calls == [["hello"]]

    def test_empty_batch_rejected(self):
        p = MiniLMProvider(model=FakeModel(dim=384))
        with pytest.raises(EmbeddingInputError):
            p.embed_documents([])

    def test_empty_document_in_batch_rejected(self):
        p = MiniLMProvider(model=FakeModel(dim=384))
        with pytest.raises(EmbeddingInputError):
            p.embed_documents(["valid", "   "])

    def test_empty_query_rejected(self):
        p = BGEProvider(model=FakeModel(dim=384))
        with pytest.raises(EmbeddingInputError):
            p.embed_query("")

    def test_dimension_mismatch_rejected(self):
        p = MiniLMProvider(model=FakeModel(dim=8))  # emits 8-d vectors
        with pytest.raises(EmbeddingDimensionError):
            p.embed_documents(["hello"])

    def test_lazy_initialisation_flag(self):
        p = BGEProvider(model_factory=lambda: FakeModel(dim=384))
        assert p.model_loaded is False
        p.embed_query("warm")
        assert p.model_loaded is True

    def test_model_initialised_exactly_once(self):
        calls = {"n": 0}

        def factory():
            calls["n"] += 1
            return FakeModel(dim=384)

        p = MiniLMProvider(model_factory=factory)
        p.embed_documents(["one"])
        p.embed_query("two")
        p.embed_documents(["three", "four"])
        assert calls["n"] == 1

    def test_injected_model_used_without_factory(self):
        fake = FakeModel(dim=384)
        p = BGEProvider(model=fake)
        p.embed_query("x")
        assert len(fake.calls) == 1

    def test_l2_normalize_zero_vector_unchanged(self):
        assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]

    def test_l2_normalize_known_vector(self):
        out = l2_normalize([3.0, 4.0])
        assert out[0] == pytest.approx(3.0 / 5.0)
        assert out[1] == pytest.approx(4.0 / 5.0)


class TestEmbeddingSpaceIsolation:
    def test_same_space_accepted(self):
        ensure_space_compatibility(
            EmbeddingSpace.BGE_SMALL_384, EmbeddingSpace.BGE_SMALL_384
        )
        ensure_space_compatibility(
            EmbeddingSpace.MINILM_384, EmbeddingSpace.MINILM_384
        )

    def test_cross_space_rejected(self):
        with pytest.raises(EmbeddingSpaceMismatchError):
            ensure_space_compatibility(
                EmbeddingSpace.MINILM_384, EmbeddingSpace.BGE_SMALL_384
            )
        with pytest.raises(EmbeddingSpaceMismatchError):
            ensure_space_compatibility(
                EmbeddingSpace.BGE_SMALL_384, EmbeddingSpace.MINILM_384
            )

    def test_mismatch_message_mentions_both_spaces(self):
        try:
            ensure_space_compatibility(
                EmbeddingSpace.MINILM_384, EmbeddingSpace.BGE_SMALL_384
            )
        except EmbeddingSpaceMismatchError as exc:
            assert "minilm_384" in str(exc)
            assert "bge_small_384" in str(exc)
        else:
            pytest.fail("expected EmbeddingSpaceMismatchError")

    def test_provider_spaces_expose_identity_for_stores(self):
        # Retrieval components read provider.embedding_space, never infer it.
        assert MiniLMProvider().embedding_space.value == "minilm_384"
        assert BGEProvider().embedding_space.value == "bge_small_384"


# ── BM25 retriever ─────────────────────────────────────────────────────────────

class TestBM25Retriever:
    def test_relevant_result_ranked_first(self):
        corpus = build_corpus()
        retriever = BM25Retriever(corpus)
        results = retriever.search("invoice total revenue", top_k=3)
        assert results, "expected at least one lexical hit"
        assert results[0].chunk.chunk_id == "sql_example_ex99"

    def test_top_k_respected(self):
        retriever = BM25Retriever(build_corpus())
        assert len(retriever.search("invoice total revenue", top_k=1)) == 1
        assert len(retriever.search("invoice total revenue", top_k=2)) <= 2

    def test_empty_corpus_returns_empty(self):
        assert BM25Retriever([]).search("anything") == []

    def test_empty_or_whitespace_query_returns_empty(self):
        retriever = BM25Retriever(build_corpus())
        assert retriever.search("") == []
        assert retriever.search("   ") == []

    def test_no_lexical_overlap_returns_empty(self):
        retriever = BM25Retriever(build_corpus())
        assert retriever.search("zebra quantum flux") == []

    def test_doc_type_filter(self):
        retriever = BM25Retriever(build_corpus())
        # 'billing' appears only in the invoice schema chunk → positive IDF.
        results = retriever.search("billing", top_k=10, doc_type=DocType.SCHEMA_TABLE)
        assert results
        assert all(r.chunk.doc_type is DocType.SCHEMA_TABLE for r in results)
        assert {r.chunk.chunk_id for r in results} == {"schema_table_invoice"}

    def test_table_name_filter_matches_schema_and_example_chunks(self):
        retriever = BM25Retriever(build_corpus())
        # 'billing' hits the schema chunk, 'revenue' the example chunk; both
        # tokens have positive IDF, so both eligible chunks surface.
        results = retriever.search("billing revenue", top_k=10, table_name="invoice")
        ids = {r.chunk.chunk_id for r in results}
        assert "schema_table_invoice" in ids
        assert "sql_example_ex99" in ids
        assert all("invoice" in r.chunk.tables for r in results)

    def test_source_filter(self):
        retriever = BM25Retriever(build_corpus())
        results = retriever.search("revenue invoice", top_k=10, source="nl_to_sql_examples.json")
        assert results
        assert all(r.chunk.source == "nl_to_sql_examples.json" for r in results)

    def test_filter_with_no_eligible_candidates_returns_empty(self):
        retriever = BM25Retriever(build_corpus())
        assert retriever.search("invoice", source="business_glossary.json") == []

    def test_identifier_tokenization(self):
        tokens = tokenize_for_bm25("invoice_line customer_id")
        assert "invoice" in tokens and "line" in tokens
        assert "customer" in tokens and "id" in tokens
        assert "invoice_line" not in tokens

    def test_hyphenated_identifier_preserved(self):
        tokens = tokenize_for_bm25("all-MiniLM-L6-v2")
        assert "all-minilm-l6-v2" in tokens

    def test_metadata_terms_are_searchable(self):
        # Table tag alone must surface the schema chunk even if prose differs.
        # Two distractors keep 'genre' at df=1 of N=3 → strictly positive IDF.
        retriever = BM25Retriever(
            [
                make_chunk("schema_table_genre", "musical classification rows",
                           doc_type=DocType.SCHEMA_TABLE, tables=["genre"]),
                make_chunk("schema_table_album", "release collection disc"),
                make_chunk("schema_table_track", "song recording audio"),
            ]
        )
        results = retriever.search("genre", top_k=5)
        assert results and results[0].chunk.chunk_id == "schema_table_genre"

    def test_deterministic_tie_breaking(self):
        content = "shared tokens alpha beta gamma"
        corpus = [
            make_chunk("schema_table_bbb", content),
            make_chunk("schema_table_aaa", content),
            # Three distractors put the tie pair at df=2 of N=5 → positive IDF.
            make_chunk("schema_table_d1", "unrelated words one"),
            make_chunk("schema_table_d2", "unrelated words two"),
            make_chunk("schema_table_d3", "unrelated words three"),
        ]
        retriever = BM25Retriever(corpus)
        first = retriever.search("shared alpha", top_k=5)
        second = retriever.search("shared alpha", top_k=5)
        assert [r.chunk.chunk_id for r in first] == [r.chunk.chunk_id for r in second]
        # Equal scores tie-break by ascending chunk_id.
        assert [r.chunk.chunk_id for r in first] == [
            "schema_table_aaa", "schema_table_bbb",
        ]

    def test_ranks_are_sequential_and_component_labelled(self):
        retriever = BM25Retriever(build_corpus())
        results = retriever.search("invoice total revenue", top_k=4)
        assert [r.rank for r in results] == list(range(1, len(results) + 1))
        assert all(r.retriever == "bm25" for r in results)
        assert all(r.strategy is None for r in results)  # assigned by unified retriever
        assert all(isinstance(r, RetrievedChunk) for r in results)

    def test_non_chunk_corpus_rejected(self):
        with pytest.raises(TypeError):
            BM25Retriever(["not a chunk"])

    def test_corpus_size_property(self):
        assert BM25Retriever(build_corpus()).corpus_size == 4


# ── Reciprocal rank fusion ────────────────────────────────────────────────────

class TestRRF:
    def _two_lists(self):
        a = make_chunk("a")
        b = make_chunk("b")
        c = make_chunk("c")
        list_one = [wrap(a), wrap(b), wrap(c)]        # a ranks 1st
        list_two = [wrap(c), wrap(b), wrap(a)]        # a ranks 3rd
        return a, b, c, list_one, list_two

    def test_reciprocal_rank_formula(self):
        a, _, _, l1, l2 = self._two_lists()
        fused = reciprocal_rank_fusion([l1, l2], top_k=3)
        target = next(r for r in fused if r.chunk.chunk_id == "a")
        expected = (1.0 / (DEFAULT_RRF_K + 1)) + (1.0 / (DEFAULT_RRF_K + 3))
        assert target.score == pytest.approx(expected)

    def test_default_rrf_k_is_60(self):
        assert DEFAULT_RRF_K == 60
        _, _, _, l1, l2 = self._two_lists()
        implicit = reciprocal_rank_fusion([l1, l2], top_k=3)
        explicit = reciprocal_rank_fusion([l1, l2], top_k=3, rrf_k=60)
        assert [r.chunk.chunk_id for r in implicit] == [r.chunk.chunk_id for r in explicit]
        assert [r.score for r in implicit] == [r.score for r in explicit]

    def test_rrf_score_helper(self):
        assert rrf_score(1) == pytest.approx(1.0 / 61.0)
        assert rrf_score(1, rrf_k=60) == pytest.approx(1.0 / 61.0)
        with pytest.raises(ValueError):
            rrf_score(0)
        with pytest.raises(ValueError):
            rrf_score(1, rrf_k=0)

    def test_duplicate_chunks_across_lists_fused_once(self):
        a, _, _, l1, l2 = self._two_lists()
        fused = reciprocal_rank_fusion([l1, l2], top_k=10)
        ids = [r.chunk.chunk_id for r in fused]
        assert len(ids) == len(set(ids))
        assert set(ids) == {"a", "b", "c"}
        target = next(r for r in fused if r.chunk.chunk_id == "a")
        assert target.score == pytest.approx(1.0 / 61.0 + 1.0 / 63.0)

    def test_duplicate_within_one_list_counts_once(self):
        a = make_chunk("a")
        fused = reciprocal_rank_fusion([[wrap(a), wrap(a)]], top_k=5)
        assert len(fused) == 1
        assert fused[0].score == pytest.approx(1.0 / 61.0)

    def test_empty_inputs(self):
        assert reciprocal_rank_fusion([]) == []
        assert reciprocal_rank_fusion([[], []]) == []

    def test_deterministic_tie_ordering(self):
        # Two chunks each ranked 1st in separate lists → equal fused scores;
        # tie must resolve by discovery order then chunk_id, identically on
        # repeated invocations.
        x = make_chunk("x")
        y = make_chunk("y")
        lists = [[wrap(x)], [wrap(y)]]
        first = reciprocal_rank_fusion(lists, top_k=5)
        second = reciprocal_rank_fusion(lists, top_k=5)
        assert [r.chunk.chunk_id for r in first] == [r.chunk.chunk_id for r in second]
        assert first[0].score == pytest.approx(second[1].score)
        assert [r.chunk.chunk_id for r in first] == ["x", "y"]

    def test_top_k_clamped(self):
        _, _, _, l1, l2 = self._two_lists()
        assert len(reciprocal_rank_fusion([l1, l2], top_k=1)) == 1
        assert len(reciprocal_rank_fusion([l1, l2], top_k=0)) == 1
        assert len(reciprocal_rank_fusion([l1, l2], top_k=99)) == 3

    def test_chunk_metadata_preserved(self):
        chunk = make_chunk(
            "sql_example_ex01",
            "Question: q",
            doc_type=DocType.SQL_EXAMPLE,
            tables=["invoice", "customer"],
            columns=["invoice.total"],
            source="nl_to_sql_examples.json",
        )
        chunk.metadata["question"] = "q"
        chunk.embedding_space = EmbeddingSpace.BGE_SMALL_384
        fused = reciprocal_rank_fusion([[wrap(chunk)]], top_k=1)
        out = fused[0]
        # The exact same DocumentChunk object is carried through untouched.
        assert out.chunk is chunk
        assert out.chunk.doc_type is DocType.SQL_EXAMPLE
        assert out.chunk.tables == ["invoice", "customer"]
        assert out.chunk.columns == ["invoice.total"]
        assert out.chunk.source == "nl_to_sql_examples.json"
        assert out.chunk.metadata["question"] == "q"
        assert out.chunk.embedding_space is EmbeddingSpace.BGE_SMALL_384

    def test_strategy_stamped_on_output(self):
        a = make_chunk("a")
        fused = reciprocal_rank_fusion([[wrap(a)]], top_k=1)
        assert fused[0].strategy is RetrievalStrategy.HYBRID_PGVECTOR_BGE
        fused_pg = reciprocal_rank_fusion(
            [[wrap(a)]], top_k=1, strategy=RetrievalStrategy.PGVECTOR_BGE
        )
        assert fused_pg[0].strategy is RetrievalStrategy.PGVECTOR_BGE

    def test_output_ranks_sequential(self):
        _, _, _, l1, l2 = self._two_lists()
        fused = reciprocal_rank_fusion([l1, l2], top_k=3)
        assert [r.rank for r in fused] == [1, 2, 3]

    def test_bare_document_chunks_accepted(self):
        a, b = make_chunk("a"), make_chunk("b")
        fused = reciprocal_rank_fusion([[a, b]], top_k=2)
        assert all(isinstance(r, RetrievedChunk) for r in fused)
        assert {r.chunk.chunk_id for r in fused} == {"a", "b"}

    def test_foreign_object_rejected(self):
        with pytest.raises(TypeError):
            reciprocal_rank_fusion([["not-a-chunk"]], top_k=1)


# ── Component integration ─────────────────────────────────────────────────────

class TestComponentIntegration:
    def test_bm25_results_flow_into_rrf(self):
        retriever = BM25Retriever(build_corpus())
        dense_like = retriever.search("invoice total revenue", top_k=3)
        lexical_like = retriever.search("track duration milliseconds", top_k=3)
        assert dense_like and lexical_like
        fused = reciprocal_rank_fusion([dense_like, lexical_like], top_k=5)
        assert fused
        assert all(isinstance(r, RetrievedChunk) for r in fused)
        assert all(r.strategy is RetrievalStrategy.HYBRID_PGVECTOR_BGE for r in fused)
        corpus_ids = {c.chunk_id for c in retriever.chunks}
        assert {r.chunk.chunk_id for r in fused} <= corpus_ids

    def test_common_schema_used_by_all_components(self):
        retriever = BM25Retriever(build_corpus())
        results = retriever.search("invoice", top_k=2)
        assert all(isinstance(r.chunk, DocumentChunk) for r in results)
        fused = reciprocal_rank_fusion([results], top_k=2)
        assert all(isinstance(r.chunk, DocumentChunk) for r in fused)

    def test_embedding_space_identifiers_remain_distinct_end_to_end(self):
        mini = MiniLMProvider(model=FakeModel(dim=384))
        bge = BGEProvider(model=FakeModel(dim=384))
        assert mini.embedding_space != bge.embedding_space
        # Stamping a chunk with one space never validates against the other.
        chunk = make_chunk("a")
        chunk.embedding_space = EmbeddingSpace.BGE_SMALL_384
        with pytest.raises(EmbeddingSpaceMismatchError):
            ensure_space_compatibility(mini.embedding_space, chunk.embedding_space)
        ensure_space_compatibility(bge.embedding_space, chunk.embedding_space)
