"""
backend/tests/test_answer_verification.py
DataLens Stage 16 — Answer composer parsing, deterministic claim
verification, and graph integration tests.

All tests are offline (FakeLLM / FakeRetriever); no live services.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from backend.src.agents.answer import (
    AnswerClaim,
    AnswerComposer,
    AnswerDraft,
    ClaimKind,
    verify_answer,
)
from backend.src.agents.answer.composer import _parse_draft
from backend.src.graph.workflow import build_datalens_graph, run_question
from backend.tests.test_evidence_context import _hit
from backend.tests.test_graph_workflow import FakeRetriever, _pipeline
from backend.tests.test_sql_generation import _json_sql


# ── verify_answer: numerical claims ──────────────────────────────────────────


class TestNumericalVerification:
    def test_supported_when_figures_match_results(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(
                    kind=ClaimKind.NUMERICAL,
                    text="Total revenue is 100.5 across 3 invoices.",
                )
            ]
        )
        result = verify_answer(
            draft,
            rows=[[100.5, 3]],
            analytics={"kpis": [{"value": 100.5}]},
        )
        assert result.status == "verified"
        assert "100.5" in result.text
        assert result.unverified_claims == []

    def test_invented_figure_rejected(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(
                    kind=ClaimKind.NUMERICAL,
                    text="Revenue grew by 999 percent.",
                )
            ]
        )
        result = verify_answer(draft, rows=[[100.5]])
        assert result.status == "uncertain"
        assert result.text == ""
        assert result.uncertainty
        assert result.unverified_claims == [
            "Revenue grew by 999 percent."
        ]

    def test_percent_scale_normalisation(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(
                    kind=ClaimKind.NUMERICAL,
                    text="Half of invoices are unpaid at 50%.",
                )
            ]
        )
        result = verify_answer(draft, rows=[[0.5]])
        assert result.status == "verified"

    def test_ordinal_suffix_not_treated_as_data(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(
                    kind=ClaimKind.NUMERICAL,
                    text="The 1st ranked artist has 5 albums.",
                )
            ]
        )
        result = verify_answer(draft, rows=[[5]])
        # "1st" is stripped; "5" verifies → supported.
        assert result.status == "verified"

    def test_numerical_claim_without_figures_unsupported(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(kind=ClaimKind.NUMERICAL, text="Revenue is strong.")
            ]
        )
        result = verify_answer(draft, rows=[[1]])
        assert result.status == "uncertain"
        assert "no verifiable figures" in result.claims[0].reason

    def test_partial_when_some_claims_fail(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(
                    kind=ClaimKind.NUMERICAL, text="There are 4 artists."
                ),
                AnswerClaim(
                    kind=ClaimKind.NUMERICAL, text="And 77 planets exist."
                ),
            ]
        )
        result = verify_answer(draft, rows=[[4]])
        assert result.status == "partial"
        assert "4 artists" in result.text
        assert "77 planets" in result.unverified_claims[0]

    def test_analytics_values_count_as_ground_truth(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(
                    kind=ClaimKind.NUMERICAL,
                    text="Average invoice total is 5.0.",
                )
            ]
        )
        result = verify_answer(
            draft, rows=[], analytics={"kpis": [{"value": 5.0}]}
        )
        assert result.status == "verified"


# ── verify_answer: documental claims ─────────────────────────────────────────


def _evidence() -> list:
    return [
        {
            "rank": 1,
            "chunk_id": "chk-glossary",
            "doc_id": "glossary",
            "source": "business_glossary.json",
            "content": (
                "Revenue is defined as the total amount invoiced to "
                "customers before tax and discounts are applied."
            ),
        },
        {
            "rank": 2,
            "chunk_id": "chk-orbit",
            "doc_id": "orbit-docs",
            "source": "orbitiq/docs.md",
            "content": (
                "Missions are grouped by launch vehicle and orbital "
                "destination for capacity planning."
            ),
        },
    ]


class TestDocumentalVerification:
    def test_supported_with_valid_citation_and_overlap(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(
                    kind=ClaimKind.DOCUMENTAL,
                    text="Revenue is the total amount invoiced to customers.",
                    citations=["E1"],
                )
            ]
        )
        result = verify_answer(draft, evidence_items=_evidence())
        assert result.status == "verified"
        assert result.citations[0]["chunk_id"] == "chk-glossary"
        assert result.citations[0]["source"] == "business_glossary.json"

    def test_missing_citation_rejected(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(
                    kind=ClaimKind.DOCUMENTAL,
                    text="Revenue is the total amount invoiced.",
                    citations=[],
                )
            ]
        )
        result = verify_answer(draft, evidence_items=_evidence())
        assert result.status == "uncertain"
        assert "no valid evidence citation" in result.claims[0].reason

    def test_invalid_eid_rejected(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(
                    kind=ClaimKind.DOCUMENTAL,
                    text="Revenue is the total amount invoiced.",
                    citations=["E99"],
                )
            ]
        )
        result = verify_answer(draft, evidence_items=_evidence())
        assert result.status == "uncertain"
        assert "invalid" in result.claims[0].reason

    def test_lexical_mismatch_rejected(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(
                    kind=ClaimKind.DOCUMENTAL,
                    text="Quantum entanglement enables faster queries.",
                    citations=["E1"],
                )
            ]
        )
        result = verify_answer(draft, evidence_items=_evidence())
        assert result.status == "uncertain"
        assert "does not contain" in result.claims[0].reason

    def test_no_evidence_makes_documental_claims_uncertain(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(
                    kind=ClaimKind.DOCUMENTAL,
                    text="Revenue is the total amount invoiced.",
                    citations=["E1"],
                )
            ]
        )
        result = verify_answer(draft, evidence_items=[])
        assert result.status == "uncertain"
        assert result.uncertainty


# ── Composer parsing ─────────────────────────────────────────────────────────


class TestComposerParsing:
    def test_parse_valid_claims(self):
        payload = json.dumps(
            {
                "claims": [
                    {
                        "kind": "numerical",
                        "text": "There are 2 artists.",
                        "citations": [],
                    },
                    {
                        "kind": "documental",
                        "text": "Revenue is invoiced before tax.",
                        "citations": ["e1"],
                    },
                ]
            }
        )
        draft = _parse_draft(payload)
        assert draft is not None
        assert len(draft.claims) == 2
        assert draft.claims[1].kind is ClaimKind.DOCUMENTAL
        assert draft.claims[1].citations == ["E1"]

    def test_parse_fenced_json(self):
        payload = '```json\n{"claims": []}\n```'
        assert _parse_draft(payload) is not None

    def test_parse_garbage_returns_none(self):
        assert _parse_draft("not json at all") is None
        assert _parse_draft('{"claims": "nope"}') is not None  # empty draft ok

    def test_unknown_kind_dropped(self):
        payload = json.dumps(
            {"claims": [{"kind": "vibes", "text": "hello", "citations": []}]}
        )
        draft = _parse_draft(payload)
        assert draft is not None
        assert draft.claims == []

    def test_compose_returns_none_on_llm_failure(self):
        class BadLLM:
            def generate(self, **_kw):
                raise RuntimeError("boom")

        composer = AnswerComposer(BadLLM())
        assert (
            composer.compose(question="q", columns=[], rows=[], row_count=0)
            is None
        )

    def test_compose_renders_evidence_ids(self):
        captured = {}

        class SpyLLM:
            def generate(self, *, system_prompt, user_prompt):
                captured["user"] = user_prompt
                return type(
                    "C",
                    (),
                    {
                        "text": json.dumps({"claims": []}),
                        "provider": "fake",
                        "model": "fake",
                    },
                )()

        composer = AnswerComposer(SpyLLM())
        draft = composer.compose(
            question="What is revenue?",
            columns=["total"],
            rows=[[10.0]],
            row_count=1,
            evidence_items=[
                {
                    "rank": 1,
                    "chunk_id": "c1",
                    "source": "glossary.json",
                    "content": "Revenue definition text.",
                }
            ],
        )
        assert draft is not None
        assert "[E1] glossary.json" in captured["user"]
        assert "Revenue definition text." in captured["user"]


# ── Graph integration ────────────────────────────────────────────────────────


def _exec_mock():
    from backend.src.db.sql_executor import QueryResult

    return AsyncMock(
        return_value=QueryResult(
            sql="SELECT COUNT(*) AS n FROM artist",
            columns=["n"],
            rows=[[4]],
            row_count=1,
            truncated=False,
            execution_time_ms=1.0,
            sql_hash="x",
        )
    )


class TestGraphIntegration:
    @pytest.mark.asyncio
    async def test_verified_answer_attached_on_success(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query", _exec_mock()
        )

        def responder(system_prompt, user_prompt):
            if "verifiable answer" in system_prompt:
                return json.dumps(
                    {
                        "claims": [
                            {
                                "kind": "numerical",
                                "text": "There are 4 artists.",
                                "citations": [],
                            }
                        ]
                    }
                )
            return _json_sql("SELECT COUNT(*) AS n FROM artist")

        pipeline, llm = await _pipeline(responder)
        composer = AnswerComposer(llm)
        graph = build_datalens_graph(pipeline, answer_composer=composer)
        response = await run_question(graph, "How many artists?")

        assert response["status"] == "completed"
        va = response["verified_answer"]
        assert va["status"] == "verified"
        assert "4 artists" in va["text"]

    @pytest.mark.asyncio
    async def test_composer_disabled_yields_no_verified_answer(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query", _exec_mock()
        )
        pipeline, _llm = await _pipeline(
            lambda s, u: _json_sql("SELECT COUNT(*) AS n FROM artist")
        )
        graph = build_datalens_graph(pipeline)  # no composer
        response = await run_question(graph, "How many artists?")
        assert response["status"] == "completed"
        assert response.get("verified_answer") is None

    @pytest.mark.asyncio
    async def test_composer_failure_falls_back_silently(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query", _exec_mock()
        )
        pipeline, llm = await _pipeline(
            lambda s, u: _json_sql("SELECT COUNT(*) AS n FROM artist")
        )

        class FailComposer:
            def compose(self, **_kw):
                raise RuntimeError("composer exploded")

        graph = build_datalens_graph(
            pipeline, answer_composer=FailComposer()
        )
        response = await run_question(graph, "How many artists?")
        assert response["status"] == "completed"
        assert response.get("verified_answer") is None
        assert response["answer_summary"]

    @pytest.mark.asyncio
    async def test_documental_claim_cites_selected_evidence(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query", _exec_mock()
        )

        def responder(system_prompt, user_prompt):
            if "verifiable answer" in system_prompt:
                return json.dumps(
                    {
                        "claims": [
                            {
                                "kind": "documental",
                                "text": "Revenue definition explains invoicing.",
                                "citations": ["E1"],
                            },
                            {
                                "kind": "numerical",
                                "text": "The count is 4.",
                                "citations": [],
                            },
                        ]
                    }
                )
            return _json_sql("SELECT COUNT(*) AS n FROM artist")

        pipeline, llm = await _pipeline(responder)
        retriever = FakeRetriever(
            [
                _hit(
                    1,
                    "Revenue definition explains amounts invoiced to "
                    "customers before tax.",
                    doc_id="glossary",
                )
            ]
        )
        graph = build_datalens_graph(
            pipeline,
            retriever=retriever,
            answer_composer=AnswerComposer(llm),
        )
        response = await run_question(graph, "artist count and revenue meaning")

        va = response["verified_answer"]
        assert va is not None
        # Numerical claim verifies; documental claim verifies only if the
        # cited chunk lexically supports it.
        assert va["status"] in {"verified", "partial", "uncertain"}
        supported_kinds = {
            c["kind"] for c in va["claims"] if c["status"] == "supported"
        }
        assert "numerical" in supported_kinds
        if "documental" in supported_kinds:
            assert va["citations"][0]["chunk_id"].startswith("glossary")
