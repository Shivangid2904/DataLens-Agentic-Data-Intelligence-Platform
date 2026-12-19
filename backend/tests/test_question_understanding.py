"""
backend/tests/test_question_understanding.py
DataLens Stage 7, Wave 1 — Unit Tests for Schema-Aware Question Understanding.

All tests run completely offline using mocked/in-memory DatabaseSchema and
mocked RetrieverService (no embedding downloads, no LLM calls, no live DB).
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from backend.src.agents.text_to_sql import (
    QuestionUnderstandingResult,
    RelevantTable,
    RequiredOperations,
    SchemaAwareQuestionAnalyzer,
    SchemaSupportStatus,
)
from backend.src.db.introspector import ColumnInfo, DatabaseSchema, ForeignKey, TableSchema
from backend.src.rag.schemas import DocType, DocumentChunk, GlossaryTerm, RetrievedChunk


def _chinook_like_schema() -> DatabaseSchema:
    return DatabaseSchema(
        database="datalens",
        tables=[
            TableSchema(
                table_name="artist",
                columns=[
                    ColumnInfo(name="artistid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="name", data_type="character varying", is_nullable=True),
                ],
                primary_keys=["artistid"],
                foreign_keys=[],
            ),
            TableSchema(
                table_name="album",
                columns=[
                    ColumnInfo(name="albumid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="title", data_type="character varying", is_nullable=False),
                    ColumnInfo(name="artistid", data_type="integer", is_nullable=False),
                ],
                primary_keys=["albumid"],
                foreign_keys=[
                    ForeignKey(column="artistid", referenced_table="artist", referenced_column="artistid")
                ],
            ),
            TableSchema(
                table_name="track",
                columns=[
                    ColumnInfo(name="trackid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="name", data_type="character varying", is_nullable=False),
                    ColumnInfo(name="albumid", data_type="integer", is_nullable=True),
                    ColumnInfo(name="genreid", data_type="integer", is_nullable=True),
                    ColumnInfo(name="milliseconds", data_type="integer", is_nullable=False),
                    ColumnInfo(name="unitprice", data_type="numeric", is_nullable=False),
                ],
                primary_keys=["trackid"],
                foreign_keys=[
                    ForeignKey(column="albumid", referenced_table="album", referenced_column="albumid"),
                    ForeignKey(column="genreid", referenced_table="genre", referenced_column="genreid"),
                ],
            ),
            TableSchema(
                table_name="genre",
                columns=[
                    ColumnInfo(name="genreid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="name", data_type="character varying", is_nullable=True),
                ],
                primary_keys=["genreid"],
                foreign_keys=[],
            ),
            TableSchema(
                table_name="customer",
                columns=[
                    ColumnInfo(name="customerid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="firstname", data_type="character varying", is_nullable=False),
                    ColumnInfo(name="lastname", data_type="character varying", is_nullable=False),
                    ColumnInfo(name="country", data_type="character varying", is_nullable=True),
                ],
                primary_keys=["customerid"],
                foreign_keys=[],
            ),
            TableSchema(
                table_name="invoice",
                columns=[
                    ColumnInfo(name="invoiceid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="customerid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="invoicedate", data_type="timestamp without time zone", is_nullable=False),
                    ColumnInfo(name="billingcountry", data_type="character varying", is_nullable=True),
                    ColumnInfo(name="total", data_type="numeric", is_nullable=False),
                ],
                primary_keys=["invoiceid"],
                foreign_keys=[
                    ForeignKey(column="customerid", referenced_table="customer", referenced_column="customerid")
                ],
            ),
            TableSchema(
                table_name="invoiceline",
                columns=[
                    ColumnInfo(name="invoicelineid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="invoiceid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="trackid", data_type="integer", is_nullable=False),
                    ColumnInfo(name="unitprice", data_type="numeric", is_nullable=False),
                    ColumnInfo(name="quantity", data_type="integer", is_nullable=False),
                ],
                primary_keys=["invoicelineid"],
                foreign_keys=[
                    ForeignKey(column="invoiceid", referenced_table="invoice", referenced_column="invoiceid"),
                    ForeignKey(column="trackid", referenced_table="track", referenced_column="trackid"),
                ],
            ),
        ],
    )


class TestPydanticValidation:
    def test_result_model_validates_and_rejects_invalid_status(self):
        res = QuestionUnderstandingResult(
            question="List artists",
            relevant_tables=[RelevantTable(table_name="artist", score=3.0, reason="matched")],
            support_status=SchemaSupportStatus.SUPPORTED,
            reasoning_summary="Matched artist table.",
        )
        assert res.support_status == SchemaSupportStatus.SUPPORTED
        with pytest.raises(ValidationError):
            QuestionUnderstandingResult(
                question="List artists",
                support_status="not_a_status",  # type: ignore[arg-type]
                reasoning_summary="bad",
            )

    def test_required_operations_limit_must_be_positive(self):
        with pytest.raises(ValidationError):
            RequiredOperations(limit=0)


class TestSchemaMatchingAndJoinPaths:
    @pytest.mark.asyncio
    async def test_multi_table_join_path_discovers_bridge_table(self):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_like_schema())
        res = await analyzer.analyze("Which artists have the most tracks?")

        assert res.support_status == SchemaSupportStatus.SUPPORTED
        assert res.is_ambiguous is False
        table_names = [t.table_name for t in res.relevant_tables]
        assert "artist" in table_names
        assert "track" in table_names
        assert "album" in table_names  # bridge table discovered via FK BFS
        assert any(jp.tables == ["artist", "album", "track"] or jp.tables == ["track", "album", "artist"] for jp in res.join_paths)
        assert res.required_operations.aggregation is True
        assert res.required_operations.group_by is True
        assert res.required_operations.order_by is True

    @pytest.mark.asyncio
    async def test_customer_spending_identifies_monetary_columns_and_joins(self):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_like_schema())
        res = await analyzer.analyze("Which customers spent the most money?")

        assert res.support_status == SchemaSupportStatus.SUPPORTED
        table_names = {t.table_name for t in res.relevant_tables}
        assert "customer" in table_names
        assert "invoice" in table_names
        col_names = {(c.table_name, c.column_name) for c in res.relevant_columns}
        assert ("invoice", "total") in col_names
        assert "SUM" in res.required_operations.aggregation_functions

    @pytest.mark.asyncio
    async def test_filtering_sorting_and_limit_detection(self):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_like_schema())
        res = await analyzer.analyze(
            "Show the top 5 tracks from 2023 ordered by unitprice"
        )
        assert res.support_status == SchemaSupportStatus.SUPPORTED
        assert res.required_operations.where is True
        assert res.required_operations.order_by is True
        assert res.required_operations.limit == 5

    @pytest.mark.asyncio
    async def test_generic_non_chinook_schema_works(self):
        custom_schema = DatabaseSchema(
            database="warehouse",
            tables=[
                TableSchema(
                    table_name="department",
                    columns=[
                        ColumnInfo(name="dept_id", data_type="integer", is_nullable=False),
                        ColumnInfo(name="dept_name", data_type="text", is_nullable=False),
                    ],
                    primary_keys=["dept_id"],
                    foreign_keys=[],
                ),
                TableSchema(
                    table_name="shipment",
                    columns=[
                        ColumnInfo(name="shipment_id", data_type="integer", is_nullable=False),
                        ColumnInfo(name="dept_id", data_type="integer", is_nullable=False),
                        ColumnInfo(name="weight_kg", data_type="numeric", is_nullable=False),
                    ],
                    primary_keys=["shipment_id"],
                    foreign_keys=[
                        ForeignKey(column="dept_id", referenced_table="department", referenced_column="dept_id")
                    ],
                ),
            ],
        )
        analyzer = SchemaAwareQuestionAnalyzer(custom_schema)
        res = await analyzer.analyze("What is the average weight_kg per department?")
        assert res.support_status == SchemaSupportStatus.SUPPORTED
        assert {t.table_name for t in res.relevant_tables} == {"department", "shipment"}
        assert "AVG" in res.required_operations.aggregation_functions


class TestAmbiguityUnsupportedAndEdgeCases:
    @pytest.mark.asyncio
    async def test_ambiguous_best_customers_detected(self):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_like_schema())
        res = await analyzer.analyze("Show me the best customers.")

        assert res.is_ambiguous is True
        assert res.support_status == SchemaSupportStatus.AMBIGUOUS
        assert res.clarification_question is not None
        assert len(res.clarification_options) >= 1
        assert any("invoice" in opt.lower() for opt in res.clarification_options)

    @pytest.mark.asyncio
    async def test_unsupported_question_handled_gracefully(self):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_like_schema())
        res = await analyzer.analyze("What is the weather forecast in Tokyo tomorrow?")

        assert res.support_status == SchemaSupportStatus.UNSUPPORTED
        assert res.relevant_tables == []
        assert res.is_ambiguous is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_q", ["", "   ", "???"])
    async def test_empty_or_malformed_question_handled(self, bad_q: str):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_like_schema())
        res = await analyzer.analyze(bad_q)

        assert res.support_status == SchemaSupportStatus.INVALID
        assert res.relevant_tables == []

    @pytest.mark.asyncio
    async def test_schema_with_missing_metadata_resilient(self):
        sparse_schema = DatabaseSchema(
            database="sparse",
            tables=[
                TableSchema(
                    table_name="orders",
                    columns=[ColumnInfo(name="amount", data_type="", is_nullable=True)],
                    primary_keys=[],
                    foreign_keys=[],
                )
            ],
        )
        analyzer = SchemaAwareQuestionAnalyzer(sparse_schema)
        res = await analyzer.analyze("Total amount for orders")
        assert res.support_status == SchemaSupportStatus.SUPPORTED
        assert res.relevant_tables[0].table_name == "orders"

    @pytest.mark.asyncio
    async def test_optional_retriever_and_glossary_enrichment(self):
        mock_retriever = MagicMock()
        mock_retriever.search = AsyncMock(
            return_value=[
                RetrievedChunk(
                    chunk=DocumentChunk(
                        chunk_id="glossary_ltv",
                        doc_id="ltv",
                        doc_type=DocType.GLOSSARY,
                        source="business_glossary.json",
                        content="Customer lifetime value is SUM(invoice.total).",
                        tables=["customer", "invoice"],
                        columns=["invoice.total"],
                    ),
                    score=0.95,
                    rank=1,
                )
            ]
        )
        glossary = [
            GlossaryTerm(
                term="Customer Lifetime Value",
                definition="Total spending per customer across all invoices.",
                formula="SUM(invoice.total)",
                related_tables=["customer", "invoice"],
                related_columns=["invoice.total"],
            )
        ]
        analyzer = SchemaAwareQuestionAnalyzer(
            _chinook_like_schema(),
            glossary_terms=glossary,
            retriever=mock_retriever,
        )
        res = await analyzer.analyze("Calculate customer lifetime value")
        assert res.support_status == SchemaSupportStatus.SUPPORTED
        assert "ltv" in res.retrieved_doc_ids
        assert {t.table_name for t in res.relevant_tables} >= {"customer", "invoice"}
