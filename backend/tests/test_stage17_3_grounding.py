"""
backend/tests/test_stage17_3_grounding.py
DataLens Stage 17.3 — Column grounding and declared join-path enforcement.

Offline tests. The LLM is mocked or bypassed; SQL is validated, never
executed. Covers the P1 prompt-side column grounding (join-key visibility
for prompt-withheld tables) and the P2 enforcement extension that applies
the declared-foreign-key rule to implicit (comma/WHERE) joins as well as
explicit JOIN ... ON clauses.
"""

from __future__ import annotations

import pytest

from backend.src.agents.text_to_sql.schemas import (
    JoinPath,
    QuestionUnderstandingResult,
    RelationshipEdge,
    RelevantColumn,
    RelevantTable,
    SchemaSupportStatus,
)
from backend.src.agents.text_to_sql.schema_context import build_schema_context
from backend.src.db.introspector import (
    ColumnInfo,
    DatabaseSchema,
    ForeignKey,
    TableSchema,
)
from backend.src.db.sql_validator import (
    InvalidRelationshipError,
    SQLValidator,
    SQLValidationError,
)
from backend.tests.test_sql_generation import (
    _generator,
    _json_sql,
    _schema,
    _supported_understanding,
)
from backend.src.agents.text_to_sql.schemas import SQLGenerationStatus


def _ci(name: str) -> ColumnInfo:
    return ColumnInfo(name=name, data_type="integer", is_nullable=True)


def _grounded_validator() -> SQLValidator:
    """Chinook-like catalog: artist <- album <- track, customer <- invoice."""
    return SQLValidator(
        known_tables={"artist", "album", "track", "customer", "invoice"},
        known_columns={
            "artist": ["artistid", "name"],
            "album": ["albumid", "title", "artistid"],
            "track": ["trackid", "name", "albumid", "milliseconds", "unitprice"],
            "customer": ["customerid", "firstname", "lastname", "country"],
            "invoice": ["invoiceid", "customerid", "total"],
        },
        foreign_keys=[
            ("album", "artistid", "artist", "artistid"),
            ("track", "albumid", "album", "albumid"),
            ("invoice", "customerid", "customer", "customerid"),
        ],
    )


def _orbitiq_validator() -> SQLValidator:
    """OrbitIQ-like catalog with a different relationship graph."""
    return SQLValidator(
        known_tables={"organizations", "missions", "launch_sites"},
        known_columns={
            "organizations": ["organization_id", "name"],
            "missions": ["mission_id", "organization_id", "launch_year", "is_success"],
            "launch_sites": ["site_id", "country"],
        },
        foreign_keys=[
            ("missions", "organization_id", "organizations", "organization_id"),
        ],
    )


class TestColumnGrounding:
    def test_valid_qualified_column_passes(self):
        outcome = _grounded_validator().validate_result(
            "SELECT a.name FROM artist a"
        )
        assert outcome.is_valid is True

    def test_valid_alias_and_unqualified_column_pass(self):
        outcome = _grounded_validator().validate_result(
            "SELECT name FROM artist"
        )
        assert outcome.is_valid is True

    def test_fabricated_column_rejected_with_actionable_error(self):
        outcome = _grounded_validator().validate_result(
            "SELECT a.mri FROM artist a"
        )
        assert outcome.is_valid is False
        assert outcome.error_type == "UnknownColumnError"
        assert "artist" in (outcome.rejection_reason or "")

    def test_invalid_table_qualifier_rejected(self):
        outcome = _grounded_validator().validate_result(
            "SELECT z.name FROM artist a JOIN album z ON z.artistid = a.artistid"
        )
        # 'z' is a valid alias for album here; use a truly unknown qualifier:
        outcome = _grounded_validator().validate_result(
            "SELECT q.name FROM artist a JOIN album al ON al.artistid = a.artistid"
        )
        assert outcome.is_valid is False
        assert outcome.error_type == "UnknownColumnError"

    def test_cte_and_subquery_columns_checked_per_scope(self):
        outcome = _grounded_validator().validate_result(
            "WITH x AS (SELECT artistid, name FROM artist) "
            "SELECT x.name FROM x"
        )
        assert outcome.is_valid is True
        bad = _grounded_validator().validate_result(
            "WITH x AS (SELECT artistid, bogus FROM artist) SELECT x.bogus FROM x"
        )
        assert bad.is_valid is False
        assert bad.error_type == "UnknownColumnError"

    def test_aggregate_expressions_grounded(self):
        outcome = _grounded_validator().validate_result(
            "SELECT al.artistid, COUNT(*) AS c FROM album al GROUP BY al.artistid"
        )
        assert outcome.is_valid is True
        bad = _grounded_validator().validate_result(
            "SELECT al.nope, COUNT(*) FROM album al GROUP BY al.nope"
        )
        assert bad.is_valid is False
        assert bad.error_type == "UnknownColumnError"

    def test_dataset_isolation(self):
        """OrbitIQ schema must not accept Chinook columns and vice versa."""
        assert _orbitiq_validator().validate_result(
            "SELECT o.name FROM organizations o"
        ).is_valid is True
        rejected = _orbitiq_validator().validate_result(
            "SELECT o.mri FROM organizations o"
        )
        assert rejected.is_valid is False
        assert rejected.error_type == "UnknownColumnError"
        # missions.organization_id exists on OrbitIQ but not on artist.
        assert _grounded_validator().validate_result(
            "SELECT a.organization_id FROM artist a"
        ).is_valid is False


class TestDeclaredJoinEnforcement:
    def test_explicit_declared_join_passes(self):
        outcome = _grounded_validator().validate_result(
            "SELECT a.name, al.title FROM artist a "
            "JOIN album al ON al.artistid = a.artistid"
        )
        assert outcome.is_valid is True

    def test_hallucinated_join_rejected(self):
        outcome = _grounded_validator().validate_result(
            "SELECT a.name, al.title FROM artist a "
            "JOIN album al ON al.title = a.name"
        )
        assert outcome.is_valid is False
        assert outcome.error_type == "InvalidRelationshipError"

    def test_invalid_join_column_rejected_as_unknown_column(self):
        outcome = _grounded_validator().validate_result(
            "SELECT a.name FROM artist a JOIN album al ON al.missing = a.artistid"
        )
        assert outcome.is_valid is False
        assert outcome.error_type == "UnknownColumnError"

    def test_multi_hop_declared_path_passes(self):
        outcome = _grounded_validator().validate_result(
            "SELECT t.name FROM artist a "
            "JOIN album al ON al.artistid = a.artistid "
            "JOIN track t ON t.albumid = al.albumid"
        )
        assert outcome.is_valid is True

    def test_broken_multi_hop_rejected(self):
        outcome = _grounded_validator().validate_result(
            "SELECT t.name FROM artist a "
            "JOIN album al ON al.artistid = a.artistid "
            "JOIN track t ON t.name = al.title"
        )
        assert outcome.is_valid is False
        assert outcome.error_type == "InvalidRelationshipError"

    def test_dataset_specific_relationships(self):
        """missions->organizations is valid on OrbitIQ, meaningless on Chinook."""
        assert _orbitiq_validator().validate_result(
            "SELECT m.mission_id FROM missions m "
            "JOIN organizations o ON m.organization_id = o.organization_id"
        ).is_valid is True
        bad = _orbitiq_validator().validate_result(
            "SELECT m.mission_id FROM missions m "
            "JOIN organizations o ON m.launch_year = o.name"
        )
        assert bad.is_valid is False
        assert bad.error_type == "InvalidRelationshipError"

    def test_alias_reversed_fk_direction_passes(self):
        outcome = _grounded_validator().validate_result(
            "SELECT i.total FROM invoice i "
            "JOIN customer c ON c.customerid = i.customerid"
        )
        assert outcome.is_valid is True


class TestImplicitJoinEnforcement:
    """Stage 17.3 P2: WHERE-clause equijoins get the same FK enforcement."""

    def test_comma_join_with_declared_fk_passes(self):
        outcome = _grounded_validator().validate_result(
            "SELECT a.name, al.title FROM artist a, album al "
            "WHERE al.artistid = a.artistid"
        )
        assert outcome.is_valid is True

    def test_comma_join_with_hallucinated_relationship_rejected(self):
        outcome = _grounded_validator().validate_result(
            "SELECT a.name, al.title FROM artist a, album al "
            "WHERE al.title = a.name"
        )
        assert outcome.is_valid is False
        assert outcome.error_type == "InvalidRelationshipError"
        assert "WHERE" in (outcome.rejection_reason or "")

    def test_implicit_join_chain_multi_hop(self):
        outcome = _grounded_validator().validate_result(
            "SELECT t.name FROM artist a, album al, track t "
            "WHERE al.artistid = a.artistid AND t.albumid = al.albumid"
        )
        assert outcome.is_valid is True

    def test_same_source_equality_is_a_filter_not_a_join(self):
        outcome = _grounded_validator().validate_result(
            "SELECT c.firstname FROM customer c "
            "WHERE c.firstname = c.lastname"
        )
        assert outcome.is_valid is True

    def test_column_to_literal_equality_unaffected(self):
        outcome = _grounded_validator().validate_result(
            "SELECT a.name FROM artist a, album al "
            "WHERE al.artistid = a.artistid AND a.artistid = 1"
        )
        assert outcome.is_valid is True

    def test_cte_columns_stay_permissive(self):
        outcome = _grounded_validator().validate_result(
            "WITH x AS (SELECT albumid, artistid FROM album) "
            "SELECT x.albumid FROM x, artist a WHERE x.artistid = a.artistid"
        )
        assert outcome.is_valid is True

    def test_nested_subquery_predicate_checked_in_own_scope(self):
        # The inner WHERE equality is owned by the inner SELECT; both sides
        # resolve to physical tables there and must follow a declared FK.
        outcome = _grounded_validator().validate_result(
            "SELECT a.name FROM artist a WHERE a.artistid IN "
            "(SELECT al.artistid FROM album al, artist a2 "
            "WHERE al.artistid = a2.artistid)"
        )
        assert outcome.is_valid is True
        bad = _grounded_validator().validate_result(
            "SELECT a.name FROM artist a WHERE a.artistid IN "
            "(SELECT al.artistid FROM album al, artist a2 "
            "WHERE al.title = a2.name)"
        )
        assert bad.is_valid is False
        assert bad.error_type == "InvalidRelationshipError"

    def test_explicit_join_still_enforced_after_refactor(self):
        outcome = _grounded_validator().validate_result(
            "SELECT a.name FROM artist a JOIN album al ON al.title = a.name"
        )
        assert outcome.is_valid is False
        assert outcome.error_type == "InvalidRelationshipError"


class TestJoinKeyPromptVisibility:
    """Stage 17.3 P1: withheld tables expose join keys only."""

    def _understanding(self) -> QuestionUnderstandingResult:
        return QuestionUnderstandingResult(
            question="q",
            relevant_tables=[
                RelevantTable(table_name="artist", score=3.0, reason="matched"),
                RelevantTable(table_name="album", score=1.0, reason="weak"),
                RelevantTable(table_name="track", score=3.0, is_bridge_table=True, reason="bridge"),
            ],
            relationships=[
                RelationshipEdge(
                    from_table="album", from_column="artistid",
                    to_table="artist", to_column="artistid",
                ),
                RelationshipEdge(
                    from_table="track", from_column="albumid",
                    to_table="album", to_column="albumid",
                ),
            ],
            join_paths=[
                JoinPath(
                    tables=["artist", "album", "track"],
                    edges=[
                        RelationshipEdge(
                            from_table="album", from_column="artistid",
                            to_table="artist", to_column="artistid",
                        ),
                        RelationshipEdge(
                            from_table="track", from_column="albumid",
                            to_table="album", to_column="albumid",
                        ),
                    ],
                    description="artist -> album -> track",
                )
            ],
            context_tables=["artist", "track"],
            support_status=SchemaSupportStatus.SUPPORTED,
            reasoning_summary="r",
        )

    def _schema(self) -> DatabaseSchema:
        return DatabaseSchema(
            database="d",
            tables=[
                TableSchema(
                    table_name="artist",
                    columns=[_ci("artistid"), _ci("name")],
                    primary_keys=["artistid"],
                    foreign_keys=[],
                ),
                TableSchema(
                    table_name="album",
                    columns=[_ci("albumid"), _ci("title"), _ci("artistid")],
                    primary_keys=["albumid"],
                    foreign_keys=[
                        ForeignKey(
                            column="artistid",
                            referenced_table="artist",
                            referenced_column="artistid",
                        )
                    ],
                ),
                TableSchema(
                    table_name="track",
                    columns=[_ci("trackid"), _ci("name"), _ci("albumid"), _ci("milliseconds")],
                    primary_keys=["trackid"],
                    foreign_keys=[
                        ForeignKey(
                            column="albumid",
                            referenced_table="album",
                            referenced_column="albumid",
                        )
                    ],
                ),
            ],
        )

    def test_withheld_table_shows_join_keys_only(self):
        context = build_schema_context(self._understanding(), self._schema())
        album_section = context.split("- album [join keys only]")[1].split("- track")[0]
        assert "artistid" in album_section
        assert "albumid" in album_section
        assert "title" not in album_section

    def test_context_table_shows_all_columns(self):
        context = build_schema_context(self._understanding(), self._schema())
        track_section = context.split("- track [bridge]")[1].split("Foreign keys")[0]
        assert "milliseconds" in track_section
        assert "albumid" in track_section

    def test_withheld_table_without_fk_relationship_is_omitted(self):
        understanding = self._understanding().model_copy(
            update={
                "relevant_tables": [
                    RelevantTable(table_name="artist", score=3.0, reason="matched"),
                    RelevantTable(table_name="customer", score=1.0, reason="weak"),
                ],
                "relationships": [],
                "join_paths": [],
                "context_tables": ["artist"],
            }
        )
        schema = self._schema().model_copy(
            update={
                "tables": self._schema().tables
                + [
                    TableSchema(
                        table_name="customer",
                        columns=[_ci("customerid"), _ci("country")],
                        primary_keys=["customerid"],
                        foreign_keys=[],
                    )
                ]
            }
        )
        context = build_schema_context(understanding, schema)
        assert "customer" not in context

    def test_join_path_renders_hop_columns(self):
        context = build_schema_context(self._understanding(), self._schema())
        assert "album.artistid = artist.artistid" in context
        assert "track.albumid = album.albumid" in context

    def test_no_context_tables_preserves_full_columns(self):
        understanding = self._understanding().model_copy(
            update={"context_tables": []}
        )
        context = build_schema_context(understanding, self._schema())
        assert "title" in context
        assert "[join keys only]" not in context


class TestGeneratorIntegration:
    """End-to-end through SQLGenerator with a mocked LLM."""

    def _multi_table_understanding(self) -> QuestionUnderstandingResult:
        return QuestionUnderstandingResult(
            question="Album titles",
            relevant_tables=[
                RelevantTable(table_name="artist", score=2, reason="artist"),
                RelevantTable(table_name="album", score=2, reason="album"),
            ],
            relevant_columns=[
                RelevantColumn(
                    table_name="artist", column_name="name",
                    data_type="character varying", score=1, reason="name",
                ),
            ],
            relationships=[
                RelationshipEdge(
                    from_table="album", from_column="artistid",
                    to_table="artist", to_column="artistid",
                )
            ],
            support_status=SchemaSupportStatus.SUPPORTED,
            reasoning_summary="albums",
        )

    def test_implicit_bad_join_fails_closed(self):
        generator, _llm = _generator(
            lambda _s, _u: _json_sql(
                "SELECT a.name, al.title FROM artist a, album al "
                "WHERE al.title = a.name"
            )
        )
        result = generator.generate(
            "Album titles", self._multi_table_understanding()
        )
        assert result.status == SQLGenerationStatus.VALIDATION_FAILED
        assert "InvalidRelationshipError" in (result.validation_error or "")

    def test_retryable_error_gets_actionable_feedback(self):
        """First attempt implicit-join violation, second attempt corrected."""
        responses = iter(
            [
                _json_sql(
                    "SELECT a.name, al.title FROM artist a, album al "
                    "WHERE al.title = a.name"
                ),
                _json_sql(
                    "SELECT a.name, al.title FROM artist a "
                    "JOIN album al ON al.artistid = a.artistid"
                ),
            ]
        )
        generator, llm = _generator(lambda _s, _u: next(responses))
        result = generator.generate(
            "Album titles", self._multi_table_understanding()
        )
        assert result.status == SQLGenerationStatus.SUCCESS
        assert result.attempts == 2
        assert result.correction_attempted is True
        # Correction prompt must carry the actionable validator feedback.
        correction_prompt = llm.calls[1][1]
        assert "InvalidRelationshipError" in correction_prompt
        assert "declared foreign key" in correction_prompt
