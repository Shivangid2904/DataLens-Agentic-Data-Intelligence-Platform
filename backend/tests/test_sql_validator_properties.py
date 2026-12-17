"""
backend/tests/test_sql_validator_properties.py
DataLens Stage 5, Wave 3 — Hypothesis Property-Based Tests for SQLValidator.
"""
from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from backend.src.db.sql_validator import (
    DestructiveStatementError,
    MultipleStatementError,
    SQLValidationError,
    SQLValidator,
)

CHINOOK_TABLES = (
    "artist",
    "album",
    "track",
    "genre",
    "mediatype",
    "playlist",
    "playlisttrack",
    "employee",
    "customer",
    "invoice",
    "invoiceline",
)

_VALIDATOR = SQLValidator(known_tables=CHINOOK_TABLES, max_rows=1000)


@settings(max_examples=100)
@given(
    table=st.sampled_from(CHINOOK_TABLES),
    limit=st.integers(min_value=0, max_value=5000),
)
def test_property_valid_select_accepted(table: str, limit: int):
    sql = f"SELECT * FROM {table} LIMIT {limit}"
    res = _VALIDATOR.validate_result(sql)
    assert res.is_valid is True
    assert res.normalized_sql is not None
    assert res.sql_hash is not None


@settings(max_examples=100)
@given(
    verb=st.sampled_from(["DELETE FROM", "DROP TABLE", "TRUNCATE TABLE"]),
    table=st.sampled_from(CHINOOK_TABLES),
)
def test_property_destructive_statements_always_rejected(verb: str, table: str):
    sql = f"{verb} {table}"
    try:
        _VALIDATOR.validate(sql)
        raise AssertionError(f"Expected rejection for: {sql}")
    except DestructiveStatementError:
        pass


@settings(max_examples=100)
@given(
    t1=st.sampled_from(CHINOOK_TABLES),
    t2=st.sampled_from(CHINOOK_TABLES),
)
def test_property_multi_statement_always_rejected(t1: str, t2: str):
    sql = f"SELECT * FROM {t1}; SELECT * FROM {t2}"
    try:
        _VALIDATOR.validate(sql)
        raise AssertionError(f"Expected MultipleStatementError for: {sql}")
    except MultipleStatementError:
        pass


@settings(max_examples=100)
@given(
    table=st.sampled_from(CHINOOK_TABLES),
    bad_table=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=5, max_size=15
    ).filter(lambda s: s not in CHINOOK_TABLES),
)
def test_property_unknown_tables_always_rejected(table: str, bad_table: str):
    sql = f"SELECT * FROM {bad_table}"
    try:
        _VALIDATOR.validate(sql)
        raise AssertionError(f"Expected rejection for unknown table: {bad_table}")
    except SQLValidationError:
        pass
