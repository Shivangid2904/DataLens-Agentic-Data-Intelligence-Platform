"""
backend/tests/test_sql_validator.py
DataLens Stage 5, Wave 3 — Unit & Security Tests for SQLValidator.
"""
from __future__ import annotations

import logging

import pytest

from backend.src.db.sql_validator import (
    DangerousFunctionError,
    DestructiveStatementError,
    MultipleStatementError,
    RowLockingError,
    SelectIntoError,
    SQLParseError,
    SQLValidator,
    SystemSchemaAccessError,
    UnknownTableError,
    UnsafeLimitError,
    UnsupportedSchemaError,
    compute_sql_hash,
)

CHINOOK_TABLES = {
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
}


@pytest.fixture
def validator() -> SQLValidator:
    return SQLValidator(known_tables=CHINOOK_TABLES, max_rows=1000)


class TestLegitimateQueries:
    def test_simple_select(self, validator: SQLValidator):
        sql = validator.validate("SELECT artistid, name FROM artist")
        assert "SELECT" in sql.upper()

    def test_select_with_where_order_limit(self, validator: SQLValidator):
        res = validator.validate_result(
            "SELECT name, unitprice FROM track WHERE unitprice > 0.99 ORDER BY name ASC LIMIT 25"
        )
        assert res.is_valid is True
        assert res.normalized_sql is not None
        assert res.sql_hash is not None

    def test_aggregations_and_group_by(self, validator: SQLValidator):
        sql = validator.validate(
            "SELECT genreid, COUNT(*) AS cnt, AVG(milliseconds) AS avg_ms "
            "FROM track GROUP BY genreid HAVING COUNT(*) > 10 ORDER BY cnt DESC"
        )
        assert "GROUP BY" in sql.upper()

    def test_multiple_joins(self, validator: SQLValidator):
        sql = validator.validate(
            "SELECT ar.name, al.title, t.name "
            "FROM artist ar "
            "JOIN album al ON ar.artistid = al.artistid "
            "JOIN track t ON al.albumid = t.albumid"
        )
        assert "JOIN" in sql.upper()

    def test_cte_and_nested_select(self, validator: SQLValidator):
        sql = validator.validate(
            "WITH top_artists AS (SELECT artistid, name FROM artist LIMIT 10) "
            "SELECT ta.name, sub.cnt FROM top_artists ta "
            "JOIN (SELECT artistid, COUNT(*) AS cnt FROM album GROUP BY artistid) sub "
            "ON ta.artistid = sub.artistid"
        )
        assert "WITH" in sql.upper()

    def test_public_schema_qualified_table(self, validator: SQLValidator):
        sql = validator.validate("SELECT name FROM public.artist")
        assert "artist" in sql.lower()

    def test_allowed_analytical_functions(self, validator: SQLValidator):
        sql = validator.validate(
            "SELECT LOWER(name), COALESCE(composer, 'Unknown'), "
            "ROUND(unitprice, 2), DATE_TRUNC('month', CURRENT_DATE) FROM track"
        )
        assert "LOWER" in sql.upper()

    def test_union_of_selects(self, validator: SQLValidator):
        sql = validator.validate(
            "SELECT name FROM artist UNION ALL SELECT title FROM album"
        )
        assert "UNION" in sql.upper()


class TestRejectedDestructiveAndUnsafeSQL:
    @pytest.mark.parametrize(
        "bad_sql",
        [
            "INSERT INTO artist (name) VALUES ('Evil')",
            "UPDATE artist SET name = 'Hacked' WHERE artistid = 1",
            "DELETE FROM artist WHERE artistid = 1",
            "DROP TABLE artist",
            "ALTER TABLE artist ADD COLUMN evil TEXT",
            "CREATE TABLE evil (id INT)",
            "TRUNCATE TABLE artist",
            "GRANT ALL ON artist TO PUBLIC",
            "REVOKE SELECT ON artist FROM datalens_reader",
            "COPY artist TO '/tmp/artists.csv'",
            "CALL some_proc()",
            "BEGIN",
            "COMMIT",
            "ROLLBACK",
            "SET statement_timeout = 0",
        ],
    )
    def test_destructive_statements_rejected(self, validator: SQLValidator, bad_sql: str):
        with pytest.raises((DestructiveStatementError, SQLParseError)):
            validator.validate(bad_sql)

    def test_multiple_statements_rejected(self, validator: SQLValidator):
        with pytest.raises(MultipleStatementError):
            validator.validate("SELECT * FROM artist; DROP TABLE artist")

    def test_data_modifying_cte_rejected(self, validator: SQLValidator):
        with pytest.raises(DestructiveStatementError):
            validator.validate(
                "WITH deleted AS (DELETE FROM artist RETURNING *) SELECT * FROM deleted"
            )

    def test_select_into_rejected(self, validator: SQLValidator):
        with pytest.raises(SelectIntoError):
            validator.validate("SELECT * INTO evil_table FROM artist")

    @pytest.mark.parametrize(
        "lock_sql",
        [
            "SELECT * FROM artist FOR UPDATE",
            "SELECT * FROM artist FOR SHARE",
            "SELECT * FROM artist FOR NO KEY UPDATE",
        ],
    )
    def test_row_locking_rejected(self, validator: SQLValidator, lock_sql: str):
        with pytest.raises(RowLockingError):
            validator.validate(lock_sql)

    @pytest.mark.parametrize("empty_sql", ["", "   ", "\n\t"])
    def test_empty_sql_rejected(self, validator: SQLValidator, empty_sql: str):
        with pytest.raises(SQLParseError):
            validator.validate(empty_sql)


class TestFunctionAndSchemaSecurity:
    @pytest.mark.parametrize(
        "fn_sql",
        [
            "SELECT pg_sleep(10)",
            "SELECT pg_read_file('/etc/passwd')",
            "SELECT pg_ls_dir('.')",
            "SELECT dblink('host=evil', 'SELECT 1')",
            "SELECT pg_terminate_backend(123)",
            "SELECT set_config('statement_timeout', '0', false)",
            "SELECT pg_catalog.pg_sleep(1)",
            "SELECT public.custom_fn(name) FROM artist",
            "SELECT completely_unknown_udf(name) FROM artist",
        ],
    )
    def test_dangerous_and_unknown_functions_rejected(
        self, validator: SQLValidator, fn_sql: str
    ):
        with pytest.raises(DangerousFunctionError):
            validator.validate(fn_sql)

    @pytest.mark.parametrize(
        "sys_sql",
        [
            "SELECT * FROM pg_catalog.pg_tables",
            "SELECT * FROM information_schema.tables",
            "SELECT * FROM pg_toast.pg_toast_123",
        ],
    )
    def test_system_schemas_rejected(self, validator: SQLValidator, sys_sql: str):
        with pytest.raises(SystemSchemaAccessError):
            validator.validate(sys_sql)

    def test_non_public_schema_rejected(self, validator: SQLValidator):
        with pytest.raises(UnsupportedSchemaError):
            validator.validate("SELECT * FROM analytics.artist")

    def test_unknown_table_rejected(self, validator: SQLValidator):
        with pytest.raises(UnknownTableError):
            validator.validate("SELECT * FROM secret_users")

    def test_cte_alias_does_not_leak_to_sibling_branch(self, validator: SQLValidator):
        # 'ghost' is a CTE in the first UNION branch, NOT in the second branch.
        with pytest.raises(UnknownTableError):
            validator.validate(
                "(WITH ghost AS (SELECT artistid FROM artist) SELECT artistid FROM ghost) "
                "UNION ALL "
                "SELECT artistid FROM ghost"
            )


class TestLimitAndPrivacy:
    @pytest.mark.parametrize(
        "bad_limit",
        [
            "SELECT * FROM artist LIMIT ALL",
            "SELECT * FROM artist LIMIT NULL",
            "SELECT * FROM artist LIMIT $1",
            "SELECT * FROM artist LIMIT :n",
            "SELECT * FROM artist LIMIT 10 + 5",
            "SELECT * FROM artist LIMIT -1",
            "SELECT * FROM artist FETCH FIRST 5 ROWS ONLY",
        ],
    )
    def test_unsafe_limit_rejected(self, validator: SQLValidator, bad_limit: str):
        with pytest.raises((UnsafeLimitError, SQLParseError)):
            validator.validate(bad_limit)

    def test_comment_logs_structural_warning_without_literals(
        self, validator: SQLValidator, caplog
    ):
        with caplog.at_level(logging.WARNING):
            res = validator.validate_result(
                "SELECT name FROM artist WHERE name = 'SensitiveSecretLiteral' -- comment"
            )
        assert res.is_valid is True
        assert res.has_comments is True
        assert "SensitiveSecretLiteral" not in caplog.text

    def test_sql_hash_redacts_literals(self, validator: SQLValidator):
        ast1, _ = validator.validate_ast("SELECT name FROM artist WHERE artistid = 1")
        ast2, _ = validator.validate_ast("SELECT name FROM artist WHERE artistid = 999")
        assert compute_sql_hash(ast1) == compute_sql_hash(ast2)
