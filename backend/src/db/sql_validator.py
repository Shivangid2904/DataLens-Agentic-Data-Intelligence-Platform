"""
backend/src/db/sql_validator.py
DataLens Stage 5 — SQLGlot AST Validator (Wave 3)

Validates user/LLM-generated SQL using SQLGlot's PostgreSQL parser and lexical
scope analyzer before any database interaction.

Security model:
  - Single statement only; root must be a SELECT (including WITH ... SELECT or
    set operations over SELECTs).
  - Full AST walk rejects nested DML/DDL/DCL/TCL commands (including
    data-modifying CTEs), SELECT INTO, row-locking clauses, and FETCH.
  - Conservative function allowlist (ALLOWED_FUNCTIONS) + explicit
    DANGEROUS_FUNCTIONS denylist + unconditional rejection of schema-qualified
    function calls.
  - Scope-aware CTE resolution via sqlglot.optimizer.scope.build_scope so a CTE
    alias in one branch cannot mask an unknown physical table in another.
  - Strict schema policy: only `public` (or unqualified physical tables in
    known_tables) is permitted; system schemas and arbitrary non-public schemas
    are explicitly rejected.
  - Strict LIMIT validation: rejects LIMIT ALL, LIMIT NULL, parameterized
    LIMIT, and expression LIMITs.
  - Privacy-preserving SQL fingerprinting: AST-redacted SHA-256 hash with all
    literal values replaced by `?`.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Iterable, Optional

import sqlglot
from pydantic import BaseModel
from sqlglot import ErrorLevel, exp
from sqlglot.optimizer.scope import build_scope

logger = logging.getLogger(__name__)


# ── Custom Exception Hierarchy ─────────────────────────────────────────────────


class SQLValidationError(Exception):
    """Base class for all SQL validation failures."""


class SQLParseError(SQLValidationError):
    """Raised on empty, whitespace-only, or syntactically invalid SQL."""


class MultipleStatementError(SQLValidationError):
    """Raised when more than one SQL statement is submitted."""


class DestructiveStatementError(SQLValidationError):
    """Raised on non-SELECT statements or data-modifying CTEs/subqueries."""


class SelectIntoError(SQLValidationError):
    """Raised on SELECT ... INTO constructs."""


class RowLockingError(SQLValidationError):
    """Raised on FOR UPDATE / FOR SHARE / FOR NO KEY UPDATE / FOR KEY SHARE."""


class SystemSchemaAccessError(SQLValidationError):
    """Raised on explicit access to pg_catalog, information_schema, pg_toast, pg_temp."""


class UnsupportedSchemaError(SQLValidationError):
    """Raised on any non-public schema qualifier."""


class UnknownTableError(SQLValidationError):
    """Raised when a physical table is not in the introspected allowlist."""


class DangerousFunctionError(SQLValidationError):
    """Raised on dangerous, schema-qualified, or non-allowlisted function calls."""


class UnsafeLimitError(SQLValidationError):
    """Raised on LIMIT ALL, LIMIT NULL, parameterized/expression LIMIT, or FETCH."""


# ── Validation Result Model ────────────────────────────────────────────────────


class ValidationResult(BaseModel):
    """Structured outcome returned by SQLValidator.validate_result()."""

    is_valid: bool
    normalized_sql: Optional[str] = None
    rejection_reason: Optional[str] = None
    error_type: Optional[str] = None
    sql_hash: Optional[str] = None
    has_comments: bool = False


# ── Security Policies ──────────────────────────────────────────────────────────

SYSTEM_SCHEMAS: frozenset[str] = frozenset(
    {"pg_catalog", "information_schema", "pg_toast", "pg_temp"}
)

DANGEROUS_FUNCTIONS: frozenset[str] = frozenset(
    {
        "pg_sleep",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "pg_export_snapshot",
        "pg_advisory_lock",
        "pg_advisory_lock_shared",
        "pg_advisory_unlock",
        "pg_advisory_unlock_all",
        "pg_advisory_xact_lock",
        "pg_advisory_xact_lock_shared",
        "pg_try_advisory_lock",
        "pg_try_advisory_lock_shared",
        "pg_try_advisory_xact_lock",
        "pg_try_advisory_xact_lock_shared",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "dblink_disconnect",
        "lo_import",
        "lo_export",
        "lo_create",
        "lo_unlink",
        "lo_open",
        "lo_read",
        "lo_write",
        "copy_to",
        "query_to_xml",
        "inet_client_addr",
        "inet_server_addr",
        "current_setting",
        "set_config",
        "setval",
        "currval",
        "nextval",
        "txid_current",
    }
)

ALLOWED_FUNCTIONS: frozenset[str] = frozenset(
    {
        # Aggregates
        "count",
        "sum",
        "avg",
        "min",
        "max",
        "string_agg",
        "array_agg",
        # String functions
        "lower",
        "upper",
        "trim",
        "ltrim",
        "rtrim",
        "btrim",
        "length",
        "char_length",
        "character_length",
        "substring",
        "substr",
        "concat",
        "concat_ws",
        "replace",
        "left",
        "right",
        "split_part",
        "position",
        # Math functions
        "round",
        "abs",
        "ceil",
        "ceiling",
        "floor",
        "mod",
        "power",
        "sqrt",
        "trunc",
        "sign",
        # Null / Conditional
        "coalesce",
        "nullif",
        "greatest",
        "least",
        # Date / Time
        "date_trunc",
        "timestamp_trunc",
        "date_part",
        "extract",
        "to_char",
        "to_date",
        "to_timestamp",
        "current_date",
        "current_timestamp",
        "now",
        "age",
        # Type conversion
        "cast",
        # JSON read-only
        "json_extract_path",
        "json_extract_path_text",
        "jsonb_extract_path",
        "jsonb_extract_path_text",
        "json_array_length",
        "jsonb_array_length",
    }
)

_FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    t
    for t in (
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Drop", None),
        getattr(exp, "Alter", None),
        getattr(exp, "Create", None),
        getattr(exp, "Grant", None),
        getattr(exp, "Revoke", None),
        getattr(exp, "Command", None),
        getattr(exp, "Copy", None),
        getattr(exp, "Transaction", None),
        getattr(exp, "Commit", None),
        getattr(exp, "Rollback", None),
        getattr(exp, "Merge", None),
        getattr(exp, "TruncateTable", None),
        getattr(exp, "Set", None),
    )
    if t is not None
)

_COMMENT_RE = re.compile(r"(--|/\*)")


# ── Privacy-Preserving SQL Fingerprinting ──────────────────────────────────────


def redact_sql_literals(ast: exp.Expression) -> str:
    """
    Return a deterministic PostgreSQL SQL string with all literal values replaced
    by `?` placeholders so sensitive literals are never hashed or logged.
    """
    cloned = ast.copy()
    for literal in list(cloned.find_all(exp.Literal)):
        literal.replace(exp.Placeholder())
    return cloned.sql(dialect="postgres")


def compute_sql_hash(ast: exp.Expression) -> str:
    """Compute a SHA-256 digest of the AST-redacted SQL."""
    redacted = redact_sql_literals(ast)
    return hashlib.sha256(redacted.encode("utf-8")).hexdigest()


# ── Validator ──────────────────────────────────────────────────────────────────


class SQLValidator:
    """
    AST-based PostgreSQL validator for read-only analytical SELECT queries.
    """

    def __init__(
        self,
        known_tables: Iterable[str],
        *,
        max_rows: int = 1000,
        strict_mode: bool = False,
    ) -> None:
        self.known_tables: frozenset[str] = frozenset(
            t.strip().lower() for t in known_tables if t and t.strip()
        )
        self.max_rows = max_rows
        self.strict_mode = strict_mode

    def validate_ast(self, sql: str) -> tuple[exp.Expression, bool]:
        """
        Parse and validate SQL, returning `(normalized_ast, has_comments)`.
        Raises a specific `SQLValidationError` subclass on any violation.
        """
        if not isinstance(sql, str) or not sql.strip():
            raise SQLParseError("SQL query must not be empty.")

        has_comments = bool(_COMMENT_RE.search(sql))
        if has_comments:
            # Structural warning only — never log raw SQL or literal values.
            logger.warning("SQL submission contains comment syntax (-- or /*).")

        try:
            statements = sqlglot.parse(
                sql, dialect="postgres", error_level=ErrorLevel.RAISE
            )
        except Exception as exc:
            raise SQLParseError(f"Invalid PostgreSQL syntax: {exc}") from exc

        non_null = [stmt for stmt in statements if stmt is not None]
        if not non_null:
            raise SQLParseError("SQL query produced no executable statement.")
        if len(non_null) > 1:
            raise MultipleStatementError(
                f"Multiple SQL statements are not allowed (found {len(non_null)})."
            )

        ast = non_null[0]

        # Root must be SELECT or a set operation (UNION/INTERSECT/EXCEPT) over SELECTs
        if not isinstance(ast, (exp.Select, exp.SetOperation)):
            raise DestructiveStatementError(
                f"Only SELECT statements are permitted; got {type(ast).__name__}."
            )

        # Full AST walk for forbidden constructs
        self._check_forbidden_nodes(ast)
        self._check_functions(ast)
        self._check_limits(ast)
        self._check_scopes_and_tables(ast)

        return ast, has_comments

    def validate(self, sql: str) -> str:
        """
        Validate SQL and return the normalized PostgreSQL string.
        Raises `SQLValidationError` on failure.
        """
        ast, _ = self.validate_ast(sql)
        return ast.sql(dialect="postgres")

    def validate_result(self, sql: str) -> ValidationResult:
        """
        Validate SQL and return a structured `ValidationResult` without raising.
        """
        try:
            ast, has_comments = self.validate_ast(sql)
            return ValidationResult(
                is_valid=True,
                normalized_sql=ast.sql(dialect="postgres"),
                sql_hash=compute_sql_hash(ast),
                has_comments=has_comments,
            )
        except SQLValidationError as exc:
            return ValidationResult(
                is_valid=False,
                rejection_reason=str(exc),
                error_type=type(exc).__name__,
                has_comments=bool(_COMMENT_RE.search(sql)) if isinstance(sql, str) else False,
            )

    # ── Internal AST Checks ────────────────────────────────────────────────────

    def _check_forbidden_nodes(self, ast: exp.Expression) -> None:
        for node in ast.walk():
            if _FORBIDDEN_NODE_TYPES and isinstance(node, _FORBIDDEN_NODE_TYPES):
                raise DestructiveStatementError(
                    f"Forbidden SQL construct detected: {type(node).__name__}."
                )
            if isinstance(node, exp.Into):
                raise SelectIntoError("SELECT ... INTO is not permitted.")
            if isinstance(node, exp.Lock):
                raise RowLockingError("Row-locking clauses (FOR UPDATE/SHARE) are not permitted.")
            if isinstance(node, exp.Fetch):
                raise UnsafeLimitError(
                    "FETCH FIRST/NEXT clauses are not supported; use an integer LIMIT."
                )
            if isinstance(node, exp.Select):
                if node.args.get("into") is not None:
                    raise SelectIntoError("SELECT ... INTO is not permitted.")
                if node.args.get("locks"):
                    raise RowLockingError(
                        "Row-locking clauses (FOR UPDATE/SHARE) are not permitted."
                    )
                if node.args.get("fetch") is not None or isinstance(
                    node.args.get("limit"), exp.Fetch
                ):
                    raise UnsafeLimitError(
                        "FETCH FIRST/NEXT clauses are not supported; use an integer LIMIT."
                    )
            if isinstance(node, exp.SetOperation):
                # Ensure all branches of UNION/INTERSECT/EXCEPT are valid SELECT/SetOperation/Subquery
                for side in (node.this, node.expression):
                    if side is not None and not isinstance(
                        side, (exp.Select, exp.SetOperation, exp.Subquery)
                    ):
                        raise DestructiveStatementError(
                            f"Set operation branch must be SELECT; got {type(side).__name__}."
                        )

    def _check_functions(self, ast: exp.Expression) -> None:
        for func in ast.find_all(exp.Func):
            # Reject schema-qualified functions (e.g., pg_catalog.pg_sleep(1) or public.fn())
            func_db = getattr(func, "db", None)
            if func_db or isinstance(func.parent, exp.Dot):
                raise DangerousFunctionError(
                    "Schema-qualified function calls are not permitted."
                )

            if isinstance(func, exp.Anonymous):
                fn_name = (func.name or "").strip().lower()
            else:
                fn_name = (func.sql_name() or "").strip().lower()

            if not fn_name:
                raise DangerousFunctionError("Unnamed or malformed function call is not permitted.")

            if "." in fn_name:
                raise DangerousFunctionError(
                    "Schema-qualified function calls are not permitted."
                )

            if fn_name in DANGEROUS_FUNCTIONS or fn_name.startswith(("pg_", "lo_", "dblink")):
                raise DangerousFunctionError(
                    f"Function '{fn_name}' is explicitly prohibited."
                )

            if fn_name not in ALLOWED_FUNCTIONS:
                raise DangerousFunctionError(
                    f"Function '{fn_name}' is not in the allowed analytical function list."
                )

    def _check_limits(self, ast: exp.Expression) -> None:
        for limit_node in ast.find_all(exp.Limit):
            expr = limit_node.expression
            if expr is None:
                raise UnsafeLimitError("LIMIT clause must specify an integer literal.")
            # Reject LIMIT ALL / LIMIT NULL / placeholders / expressions / negative numbers
            if not isinstance(expr, exp.Literal) or expr.is_string or not expr.is_int:
                raise UnsafeLimitError(
                    "LIMIT must be a non-negative integer literal (no ALL, NULL, parameters, or expressions)."
                )
            try:
                val = int(expr.this)
            except (TypeError, ValueError) as exc:
                raise UnsafeLimitError("LIMIT must be a valid integer literal.") from exc
            if val < 0:
                raise UnsafeLimitError("LIMIT must be non-negative.")

    def _check_scopes_and_tables(self, ast: exp.Expression) -> None:
        root_scope = build_scope(ast)
        if root_scope is None:
            raise SQLParseError("Unable to analyze query scopes.")

        scope_by_expr = {id(s.expression): s for s in root_scope.traverse()}

        for table in ast.find_all(exp.Table):
            visible_ctes: set[str] = set()
            parent = table.parent
            while parent is not None:
                if id(parent) in scope_by_expr:
                    visible_ctes = {
                        k.lower() for k in scope_by_expr[id(parent)].cte_sources.keys()
                    }
                    break
                parent = parent.parent
            self._validate_table_node(table, visible_ctes)

    def _validate_table_node(self, table: exp.Table, visible_ctes: set[str]) -> None:
        schema_name = (table.db or "").strip().lower()
        catalog_name = (table.catalog or "").strip().lower()
        table_name = (table.name or "").strip().lower()

        if catalog_name:
            raise UnsupportedSchemaError(
                f"Cross-database catalog reference '{catalog_name}' is not permitted."
            )

        if schema_name:
            if schema_name in SYSTEM_SCHEMAS or schema_name.startswith("pg_temp"):
                raise SystemSchemaAccessError(
                    f"Access to system schema '{schema_name}' is prohibited."
                )
            if schema_name != "public":
                raise UnsupportedSchemaError(
                    f"Schema '{schema_name}' is not permitted; only 'public' is allowed."
                )
            # Explicit public.<table> must exist in known_tables (never a CTE)
            if table_name not in self.known_tables:
                raise UnknownTableError(
                    f"Table 'public.{table_name}' does not exist in the allowed schema."
                )
            return

        # Unqualified table reference: either an in-scope CTE or a known public table
        if table_name in visible_ctes:
            return
        if table_name not in self.known_tables:
            raise UnknownTableError(
                f"Table '{table_name}' is not a known table or in-scope CTE."
            )
