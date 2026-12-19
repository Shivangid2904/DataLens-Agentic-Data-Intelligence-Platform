"""
backend/src/db
DataLens Stage 5 — PostgreSQL connection layer and schema introspection.

Public API:
  config      — PostgresConfig
  engine      — get_admin_engine, get_reader_engine, dispose_engines, probe_admin_connection
  introspector — SchemaIntrospector, DatabaseSchema, TableSchema, ColumnInfo, ForeignKey
"""

from backend.src.db.config import PostgresConfig
from backend.src.db.engine import (
    dispose_engines,
    get_admin_engine,
    get_admin_session,
    get_reader_engine,
    probe_admin_connection,
)
from backend.src.db.introspector import (
    ColumnInfo,
    DatabaseSchema,
    ForeignKey,
    SchemaIntrospector,
    TableSchema,
)
from backend.src.db.sql_executor import (
    DatabaseConnectionError,
    DatabaseQueryError,
    QueryResult,
    QueryTimeoutError,
    execute_query,
)
from backend.src.db.sql_validator import (
    ALLOWED_FUNCTIONS,
    DANGEROUS_FUNCTIONS,
    DangerousFunctionError,
    DestructiveStatementError,
    AmbiguousColumnError,
    InvalidRelationshipError,
    MultipleStatementError,
    RowLockingError,
    SelectIntoError,
    SQLParseError,
    UnknownColumnError,
    SQLValidationError,
    SQLValidator,
    SystemSchemaAccessError,
    UnknownTableError,
    UnsafeLimitError,
    UnsupportedSchemaError,
    ValidationResult,
)

__all__ = [
    "PostgresConfig",
    "get_admin_engine",
    "get_reader_engine",
    "get_admin_session",
    "dispose_engines",
    "probe_admin_connection",
    "SchemaIntrospector",
    "DatabaseSchema",
    "TableSchema",
    "ColumnInfo",
    "ForeignKey",
    "SQLValidator",
    "ValidationResult",
    "ALLOWED_FUNCTIONS",
    "DANGEROUS_FUNCTIONS",
    "SQLValidationError",
    "SQLParseError",
    "MultipleStatementError",
    "UnknownColumnError",
    "AmbiguousColumnError",
    "InvalidRelationshipError",
    "DestructiveStatementError",
    "SelectIntoError",
    "RowLockingError",
    "SystemSchemaAccessError",
    "UnsupportedSchemaError",
    "UnknownTableError",
    "DangerousFunctionError",
    "UnsafeLimitError",
    "QueryResult",
    "QueryTimeoutError",
    "DatabaseConnectionError",
    "DatabaseQueryError",
    "execute_query",
]
