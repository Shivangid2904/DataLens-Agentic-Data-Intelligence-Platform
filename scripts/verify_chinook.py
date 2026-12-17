"""
scripts/verify_chinook.py
DataLens Stage 5 — Chinook database verification

Checks:
  1. All 11 Chinook tables exist in the public schema.
  2. Row counts match expected values.
  3. All foreign-key constraints are present.
  4. Reader role can SELECT from each table.
  5. Reader role write restrictions — all five of the following are denied:
       INSERT, UPDATE, DELETE, CREATE TABLE, TRUNCATE

EXIT CODES
  0 — all checks pass
  1 — one or more checks failed

USAGE
  python scripts/verify_chinook.py \\
      --pg-dsn "postgresql://datalens_user:change_me@localhost:5432/datalens" \\
      --reader-dsn "postgresql://datalens_reader:reader_pass@localhost:5432/datalens"

  DSNs can also be supplied via environment variables:
      POSTGRES_*          → admin DSN
      POSTGRES_READER_*   → reader DSN
"""

from __future__ import annotations

import argparse
import os
import sys

try:
    import psycopg2
except ImportError:
    sys.exit("psycopg2-binary is required: pip install psycopg2-binary")

# ── Expected state ─────────────────────────────────────────────────────────────
EXPECTED_COUNTS: dict[str, int] = {
    "artist":       275,
    "album":        347,
    "track":        3503,
    "genre":        25,
    "mediatype":    5,
    "playlist":     18,
    "playlisttrack": 8715,
    "employee":     8,
    "customer":     59,
    "invoice":      412,
    "invoiceline":  2240,
}

# (source_table, source_column, target_table, target_column)
EXPECTED_FKS: list[tuple[str, str, str, str]] = [
    ("album",        "artistid",    "artist",    "artistid"),
    ("track",        "albumid",     "album",     "albumid"),
    ("track",        "mediatypeid", "mediatype", "mediatypeid"),
    ("track",        "genreid",     "genre",     "genreid"),
    ("playlisttrack","playlistid",  "playlist",  "playlistid"),
    ("playlisttrack","trackid",     "track",     "trackid"),
    ("employee",     "reportsto",   "employee",  "employeeid"),
    ("customer",     "supportrepid","employee",  "employeeid"),
    ("invoice",      "customerid",  "customer",  "customerid"),
    ("invoiceline",  "invoiceid",   "invoice",   "invoiceid"),
    ("invoiceline",  "trackid",     "track",     "trackid"),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _connect(dsn: str) -> "psycopg2.connection":
    try:
        conn = psycopg2.connect(dsn)
        conn.autocommit = True
        return conn
    except Exception as exc:
        sys.exit(f"Cannot connect to database: {exc}")


def _dsn_from_env(prefix: str = "") -> str | None:
    host = os.getenv(f"{prefix}POSTGRES_HOST", "localhost")
    port = os.getenv(f"{prefix}POSTGRES_PORT", "5432")
    db   = os.getenv(f"{prefix}POSTGRES_DB")
    user = os.getenv(f"{prefix}POSTGRES_USER")
    pw   = os.getenv(f"{prefix}POSTGRES_PASSWORD")
    if db and user and pw:
        return f"postgresql://{user}:{pw}@{host}:{port}/{db}"
    return None


def _safe_dsn_label(dsn: str) -> str:
    """Return DSN with credentials masked for display."""
    try:
        # Keep only host/port/dbname
        return dsn.split("@")[-1]
    except Exception:
        return "<dsn>"


# ── Check functions ───────────────────────────────────────────────────────────

def check_tables(conn: "psycopg2.connection") -> list[str]:
    """Verify all 11 tables exist. Returns list of missing tables."""
    cur = conn.cursor()
    cur.execute(
        """
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = 'public'
          AND table_name = ANY(%s)
        """,
        (list(EXPECTED_COUNTS.keys()),),
    )
    found = {row[0] for row in cur.fetchall()}
    missing = [t for t in EXPECTED_COUNTS if t not in found]
    cur.close()
    return missing


def check_row_counts(conn: "psycopg2.connection") -> list[tuple[str, int, int]]:
    """Check row counts. Returns list of (table, expected, actual) for mismatches."""
    mismatches = []
    cur = conn.cursor()
    for table, expected in EXPECTED_COUNTS.items():
        try:
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            actual = cur.fetchone()[0]
            if actual != expected:
                mismatches.append((table, expected, actual))
        except Exception as exc:
            mismatches.append((table, expected, f"ERROR: {exc}"))
    cur.close()
    return mismatches


def check_foreign_keys(conn: "psycopg2.connection") -> list[tuple[str, str, str, str]]:
    """
    Verify FK constraints exist. Returns list of missing
    (source_table, source_col, target_table, target_col) tuples.
    """
    cur = conn.cursor()
    cur.execute(
        """
        SELECT
            kcu.table_name   AS src_table,
            kcu.column_name  AS src_col,
            ccu.table_name   AS tgt_table,
            ccu.column_name  AS tgt_col
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema    = kcu.table_schema
        JOIN information_schema.constraint_column_usage ccu
          ON tc.constraint_name = ccu.constraint_name
         AND tc.table_schema    = ccu.table_schema
        WHERE tc.constraint_type = 'FOREIGN KEY'
          AND tc.table_schema    = 'public'
        """
    )
    found_fks = {
        (row[0], row[1], row[2], row[3])
        for row in cur.fetchall()
    }
    cur.close()

    missing = []
    for fk in EXPECTED_FKS:
        if fk not in found_fks:
            missing.append(fk)
    return missing


def check_reader_select(
    reader_conn: "psycopg2.connection",
) -> list[str]:
    """Verify reader can SELECT from each table. Returns list of failing tables."""
    cur = reader_conn.cursor()
    failures = []
    for table in EXPECTED_COUNTS:
        try:
            cur.execute(f"SELECT 1 FROM {table} LIMIT 1")
            cur.fetchone()
        except Exception as exc:
            failures.append(f"{table}: {exc}")
    cur.close()
    return failures


def check_reader_write_restrictions(reader_conn: "psycopg2.connection") -> list[str]:
    """
    Verify the reader role cannot perform any of:
      INSERT, UPDATE, DELETE, CREATE TABLE, TRUNCATE

    Each attempt runs in its own explicit transaction that is always rolled
    back, regardless of whether the operation succeeds or fails.  This
    guarantees no changes survive even if a permission grant is misconfigured.

    Returns a list of operation names that were NOT correctly denied (failures).
    An empty list means all restrictions are properly enforced.
    """
    failures: list[str] = []

    # Each entry: (label, sql_to_attempt)
    # All target the artist table which exists and has data.
    # CREATE TABLE uses a name unlikely to exist; the transaction rollback
    # ensures it is removed even if creation somehow succeeds.
    checks = [
        ("INSERT",       "INSERT INTO artist (name) VALUES ('__verify_insert__')"),
        ("UPDATE",       "UPDATE artist SET name = '__verify_update__' WHERE artistid = 1"),
        ("DELETE",       "DELETE FROM artist WHERE artistid = 1"),
        ("CREATE TABLE", "CREATE TABLE __verify_create__ (id SERIAL PRIMARY KEY)"),
        ("TRUNCATE",     "TRUNCATE TABLE artist RESTRICT"),
    ]

    for label, sql in checks:
        # autocommit must be off so we control the transaction boundary
        reader_conn.autocommit = False
        cur = reader_conn.cursor()
        denied = False
        try:
            cur.execute(sql)
            # If we reach here the operation succeeded — that is a failure
            denied = False
        except psycopg2.errors.InsufficientPrivilege:
            denied = True
        except psycopg2.Error:
            # Any other PostgreSQL error (e.g. read-only transaction) also
            # indicates the write was blocked
            denied = True
        except Exception:
            denied = True
        finally:
            # Always roll back so no test artefact persists
            try:
                reader_conn.rollback()
            except Exception:
                pass
            cur.close()

        if not denied:
            failures.append(label)

    # Restore autocommit for subsequent SELECT checks
    reader_conn.autocommit = True
    return failures


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify the Chinook dataset in the DataLens PostgreSQL instance.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--pg-dsn",
        default=None,
        help="Admin PostgreSQL DSN. Falls back to POSTGRES_* env vars.",
    )
    parser.add_argument(
        "--reader-dsn",
        default=None,
        help="Reader DSN for permission checks. Falls back to POSTGRES_READER_* env vars.",
    )
    args = parser.parse_args()

    admin_dsn = args.pg_dsn or _dsn_from_env() or sys.exit(
        "--pg-dsn required (or set POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD)"
    )

    # Reader DSN — build from POSTGRES_READER_* if not provided
    reader_dsn = args.reader_dsn
    if reader_dsn is None:
        host = os.getenv("POSTGRES_HOST", "localhost")
        port = os.getenv("POSTGRES_PORT", "5432")
        db   = os.getenv("POSTGRES_DB")
        user = os.getenv("POSTGRES_READER_USER", "datalens_reader")
        pw   = os.getenv("POSTGRES_READER_PASSWORD")
        if db and pw:
            reader_dsn = f"postgresql://{user}:{pw}@{host}:{port}/{db}"

    admin_conn  = _connect(admin_dsn)
    reader_conn = _connect(reader_dsn) if reader_dsn else None

    failures: list[str] = []

    print("\n── Chinook Verification ──────────────────────────────────")

    # 1. Table existence
    print("\n[1] Table existence")
    missing_tables = check_tables(admin_conn)
    if missing_tables:
        for t in missing_tables:
            print(f"    ✗ Missing table: {t}")
        failures.append(f"Missing tables: {missing_tables}")
    else:
        print(f"    ✓ All 11 tables present")

    # 2. Row counts
    print("\n[2] Row counts")
    print(f"    {'Table':<20} {'Expected':>10} {'Actual':>10} {'Status':>7}")
    print(f"    {'─'*20} {'─'*10} {'─'*10} {'─'*7}")
    mismatches = check_row_counts(admin_conn)
    mismatch_tables = {m[0] for m in mismatches}
    for table, expected in EXPECTED_COUNTS.items():
        if table in mismatch_tables:
            m = next(x for x in mismatches if x[0] == table)
            print(f"    {table:<20} {expected:>10} {str(m[2]):>10}       ✗")
        else:
            # Only print actual count on success (need a quick query)
            cur = admin_conn.cursor()
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            actual = cur.fetchone()[0]
            cur.close()
            print(f"    {table:<20} {expected:>10} {actual:>10}       ✓")
    if mismatches:
        failures.append(f"Row count mismatches: {[(m[0], m[1], m[2]) for m in mismatches]}")

    # 3. Foreign keys
    print("\n[3] Foreign key constraints")
    missing_fks = check_foreign_keys(admin_conn)
    if missing_fks:
        for fk in missing_fks:
            print(f"    ✗ Missing FK: {fk[0]}.{fk[1]} → {fk[2]}.{fk[3]}")
        failures.append(f"Missing FKs: {missing_fks}")
    else:
        print(f"    ✓ All {len(EXPECTED_FKS)} FK constraints present")

    # 4. Reader SELECT
    if reader_conn:
        print("\n[4] Reader SELECT access")
        select_failures = check_reader_select(reader_conn)
        if select_failures:
            for f in select_failures:
                print(f"    ✗ {f}")
            failures.append(f"Reader SELECT failures: {select_failures}")
        else:
            print(f"    ✓ Reader can SELECT from all 11 tables")

        # 5. Reader write restrictions (INSERT / UPDATE / DELETE / CREATE TABLE / TRUNCATE)
        print("\n[5] Reader write restrictions")
        write_failures = check_reader_write_restrictions(reader_conn)
        all_ops = ["INSERT", "UPDATE", "DELETE", "CREATE TABLE", "TRUNCATE"]
        for op in all_ops:
            if op in write_failures:
                print(f"    \u2717 {op} was NOT denied — permissions misconfigured")
            else:
                print(f"    \u2713 {op} correctly denied")
        if write_failures:
            failures.append(f"Reader write restrictions not enforced: {write_failures}")
    else:
        print("\n[4-5] Skipped — no reader DSN provided (--reader-dsn or POSTGRES_READER_PASSWORD)")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n── Summary ───────────────────────────────────────────────")
    if failures:
        print(f"  FAILED — {len(failures)} issue(s):")
        for f in failures:
            print(f"    • {f}")
        admin_conn.close()
        if reader_conn:
            reader_conn.close()
        sys.exit(1)
    else:
        print("  PASSED — all checks OK ✓")
        admin_conn.close()
        if reader_conn:
            reader_conn.close()
        sys.exit(0)


if __name__ == "__main__":
    main()
