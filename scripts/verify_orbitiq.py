"""
scripts/verify_orbitiq.py
DataLens Stage 13 — OrbitIQ database verification

Checks:
  1. All 4 OrbitIQ tables exist in the public schema of the `orbitiq` DB.
  2. Row counts match expected values (from the CSV source).
  3. Foreign-key constraints are present.
  4. Referential integrity (no orphan missions / MRI rows).
  5. Reader role can SELECT from each table.
  6. Reader role write restrictions — INSERT, UPDATE, DELETE,
     CREATE TABLE, TRUNCATE are all denied.

EXIT CODES
  0 — all checks pass
  1 — one or more checks failed

USAGE
  python scripts/verify_orbitiq.py \
      --pg-dsn "postgresql://datalens_user:***@localhost:5432/orbitiq" \
      --reader-dsn "postgresql://datalens_reader:***@localhost:5432/orbitiq"

  DSNs fall back to ORBITIQ_POSTGRES_* / POSTGRES_READER_* env vars.
"""

from __future__ import annotations

import argparse
import os
import sys

try:
    import psycopg2
except ImportError:
    sys.exit("psycopg2-binary is required: pip install psycopg2-binary")

EXPECTED_COUNTS: dict[str, int] = {
    "organizations":    56,
    "launch_sites":     137,
    "missions":         4323,
    "organization_mri": 56,
}

# (source_table, source_column, target_table, target_column)
EXPECTED_FKS: list[tuple[str, str, str, str]] = [
    ("missions",          "organization_id", "organizations",   "organization_id"),
    ("missions",          "launch_site_id",  "launch_sites",    "launch_site_id"),
    ("organization_mri",  "organization_id", "organizations",   "organization_id"),
]


def _connect(dsn: str) -> "psycopg2.connection":
    try:
        conn = psycopg2.connect(dsn)
        conn.autocommit = True
        return conn
    except Exception as exc:
        sys.exit(f"Cannot connect to database: {exc}")


def _dsn_from_env() -> str | None:
    host = os.getenv("ORBITIQ_POSTGRES_HOST", "localhost")
    port = os.getenv("ORBITIQ_POSTGRES_PORT", "5432")
    db = os.getenv("ORBITIQ_POSTGRES_DB", "orbitiq")
    user = os.getenv("ORBITIQ_POSTGRES_USER") or os.getenv("POSTGRES_USER")
    pw = os.getenv("ORBITIQ_POSTGRES_PASSWORD") or os.getenv("POSTGRES_PASSWORD")
    if user and pw:
        return f"postgresql://{user}:{pw}@{host}:{port}/{db}"
    return None


def _reader_dsn_from_env() -> str | None:
    host = os.getenv("ORBITIQ_POSTGRES_HOST", "localhost")
    port = os.getenv("ORBITIQ_POSTGRES_PORT", "5432")
    db = os.getenv("ORBITIQ_POSTGRES_DB", "orbitiq")
    user = os.getenv("ORBITIQ_POSTGRES_READER_USER") or os.getenv("POSTGRES_READER_USER", "datalens_reader")
    pw = (os.getenv("ORBITIQ_POSTGRES_READER_PASSWORD")
          or os.getenv("POSTGRES_READER_PASSWORD"))
    if pw:
        return f"postgresql://{user}:{pw}@{host}:{port}/{db}"
    return None


def check_tables(conn) -> list[str]:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = ANY(%s)
        """,
        (list(EXPECTED_COUNTS.keys()),),
    )
    found = {row[0] for row in cur.fetchall()}
    cur.close()
    return [t for t in EXPECTED_COUNTS if t not in found]


def check_row_counts(conn) -> list[tuple]:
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


def check_foreign_keys(conn) -> list[tuple]:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT kcu.table_name, kcu.column_name,
               ccu.table_name, ccu.column_name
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
    found = {(r[0], r[1], r[2], r[3]) for r in cur.fetchall()}
    cur.close()
    return [fk for fk in EXPECTED_FKS if fk not in found]


def check_orphans(conn) -> list[str]:
    queries = {
        "missions without organization":
            "SELECT COUNT(*) FROM missions m LEFT JOIN organizations o "
            "ON m.organization_id = o.organization_id WHERE o.organization_id IS NULL",
        "missions without launch_site":
            "SELECT COUNT(*) FROM missions m LEFT JOIN launch_sites s "
            "ON m.launch_site_id = s.launch_site_id WHERE s.launch_site_id IS NULL",
        "mri rows without organization":
            "SELECT COUNT(*) FROM organization_mri r LEFT JOIN organizations o "
            "ON r.organization_id = o.organization_id WHERE o.organization_id IS NULL",
        "mri rows != organizations":
            "SELECT ABS((SELECT COUNT(*) FROM organization_mri) "
            "- (SELECT COUNT(*) FROM organizations))",
        "missions with invalid is_success":
            "SELECT COUNT(*) FROM missions WHERE is_success NOT IN (0,1)",
    }
    failures = []
    cur = conn.cursor()
    for label, sql in queries.items():
        cur.execute(sql)
        if cur.fetchone()[0] != 0:
            failures.append(label)
    cur.close()
    return failures


def check_reader_select(reader_conn) -> list[str]:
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


def check_reader_write_restrictions(reader_conn) -> list[str]:
    failures: list[str] = []
    checks = [
        ("INSERT",       "INSERT INTO organizations (name) VALUES ('__verify_insert__')"),
        ("UPDATE",       "UPDATE organizations SET name='__verify_update__' WHERE organization_id=1"),
        ("DELETE",       "DELETE FROM organizations WHERE organization_id=1"),
        ("CREATE TABLE", "CREATE TABLE __verify_create__ (id SERIAL PRIMARY KEY)"),
        ("TRUNCATE",     "TRUNCATE TABLE missions RESTRICT"),
    ]
    for label, sql in checks:
        reader_conn.autocommit = False
        cur = reader_conn.cursor()
        denied = False
        try:
            cur.execute(sql)
        except Exception:
            denied = True
        finally:
            try:
                reader_conn.rollback()
            except Exception:
                pass
            cur.close()
        if not denied:
            failures.append(label)
    reader_conn.autocommit = True
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify the OrbitIQ dataset in the orbitiq PostgreSQL database.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--pg-dsn", default=None,
                        help="Admin DSN. Falls back to ORBITIQ_POSTGRES_*/POSTGRES_* env vars.")
    parser.add_argument("--reader-dsn", default=None,
                        help="Reader DSN. Falls back to ORBITIQ_POSTGRES_READER_*/POSTGRES_READER_* env vars.")
    args = parser.parse_args()

    admin_dsn = args.pg_dsn or _dsn_from_env() or sys.exit(
        "--pg-dsn required (or set ORBITIQ_POSTGRES_*/POSTGRES_* env vars)"
    )
    reader_dsn = args.reader_dsn or _reader_dsn_from_env()

    admin_conn = _connect(admin_dsn)
    reader_conn = _connect(reader_dsn) if reader_dsn else None

    failures: list[str] = []
    print("\n── OrbitIQ Verification ────────────────────────────────")

    print("\n[1] Table existence")
    missing = check_tables(admin_conn)
    if missing:
        for t in missing:
            print(f"    ✗ Missing table: {t}")
        failures.append(f"Missing tables: {missing}")
    else:
        print(f"    ✓ All {len(EXPECTED_COUNTS)} tables present")

    print("\n[2] Row counts")
    print(f"    {'Table':<18} {'Expected':>10} {'Actual':>10} {'Status':>7}")
    print(f"    {'─'*18} {'─'*10} {'─'*10} {'─'*7}")
    mismatches = check_row_counts(admin_conn)
    mismatch_tables = {m[0] for m in mismatches}
    cur = admin_conn.cursor()
    for table, expected in EXPECTED_COUNTS.items():
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        actual = cur.fetchone()[0]
        ok = table not in mismatch_tables
        print(f"    {table:<18} {expected:>10} {actual:>10} {'✓' if ok else '✗':>7}")
    cur.close()
    if mismatches:
        failures.append(f"Row count mismatches: {[(m[0], m[1], m[2]) for m in mismatches]}")

    print("\n[3] Foreign key constraints")
    missing_fks = check_foreign_keys(admin_conn)
    if missing_fks:
        for fk in missing_fks:
            print(f"    ✗ Missing FK: {fk[0]}.{fk[1]} → {fk[2]}.{fk[3]}")
        failures.append(f"Missing FKs: {missing_fks}")
    else:
        print(f"    ✓ All {len(EXPECTED_FKS)} FK constraints present")

    print("\n[4] Referential integrity")
    orphans = check_orphans(admin_conn)
    if orphans:
        for o in orphans:
            print(f"    ✗ {o}")
        failures.append(f"Integrity failures: {orphans}")
    else:
        print("    ✓ No orphan rows; is_success domain clean")

    if reader_conn:
        print("\n[5] Reader SELECT access")
        sel_fail = check_reader_select(reader_conn)
        if sel_fail:
            for f in sel_fail:
                print(f"    ✗ {f}")
            failures.append(f"Reader SELECT failures: {sel_fail}")
        else:
            print(f"    ✓ Reader can SELECT from all {len(EXPECTED_COUNTS)} tables")

        print("\n[6] Reader write restrictions")
        write_fail = check_reader_write_restrictions(reader_conn)
        for op in ["INSERT", "UPDATE", "DELETE", "CREATE TABLE", "TRUNCATE"]:
            print(f"    {'✗' if op in write_fail else '✓'} {op} "
                  f"{'was NOT denied' if op in write_fail else 'correctly denied'}")
        if write_fail:
            failures.append(f"Write restrictions not enforced: {write_fail}")
    else:
        print("\n[5-6] Skipped — no reader DSN")

    print("\n── Summary ───────────────────────────────────────────────")
    if failures:
        print(f"  FAILED — {len(failures)} issue(s):")
        for f in failures:
            print(f"    • {f}")
        sys.exit(1)
    print("  PASSED — all checks OK ✓")
    sys.exit(0)


if __name__ == "__main__":
    main()
