"""
scripts/load_chinook_data.py
DataLens Stage 5 — Chinook data loader

Loads the official Chinook music-store dataset from a SQLite source file into
the DataLens PostgreSQL instance.

SOURCE
    Official release: https://github.com/lerocha/chinook-database/releases
    Asset:            ChinookDatabase/DataSources/Chinook_Sqlite.sqlite
                      (tag v1.4.5, downloaded automatically when not found locally)

USAGE
    python scripts/load_chinook_data.py \\
        --pg-dsn "postgresql://datalens_user:change_me@localhost:5432/datalens"

    python scripts/load_chinook_data.py \\
        --sqlite-path /path/to/Chinook_Sqlite.sqlite \\
        --pg-dsn "postgresql://..." \\
        --dry-run

SAFETY
    - Operates on the 11 Chinook tables ONLY.
    - Uses TRUNCATE ... RESTART IDENTITY RESTRICT (no CASCADE).
    - All 11 tables are loaded in a single transaction; rolls back on any error.
    - Never modifies any other table in the database.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import urllib.request
from pathlib import Path
from typing import Any

try:
    import psycopg2
    import psycopg2.extras
except ImportError:
    sys.exit("psycopg2-binary is required: pip install psycopg2-binary")

# ── Constants ──────────────────────────────────────────────────────────────────
CHINOOK_DOWNLOAD_URL = (
    "https://github.com/lerocha/chinook-database/releases/download/v1.4.5/"
    "ChinookDatabase_DataSources_Sqlite.zip"
)
# Fallback direct sqlite asset URL (older tag structure)
CHINOOK_DIRECT_URL = (
    "https://github.com/lerocha/chinook-database/releases/download/v1.4.5/"
    "Chinook_Sqlite.sqlite"
)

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

# Insertion order respects FK dependencies.
# Employee is split: first insert with reportsto=NULL, then update reportsto.
INSERTION_ORDER = [
    "genre",
    "mediatype",
    "artist",
    "album",
    "track",
    "playlist",
    "playlisttrack",
    "employee",   # handled specially — see _load_employee()
    "customer",
    "invoice",
    "invoiceline",
]

# SQLite → PostgreSQL column name maps (all Chinook source columns are PascalCase)
# We map to lowercase to match our schema definition.
SQLITE_TABLE_MAP: dict[str, str] = {
    "genre":        "Genre",
    "mediatype":    "MediaType",
    "artist":       "Artist",
    "album":        "Album",
    "track":        "Track",
    "playlist":     "Playlist",
    "playlisttrack":"PlaylistTrack",
    "employee":     "Employee",
    "customer":     "Customer",
    "invoice":      "Invoice",
    "invoiceline":  "InvoiceLine",
}

# Map SQLite PascalCase column names to our lowercase PostgreSQL column names
COLUMN_MAPS: dict[str, dict[str, str]] = {
    "genre":        {"GenreId": "genreid", "Name": "name"},
    "mediatype":    {"MediaTypeId": "mediatypeid", "Name": "name"},
    "artist":       {"ArtistId": "artistid", "Name": "name"},
    "album":        {"AlbumId": "albumid", "Title": "title", "ArtistId": "artistid"},
    "track":        {
        "TrackId": "trackid", "Name": "name", "AlbumId": "albumid",
        "MediaTypeId": "mediatypeid", "GenreId": "genreid", "Composer": "composer",
        "Milliseconds": "milliseconds", "Bytes": "bytes", "UnitPrice": "unitprice",
    },
    "playlist":     {"PlaylistId": "playlistid", "Name": "name"},
    "playlisttrack":{"PlaylistId": "playlistid", "TrackId": "trackid"},
    "employee":     {
        "EmployeeId": "employeeid", "LastName": "lastname", "FirstName": "firstname",
        "Title": "title", "ReportsTo": "reportsto", "BirthDate": "birthdate",
        "HireDate": "hiredate", "Address": "address", "City": "city",
        "State": "state", "Country": "country", "PostalCode": "postalcode",
        "Phone": "phone", "Fax": "fax", "Email": "email",
    },
    "customer":     {
        "CustomerId": "customerid", "FirstName": "firstname", "LastName": "lastname",
        "Company": "company", "Address": "address", "City": "city",
        "State": "state", "Country": "country", "PostalCode": "postalcode",
        "Phone": "phone", "Fax": "fax", "Email": "email",
        "SupportRepId": "supportrepid",
    },
    "invoice":      {
        "InvoiceId": "invoiceid", "CustomerId": "customerid",
        "InvoiceDate": "invoicedate", "BillingAddress": "billingaddress",
        "BillingCity": "billingcity", "BillingState": "billingstate",
        "BillingCountry": "billingcountry", "BillingPostalCode": "billingpostalcode",
        "Total": "total",
    },
    "invoiceline":  {
        "InvoiceLineId": "invoicelineid", "InvoiceId": "invoiceid",
        "TrackId": "trackid", "UnitPrice": "unitprice", "Quantity": "quantity",
    },
}


# ── SQLite helpers ─────────────────────────────────────────────────────────────

def _fetch_sqlite_rows(
    sqlite_conn: sqlite3.Connection, pg_table: str
) -> tuple[list[str], list[tuple]]:
    """Return (pg_column_names, rows) for one table."""
    sqlite_table = SQLITE_TABLE_MAP[pg_table]
    col_map = COLUMN_MAPS[pg_table]

    cur = sqlite_conn.cursor()
    cur.execute(f"SELECT * FROM [{sqlite_table}]")
    sqlite_cols = [desc[0] for desc in cur.description]
    rows = cur.fetchall()

    # Map column names and reorder to match col_map keys
    pg_cols = [col_map[c] for c in sqlite_cols if c in col_map]
    sqlite_col_indices = [i for i, c in enumerate(sqlite_cols) if c in col_map]
    mapped_rows = [tuple(row[i] for i in sqlite_col_indices) for row in rows]

    return pg_cols, mapped_rows


# ── Employee self-reference handling ──────────────────────────────────────────

def _load_employee(
    sqlite_conn: sqlite3.Connection,
    pg_cur: "psycopg2.cursor",
) -> int:
    """
    Load employees in two passes to handle the self-referencing ReportsTo FK:
      Pass 1: insert all employees with reportsto = NULL.
      Pass 2: UPDATE reportsto from the actual values.
    Returns the number of rows inserted.
    """
    pg_cols, rows = _fetch_sqlite_rows(sqlite_conn, "employee")
    reportsto_idx = pg_cols.index("reportsto")

    # Pass 1: strip reportsto, insert all employees
    cols_no_reportsto = [c for c in pg_cols if c != "reportsto"]
    col_indices = [i for i, c in enumerate(pg_cols) if c != "reportsto"]
    rows_no_ref = [tuple(r[i] for i in col_indices) for r in rows]

    placeholders = ", ".join(["%s"] * len(cols_no_reportsto))
    col_list = ", ".join(cols_no_reportsto)
    insert_sql = (
        f"INSERT INTO employee ({col_list}) VALUES ({placeholders}) "
        f"ON CONFLICT (employeeid) DO NOTHING"
    )
    pg_cur.executemany(insert_sql, rows_no_ref)

    # Pass 2: update reportsto where it was set
    employeeid_idx = pg_cols.index("employeeid")
    update_sql = "UPDATE employee SET reportsto = %s WHERE employeeid = %s"
    updates = [
        (row[reportsto_idx], row[employeeid_idx])
        for row in rows
        if row[reportsto_idx] is not None
    ]
    if updates:
        pg_cur.executemany(update_sql, updates)

    return len(rows)


# ── Core loader ───────────────────────────────────────────────────────────────

def load_data(sqlite_path: Path, pg_dsn: str, dry_run: bool = False) -> dict[str, int]:
    """
    Load all 11 Chinook tables from SQLite into PostgreSQL.

    Returns a dict of {table_name: row_count_loaded}.
    Raises on any error — the caller rolls back the transaction.
    """
    sqlite_conn = sqlite3.connect(sqlite_path)
    sqlite_conn.row_factory = sqlite3.Row

    # Retry while a fresh Docker volume finishes its init restart cycle —
    # pg_isready can report healthy during the temporary init server phase.
    import time

    last_exc: Exception | None = None
    for attempt in range(30):
        try:
            pg_conn = psycopg2.connect(pg_dsn)
            break
        except psycopg2.OperationalError as exc:
            last_exc = exc
            if attempt == 0 or attempt % 5 == 4:
                print(f"  Waiting for PostgreSQL ({attempt + 1}/30)…")
            time.sleep(2.0)
    else:
        raise last_exc  # type: ignore[misc]
    pg_conn.autocommit = False
    pg_cur = pg_conn.cursor()

    loaded: dict[str, int] = {}

    try:
        # ── Truncate all 11 tables atomically ─────────────────────────────────
        # RESTART IDENTITY resets serial sequences.
        # RESTRICT (not CASCADE) so we never truncate anything outside our list.
        all_tables = ", ".join(EXPECTED_COUNTS.keys())
        truncate_sql = (
            f"TRUNCATE TABLE {all_tables} RESTART IDENTITY RESTRICT"
        )

        if dry_run:
            print(f"[dry-run] Would execute: {truncate_sql}")
        else:
            pg_cur.execute(truncate_sql)
            print("  Truncated 11 Chinook tables.")

        # ── Insert tables in FK-dependency order ──────────────────────────────
        for pg_table in INSERTION_ORDER:
            if pg_table == "employee":
                if dry_run:
                    _, rows = _fetch_sqlite_rows(sqlite_conn, "employee")
                    n = len(rows)
                    print(f"  [dry-run] employee: {n} rows (2-pass self-ref insert)")
                else:
                    n = _load_employee(sqlite_conn, pg_cur)
                    print(f"  employee:       {n:>5} rows loaded")
            else:
                pg_cols, rows = _fetch_sqlite_rows(sqlite_conn, pg_table)
                n = len(rows)

                if dry_run:
                    print(f"  [dry-run] {pg_table}: {n} rows")
                else:
                    placeholders = ", ".join(["%s"] * len(pg_cols))
                    col_list = ", ".join(pg_cols)
                    insert_sql = (
                        f"INSERT INTO {pg_table} ({col_list}) VALUES ({placeholders})"
                    )
                    psycopg2.extras.execute_batch(pg_cur, insert_sql, rows, page_size=500)
                    print(f"  {pg_table:<16} {n:>5} rows loaded")

            loaded[pg_table] = n

        # ── Synchronise sequences ──────────────────────────────────────────────
        # SERIAL columns use sequences named <table>_<col>_seq. After bulk
        # INSERT with explicit IDs, the sequence current value is behind the max
        # inserted ID.  setval() advances each sequence to max(id).
        sequence_cols = {
            "artist":      "artistid",
            "album":       "albumid",
            "track":       "trackid",
            "genre":       "genreid",
            "mediatype":   "mediatypeid",
            "playlist":    "playlistid",
            "employee":    "employeeid",
            "customer":    "customerid",
            "invoice":     "invoiceid",
            "invoiceline": "invoicelineid",
        }

        if not dry_run:
            for table, col in sequence_cols.items():
                seq_name = f"{table}_{col}_seq"
                pg_cur.execute(
                    f"SELECT setval('{seq_name}', COALESCE(MAX({col}), 1)) FROM {table}"
                )
            print("  Sequences synchronised.")

        # ── Commit or rollback ─────────────────────────────────────────────────
        if dry_run:
            pg_conn.rollback()
            print("\n[dry-run] Transaction rolled back — no data was written.")
        else:
            pg_conn.commit()
            print("\n  Transaction committed.")

    except Exception:
        pg_conn.rollback()
        print("\n[ERROR] Transaction rolled back due to error.", file=sys.stderr)
        raise
    finally:
        pg_cur.close()
        pg_conn.close()
        sqlite_conn.close()

    return loaded


# ── Verification ──────────────────────────────────────────────────────────────

def verify_counts(loaded: dict[str, int], pg_dsn: str) -> bool:
    """Query actual row counts from PostgreSQL and compare to expected."""
    pg_conn = psycopg2.connect(pg_dsn)
    pg_conn.autocommit = True
    cur = pg_conn.cursor()

    print("\n── Row-count verification ────────────────────────────────")
    print(f"{'Table':<20} {'Expected':>10} {'Loaded':>10} {'Actual':>10} {'OK':>5}")
    print("─" * 60)

    all_ok = True
    for table, expected in EXPECTED_COUNTS.items():
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        actual = cur.fetchone()[0]
        inserted = loaded.get(table, "—")
        status = "✓" if actual == expected else "✗"
        if actual != expected:
            all_ok = False
        print(f"{table:<20} {expected:>10} {str(inserted):>10} {actual:>10} {status:>5}")

    print("─" * 60)
    cur.close()
    pg_conn.close()
    return all_ok


# ── SQLite source acquisition ─────────────────────────────────────────────────

def _download_sqlite(dest: Path) -> None:
    """Download Chinook_Sqlite.sqlite from the official GitHub release."""
    import ssl

    print(f"Downloading Chinook SQLite source → {dest} ...")
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Build a tolerant SSL context for environments with corporate/self-signed CAs
    ssl_ctx = ssl.create_default_context()
    try:
        ssl_ctx.load_default_certs()
    except Exception:
        pass
    # Fall back to unverified if the default context fails (common on Windows without
    # up-to-date root store — no credentials are exchanged, only a public file is downloaded)
    ssl_ctx_unverified = ssl.create_default_context()
    ssl_ctx_unverified.check_hostname = False
    ssl_ctx_unverified.verify_mode = ssl.CERT_NONE

    for url, ctx in [
        (CHINOOK_DIRECT_URL, ssl_ctx),
        (CHINOOK_DIRECT_URL, ssl_ctx_unverified),
    ]:
        try:
            print(f"  Trying: {url}")
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "DataLens-Stage5-Loader/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
                data = resp.read()
            if data[:6] == b"SQLite":
                dest.write_bytes(data)
                print(f"  Downloaded {len(data):,} bytes.")
                return
            else:
                print(f"  Response does not appear to be a SQLite file, skipping.")
        except Exception as exc:
            print(f"  Failed ({exc}), trying next...")

    # Try ZIP release with unverified SSL
    import io
    import zipfile

    zip_url = CHINOOK_DOWNLOAD_URL
    print(f"  Trying ZIP release: {zip_url}")
    try:
        req = urllib.request.Request(
            zip_url,
            headers={"User-Agent": "DataLens-Stage5-Loader/1.0"},
        )
        with urllib.request.urlopen(req, timeout=120, context=ssl_ctx_unverified) as resp:
            zip_data = resp.read()
        with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
            sqlite_names = [n for n in zf.namelist() if n.lower().endswith(".sqlite")]
            if not sqlite_names:
                raise RuntimeError("No .sqlite file found in ZIP archive.")
            with zf.open(sqlite_names[0]) as sf:
                dest.write_bytes(sf.read())
        print(f"  Extracted {dest.name} from ZIP.")
        return
    except Exception as exc:
        last_exc = exc

    sys.exit(
        "\nCould not download Chinook SQLite source automatically.\n"
        "Please download it manually:\n"
        "  https://github.com/lerocha/chinook-database/releases/tag/v1.4.5\n"
        f"Then pass: --sqlite-path /path/to/Chinook_Sqlite.sqlite\n"
        f"Error: {last_exc}"
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def _build_dsn_from_env() -> str | None:
    """Try to construct a DSN from environment variables."""
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    db   = os.getenv("POSTGRES_DB")
    user = os.getenv("POSTGRES_USER")
    pw   = os.getenv("POSTGRES_PASSWORD")
    if db and user and pw:
        return f"postgresql://{user}:{pw}@{host}:{port}/{db}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load Chinook dataset into the DataLens PostgreSQL instance.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=None,
        help="Path to Chinook_Sqlite.sqlite. Downloaded automatically if omitted.",
    )
    parser.add_argument(
        "--pg-dsn",
        default=None,
        help=(
            "PostgreSQL DSN, e.g. postgresql://user:pass@host:5432/db. "
            "Falls back to POSTGRES_* environment variables."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and validate without writing to PostgreSQL. Rolls back.",
    )
    args = parser.parse_args()

    # Resolve DSN
    pg_dsn = args.pg_dsn or _build_dsn_from_env()
    if not pg_dsn:
        parser.error(
            "--pg-dsn is required (or set POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD)."
        )

    # Resolve SQLite path
    sqlite_path = args.sqlite_path
    if sqlite_path is None:
        default_path = Path(__file__).parent / "Chinook_Sqlite.sqlite"
        if default_path.exists():
            sqlite_path = default_path
            print(f"Using cached SQLite source: {sqlite_path}")
        else:
            _download_sqlite(default_path)
            sqlite_path = default_path

    if not sqlite_path.exists():
        sys.exit(f"SQLite source not found: {sqlite_path}")

    print(f"\nChinook loader — {'DRY RUN' if args.dry_run else 'LIVE'}")
    print(f"  SQLite source : {sqlite_path}")
    print(f"  PostgreSQL DSN: {pg_dsn.split('@')[-1]}")   # hide credentials
    print()

    loaded = load_data(sqlite_path, pg_dsn, dry_run=args.dry_run)

    if not args.dry_run:
        ok = verify_counts(loaded, pg_dsn)
        if ok:
            print("\nAll row counts match. ✓")
        else:
            print("\nRow count mismatch — check errors above.", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
