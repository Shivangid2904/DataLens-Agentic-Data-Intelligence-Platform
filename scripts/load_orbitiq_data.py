"""
scripts/load_orbitiq_data.py
DataLens Stage 13 — OrbitIQ data loader

Loads the OrbitIQ space-mission dataset (real launch records, 1957–2020)
from data/orbitiq/space_missions_cleaned.csv into the `orbitiq` PostgreSQL
database, then derives the per-organization Mission Reliability Index
(MRI) rows into organization_mri.

SOURCE
    Copied verbatim from the OrbitIQ Space Mission Intelligence Platform
    project: data/processed/space_missions_cleaned.csv (4,323 rows).
    The CSV ships inside this repository at data/orbitiq/ — no download.

USAGE
    python scripts/load_orbitiq_data.py \
        --pg-dsn "postgresql://datalens_user:***@localhost:5432/orbitiq"

    python scripts/load_orbitiq_data.py --dry-run

SAFETY
    - Operates on the 4 OrbitIQ tables ONLY (organizations, launch_sites,
      missions, organization_mri).
    - TRUNCATE ... RESTART IDENTITY RESTRICT — no CASCADE, never touches
      other tables (there are none outside public schema, but the explicit
      table list keeps it safe regardless).
    - All writes happen in a single transaction; rolls back on any error.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

try:
    import psycopg2
    import psycopg2.extras
except ImportError:
    sys.exit("psycopg2-binary is required: pip install psycopg2-binary")

# ── Constants ──────────────────────────────────────────────────────────────────

DEFAULT_CSV = (
    Path(__file__).resolve().parent.parent
    / "data" / "orbitiq" / "space_missions_cleaned.csv"
)

EXPECTED_COUNTS: dict[str, int] = {
    "organizations":    56,
    "launch_sites":     137,
    "missions":         4323,
    "organization_mri": 56,
}

TABLES = list(EXPECTED_COUNTS.keys())

# MRI weights — VERIFIED against the OrbitIQ project README:
#   MRI = 0.70 * SuccessRate + 0.20 * LaunchVolume + 0.10 * Longevity
MRI_W_SUCCESS = 0.70
MRI_W_VOLUME = 0.20
MRI_W_LONGEVITY = 0.10


# ── CSV parsing ────────────────────────────────────────────────────────────────

def _parse_csv(csv_path: Path) -> list[dict]:
    rows: list[dict] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            def _s(key: str) -> str:
                return (raw.get(key) or "").strip()

            def _i(key: str) -> int | None:
                v = _s(key)
                return int(v) if v else None

            def _f(key: str) -> float | None:
                v = _s(key)
                if not v:
                    return None
                try:
                    return float(v)
                except ValueError:
                    return None

            rows.append({
                "company":          _s("company"),
                "location":         _s("location"),
                "launch_country":   _s("launch_country"),
                "launch_datetime":  _s("launch_datetime"),
                "launch_year":      _i("launch_year"),
                "launch_month":     _i("launch_month"),
                "launch_decade":    _s("launch_decade"),
                "rocket_model":     _s("rocket_model") or None,
                "payload_name":     _s("payload_name") or None,
                "rocket_status":    _s("rocket_status") or None,
                "cost_usd_millions": _f("cost_usd_millions"),
                "mission_status":   _s("mission_status"),
                "is_success":       _i("is_success"),
            })
    return rows


# ── Core loader ────────────────────────────────────────────────────────────────

def _connect_with_retry(pg_dsn: str, attempts: int = 30, delay: float = 2.0):
    """Connect to PostgreSQL, retrying while the server finishes init.

    On a fresh Docker volume the entrypoint runs a temporary init server,
    then restarts PostgreSQL — pg_isready can report healthy in between,
    so dependents may see 'connection refused' for tens of seconds.
    """
    import time

    last_exc: Exception | None = None
    for i in range(attempts):
        try:
            return psycopg2.connect(pg_dsn)
        except psycopg2.OperationalError as exc:
            last_exc = exc
            if i == 0 or i % 5 == 4:
                print(f"  Waiting for PostgreSQL ({i + 1}/{attempts})…")
            time.sleep(delay)
    raise last_exc  # type: ignore[misc]


def load_data(csv_path: Path, pg_dsn: str, dry_run: bool = False) -> dict[str, int]:
    """Load OrbitIQ tables from CSV into PostgreSQL. Returns row counts."""
    rows = _parse_csv(csv_path)
    print(f"  Parsed {len(rows):,} mission rows from {csv_path.name}")

    pg_conn = _connect_with_retry(pg_dsn)
    pg_conn.autocommit = False
    cur = pg_conn.cursor()

    loaded: dict[str, int] = {}

    try:
        # ── Truncate (FK-safe order: children before parents) ────────────────
        truncate_sql = (
            "TRUNCATE TABLE organization_mri, missions, "
            "launch_sites, organizations RESTART IDENTITY RESTRICT"
        )
        if dry_run:
            print(f"[dry-run] Would execute: {truncate_sql}")
        else:
            cur.execute(truncate_sql)
            print("  Truncated 4 OrbitIQ tables.")

        # ── organizations ────────────────────────────────────────────────────
        org_names = sorted({r["company"] for r in rows if r["company"]})
        cur.executemany(
            "INSERT INTO organizations (name) VALUES (%s)",
            [(n,) for n in org_names],
        ) if not dry_run else None
        loaded["organizations"] = len(org_names)
        print(f"  organizations : {len(org_names):>5}")

        # Map name -> id (SERIAL starts at 1 in insertion order? No — map by query)
        if not dry_run:
            cur.execute("SELECT organization_id, name FROM organizations")
            org_id = {name: oid for oid, name in cur.fetchall()}
        else:
            org_id = {n: i + 1 for i, n in enumerate(org_names)}

        # ── launch_sites ─────────────────────────────────────────────────────
        site_keys = sorted({(r["location"], r["launch_country"]) for r in rows})
        cur.executemany(
            "INSERT INTO launch_sites (name, country) VALUES (%s, %s)",
            site_keys,
        ) if not dry_run else None
        loaded["launch_sites"] = len(site_keys)
        print(f"  launch_sites  : {len(site_keys):>5}")

        if not dry_run:
            cur.execute("SELECT launch_site_id, name, country FROM launch_sites")
            site_id = {(n, c): sid for sid, n, c in cur.fetchall()}
        else:
            site_id = {k: i + 1 for i, k in enumerate(site_keys)}

        # ── missions ─────────────────────────────────────────────────────────
        mission_rows = []
        skipped = 0
        for r in rows:
            try:
                dt = r["launch_datetime"]
                # launch_datetime is "YYYY-MM-DD HH:MM:SS+00:00" — normalise
                # the space to 'T' for a strict ISO parse by Postgres.
                launch_dt = dt.replace(" ", "T", 1) if " " in dt else dt
                mission_rows.append((
                    org_id[r["company"]],
                    site_id[(r["location"], r["launch_country"])],
                    r["rocket_model"],
                    r["rocket_status"],
                    r["payload_name"],
                    r["mission_status"],
                    r["is_success"],
                    r["cost_usd_millions"],
                    launch_dt,
                    r["launch_year"],
                    r["launch_month"],
                    r["launch_decade"],
                ))
            except (KeyError, TypeError) as exc:
                skipped += 1
                print(f"  [warn] skipped row: {exc}", file=sys.stderr)

        if skipped:
            print(f"  WARNING: {skipped} rows skipped due to missing FK values")

        if not dry_run:
            psycopg2.extras.execute_batch(
                cur,
                """
                INSERT INTO missions (
                    organization_id, launch_site_id, rocket_model, rocket_status,
                    payload_name, mission_status, is_success, cost_usd_millions,
                    launch_datetime, launch_year, launch_month, launch_decade
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                mission_rows,
                page_size=500,
            )
        loaded["missions"] = len(mission_rows)
        print(f"  missions      : {len(mission_rows):>5}")

        # ── organization_mri (derived) ───────────────────────────────────────
        # MRI = 0.70*success_rate + 0.20*launch_volume_score + 0.10*longevity
        # Sub-score scales are PROVISIONAL (see db/init/orbitiq/01_schema.sql).
        mri_rows = _compute_mri(cur if not dry_run else None, rows, org_names)
        if not dry_run:
            psycopg2.extras.execute_batch(
                cur,
                """
                INSERT INTO organization_mri (
                    organization_id, organization_name, total_launches,
                    successful_launches, failed_launches, success_rate,
                    launch_volume_score, longevity_score, operational_years,
                    first_launch_year, last_launch_year, mri
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                mri_rows,
                page_size=500,
            )
        loaded["organization_mri"] = len(mri_rows)
        print(f"  organization_mri: {len(mri_rows):>4}")

        # ── Commit / rollback ────────────────────────────────────────────────
        if dry_run:
            pg_conn.rollback()
            print("\n[dry-run] Transaction rolled back — no data written.")
        else:
            pg_conn.commit()
            print("\n  Transaction committed.")

    except Exception:
        pg_conn.rollback()
        print("\n[ERROR] Transaction rolled back due to error.", file=sys.stderr)
        raise
    finally:
        cur.close()
        pg_conn.close()

    return loaded


def _compute_mri(cur, rows: list[dict], org_names: list[str]) -> list[tuple]:
    """Compute per-organization MRI rows.

    When `cur` is provided the totals are read back from PostgreSQL
    (authoritative post-load state); otherwise computed from the CSV rows
    for dry-run.
    """
    stats: dict[str, dict] = {
        name: {"total": 0, "success": 0, "first": None, "last": None}
        for name in org_names
    }
    org_pk: dict[str, int] = {}
    if cur is not None:
        cur.execute(
            """
            SELECT o.organization_id, o.name,
                   COUNT(m.mission_id) AS total,
                   COALESCE(SUM(m.is_success), 0) AS success,
                   MIN(m.launch_year), MAX(m.launch_year)
            FROM organizations o
            LEFT JOIN missions m ON m.organization_id = o.organization_id
            GROUP BY o.organization_id, o.name
            """
        )
        for oid, name, total, success, first, last in cur.fetchall():
            org_pk[name] = oid
            stats[name] = {
                "total": total, "success": success, "first": first, "last": last,
            }
    else:
        # Dry-run: ids follow sorted insertion order (SERIAL from 1).
        org_pk = {n: i + 1 for i, n in enumerate(org_names)}
        for r in rows:
            s = stats.get(r["company"])
            if s is None:
                continue
            s["total"] += 1
            s["success"] += r["is_success"] or 0
            y = r["launch_year"]
            if y is not None:
                s["first"] = y if s["first"] is None else min(s["first"], y)
                s["last"] = y if s["last"] is None else max(s["last"], y)

    # Normalisation maxima across all organisations (provisional scale).
    max_total = max((s["total"] for s in stats.values()), default=0) or 1
    spans = {
        name: (s["last"] - s["first"] + 1) if s["first"] is not None else 0
        for name, s in stats.items()
    }
    max_span = max(spans.values(), default=0) or 1

    out = []
    for name in org_names:
        s = stats[name]
        total = s["total"]
        success = s["success"]
        first = s["first"] or 0
        last = s["last"] or 0
        span = spans[name]
        success_rate = (success / total) if total else 0.0
        volume_score = (total / max_total) if max_total else 0.0
        longevity_score = (span / max_span) if max_span else 0.0
        mri = (
            MRI_W_SUCCESS * success_rate
            + MRI_W_VOLUME * volume_score
            + MRI_W_LONGEVITY * longevity_score
        )
        out.append((
            org_pk[name],
            name, total, success, total - success,
            round(success_rate, 4), round(volume_score, 4),
            round(longevity_score, 4), span, first, last,
            round(mri, 4),
        ))
    return out


# ── Verification ───────────────────────────────────────────────────────────────

def verify(pg_dsn: str) -> bool:
    conn = psycopg2.connect(pg_dsn)
    conn.autocommit = True
    cur = conn.cursor()

    print("\n── OrbitIQ verification ──────────────────────────────────")
    print(f"{'Table':<18} {'Expected':>10} {'Actual':>10} {'OK':>5}")
    print("─" * 50)
    all_ok = True
    for table, expected in EXPECTED_COUNTS.items():
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        actual = cur.fetchone()[0]
        status = "✓" if actual == expected else "✗"
        if actual != expected:
            all_ok = False
        print(f"{table:<18} {expected:>10} {actual:>10} {status:>5}")

    # Referential integrity spot-checks
    checks = [
        ("missions w/o org", "SELECT COUNT(*) FROM missions m LEFT JOIN organizations o ON m.organization_id=o.organization_id WHERE o.organization_id IS NULL"),
        ("missions w/o site", "SELECT COUNT(*) FROM missions m LEFT JOIN launch_sites s ON m.launch_site_id=s.launch_site_id WHERE s.launch_site_id IS NULL"),
        ("mri w/o org", "SELECT COUNT(*) FROM organization_mri r LEFT JOIN organizations o ON r.organization_id=o.organization_id WHERE o.organization_id IS NULL"),
        ("mri count != org count", "SELECT (SELECT COUNT(*) FROM organization_mri) - (SELECT COUNT(*) FROM organizations)"),
    ]
    for label, sql in checks:
        cur.execute(sql)
        val = cur.fetchone()[0]
        ok = val == 0
        all_ok = all_ok and ok
        print(f"  {'✓' if ok else '✗'} {label}: {val}")

    cur.close()
    conn.close()
    return all_ok


# ── CLI ────────────────────────────────────────────────────────────────────────

def _build_dsn_from_env() -> str | None:
    host = os.getenv("ORBITIQ_POSTGRES_HOST", "localhost")
    port = os.getenv("ORBITIQ_POSTGRES_PORT", "5432")
    db = os.getenv("ORBITIQ_POSTGRES_DB", "orbitiq")
    user = os.getenv("ORBITIQ_POSTGRES_USER") or os.getenv("POSTGRES_USER")
    pw = os.getenv("ORBITIQ_POSTGRES_PASSWORD") or os.getenv("POSTGRES_PASSWORD")
    if user and pw:
        return f"postgresql://{user}:{pw}@{host}:{port}/{db}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load the OrbitIQ dataset into the orbitiq PostgreSQL database.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_CSV,
                        help="Path to space_missions_cleaned.csv")
    parser.add_argument("--pg-dsn", default=None,
                        help="PostgreSQL DSN for the orbitiq database. "
                             "Falls back to ORBITIQ_POSTGRES_*/POSTGRES_* env vars.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Parse and validate without writing. Rolls back.")
    args = parser.parse_args()

    pg_dsn = args.pg_dsn or _build_dsn_from_env()
    if not pg_dsn:
        parser.error("--pg-dsn required (or set ORBITIQ_POSTGRES_*/POSTGRES_* env vars)")
    if not args.csv_path.exists():
        sys.exit(f"CSV not found: {args.csv_path}")

    print(f"\nOrbitIQ loader — {'DRY RUN' if args.dry_run else 'LIVE'}")
    print(f"  CSV source    : {args.csv_path}")
    print(f"  PostgreSQL DSN: {pg_dsn.split('@')[-1]}")
    print()

    loaded = load_data(args.csv_path, pg_dsn, dry_run=args.dry_run)

    if not args.dry_run:
        if verify(pg_dsn):
            print("\nAll checks passed. ✓")
        else:
            print("\nVerification failed — check output above.", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
