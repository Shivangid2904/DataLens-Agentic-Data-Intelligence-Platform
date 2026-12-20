#!/usr/bin/env bash
# Stage 13: create the read-only datalens_reader role on FRESH volumes.
#
# The numbered .sql init scripts grant privileges to datalens_reader but
# nothing creates the role itself (the dev flow historically relied on
# scripts/apply_db_scripts.sh). This script runs first (00_ prefix) so the
# role exists before 02_reader_permissions.sql executes its GRANTs.
#
# The password is injected via the POSTGRES_READER_PASSWORD container env
# var supplied by docker-compose.yml. Never logged or echoed.
set -euo pipefail

ADMIN="${POSTGRES_USER:-postgres}"
DB="${POSTGRES_DB:-datalens}"
READER="${POSTGRES_READER_USER:-datalens_reader}"

if [ -z "${POSTGRES_READER_PASSWORD:-}" ]; then
    echo "[00_reader_role] POSTGRES_READER_PASSWORD not set — skipping role creation."
    exit 0
fi

echo "[00_reader_role] ensuring role '$READER' exists..."
psql -v ON_ERROR_STOP=1 -U "$ADMIN" -d "$DB" <<SQL
DO \$\$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '$READER') THEN
        EXECUTE format(
            'CREATE ROLE %I LOGIN PASSWORD %L NOSUPERUSER NOCREATEDB NOCREATEROLE',
            '$READER',
            '$POSTGRES_READER_PASSWORD'
        );
    END IF;
END
\$\$;
SQL

echo "[00_reader_role] done."
