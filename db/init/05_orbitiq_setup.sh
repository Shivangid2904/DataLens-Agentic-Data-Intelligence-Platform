#!/usr/bin/env bash
# Stage 13: OrbitIQ database provisioning for FRESH Docker volumes.
#
# Runs inside the postgres container via docker-entrypoint-initdb.d (after
# the numeric .sql files). Creates the `orbitiq` database when missing,
# enables pgvector, applies the shared rag_chunks schema and the OrbitIQ
# schema + reader permissions — all inside the orbitiq database.
#
# Subdirectory SQL files (db/init/orbitiq/*.sql) are not auto-executed by
# the entrypoint, so this script applies them explicitly.
set -euo pipefail

INIT=/docker-entrypoint-initdb.d
ADMIN="${POSTGRES_USER:-postgres}"
DB="${POSTGRES_DB:-datalens}"

echo "[05_orbitiq_setup] ensuring database 'orbitiq' exists..."
psql -v ON_ERROR_STOP=1 -U "$ADMIN" -d "$DB" <<'SQL'
SELECT 'CREATE DATABASE orbitiq'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'orbitiq')
\gexec
SQL

for f in \
    "01_enable_pgvector.sql" \
    "04_rag_pgvector_schema.sql" \
    "orbitiq/01_schema.sql" \
    "orbitiq/02_permissions.sql"; do
    echo "[05_orbitiq_setup] applying $f to orbitiq..."
    psql -v ON_ERROR_STOP=1 -U "$ADMIN" -d orbitiq -f "$INIT/$f"
done

echo "[05_orbitiq_setup] done."
