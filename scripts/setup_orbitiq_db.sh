#!/usr/bin/env bash
# Stage 13: OrbitIQ database provisioning for EXISTING Docker volumes.
#
# Counterpart of db/init/05_orbitiq_setup.sh for clusters where the volume
# was already initialised before Stage 13. Creates the `orbitiq` database
# when missing, enables pgvector, applies the shared rag_chunks schema and
# the OrbitIQ schema + reader permissions. Idempotent — safe to re-run.
#
# Run via:  docker compose exec postgres bash /docker-entrypoint-initdb.d/../scripts/setup_orbitiq_db.sh
#   or directly inside the container:  bash scripts/setup_orbitiq_db.sh
set -euo pipefail

# When executed inside the postgres container the init scripts are mounted
# at /docker-entrypoint-initdb.d. When executed from the host via
# `docker compose exec`, the same path applies; adjust INIT_DIR if your
# compose mount differs.
INIT_DIR="${INIT_DIR:-/docker-entrypoint-initdb.d}"
INIT_MOUNT="${INIT_MOUNT:-/init}"

ADMIN="${POSTGRES_USER:-postgres}"
DB="${POSTGRES_DB:-datalens}"

# Resolve the directory containing the numbered init scripts.
# Inside the postgres container: /docker-entrypoint-initdb.d
# scripts/ is mounted at /scripts on the backend, but for this script we
# require the init dir to be reachable; fall back to repo-relative path.
if [ ! -d "$INIT_DIR" ]; then
    INIT_DIR="$(cd "$(dirname "$0")/../db/init" && pwd)"
fi

echo "[setup_orbitiq_db] using init dir: $INIT_DIR"

echo "[setup_orbitiq_db] ensuring database 'orbitiq' exists..."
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
    src="$INIT_DIR/$f"
    if [ ! -f "$src" ]; then
        echo "[setup_orbitiq_db] ERROR: $src not found" >&2
        exit 1
    fi
    echo "[setup_orbitiq_db] applying $f to orbitiq..."
    psql -v ON_ERROR_STOP=1 -U "$ADMIN" -d orbitiq -f "$src"
done

echo "[setup_orbitiq_db] done."
