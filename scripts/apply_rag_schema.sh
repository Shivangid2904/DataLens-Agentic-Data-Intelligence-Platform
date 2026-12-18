#!/usr/bin/env bash
# =============================================================================
# scripts/apply_rag_schema.sh
# DataLens Stage 6 — Apply the pgvector rag_chunks schema (Wave 3)
#
# PURPOSE
#   Applies db/init/04_rag_pgvector_schema.sql to the EXISTING PostgreSQL
#   volume (Stage 4/5 initialised) or to a fresh volume.  Creates the
#   rag_chunks table, its four indexes, the embedding-space CHECK
#   constraint, and the reader SELECT grant.  Never touches Chinook tables.
#
#   docker-entrypoint-initdb.d does NOT re-run on existing volumes, so this
#   script is the authoritative apply path — mirroring apply_db_scripts.sh.
#
# PREREQUISITES
#   • docker compose stack running (postgres service healthy).
#   • Environment (source .env first):
#       POSTGRES_DB / POSTGRES_USER / POSTGRES_PASSWORD   (REQUIRED)
#       POSTGRES_READER_USER                (default: datalens_reader)
#   A reader password is NOT needed — this script only verifies SELECT.
#
# USAGE
#   source .env && bash scripts/apply_rag_schema.sh
#
# IDEMPOTENCY
#   CREATE TABLE IF NOT EXISTS, CREATE INDEX IF NOT EXISTS, GRANT (no-op).
#   Safe to run repeatedly; a second run changes nothing.
#
# SECURITY
#   Admin password travels via PGPASSWORD only; never echoed or passed as a
#   CLI argument.  SQL file is copied into the container, executed, removed.
#
# EXIT CODES
#   0 — schema applied and verified
#   1 — missing prerequisite or verification failure
# =============================================================================
set -euo pipefail

# ── Helpers ───────────────────────────────────────────────────────────────────
log()  { printf '[apply_rag_schema] %s\n' "$*"; }
err()  { printf '[apply_rag_schema] ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf '[apply_rag_schema] WARN:  %s\n' "$*" >&2; }

# ── Configuration ────────────────────────────────────────────────────────────
DB="${POSTGRES_DB:-datalens}"
ADMIN_USER="${POSTGRES_USER:-datalens_user}"
READER_USER="${POSTGRES_READER_USER:-datalens_reader}"
CONNECT_RETRIES="${PG_CONNECT_RETRIES:-10}"

# Resolve repo root from this script's location so the caller's cwd is irrelevant.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MIGRATION_SQL="$REPO_ROOT/db/init/04_rag_pgvector_schema.sql"
COMPOSE_FILE="${COMPOSE_FILE:-$REPO_ROOT/docker-compose.yml}"

: "${POSTGRES_PASSWORD:?POSTGRES_PASSWORD must be set. Run: source .env}"
[[ -f "$MIGRATION_SQL" ]] || err "Missing migration: $MIGRATION_SQL"

# ── Discover container ────────────────────────────────────────────────────────
log "Discovering PostgreSQL container via docker compose..."
CONTAINER=$(docker compose -f "$COMPOSE_FILE" ps -q postgres 2>/dev/null | head -n1 || true)
[[ -n "$CONTAINER" ]] || err "No running postgres container found. Run: docker compose up -d"
CONTAINER_NAME=$(docker inspect --format='{{.Name}}' "$CONTAINER" 2>/dev/null | sed 's|^/||')
log "Container: $CONTAINER_NAME ($CONTAINER)"

# ── Wait for PostgreSQL healthy ───────────────────────────────────────────────
log "Waiting for PostgreSQL to be healthy (up to ${CONNECT_RETRIES} attempts)..."
for i in $(seq 1 "$CONNECT_RETRIES"); do
    STATUS=$(docker inspect --format='{{.State.Health.Status}}' "$CONTAINER" 2>/dev/null || echo "unknown")
    [[ "$STATUS" == "healthy" ]] && { log "PostgreSQL is healthy."; break; }
    [[ "$i" -eq "$CONNECT_RETRIES" ]] && err "PostgreSQL not healthy (status: $STATUS). Aborting."
    log "  Attempt $i/$CONNECT_RETRIES — status: $STATUS — retrying in 3s..."
    sleep 3
done

# ── Apply migration ───────────────────────────────────────────────────────────
log "Applying 04_rag_pgvector_schema.sql ..."
docker cp "$MIGRATION_SQL" "$CONTAINER:/tmp/04_rag_pgvector_schema.sql"
docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
    psql -v ON_ERROR_STOP=1 -q -U "$ADMIN_USER" -d "$DB" \
    -f /tmp/04_rag_pgvector_schema.sql
docker exec "$CONTAINER" rm -f /tmp/04_rag_pgvector_schema.sql
log "Migration applied."

# ── Verification ─────────────────────────────────────────────────────────────
log "Verifying pgvector extension ..."
EXT_COUNT=$(docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
    psql -v ON_ERROR_STOP=1 -t -A -U "$ADMIN_USER" -d "$DB" \
    -c "SELECT COUNT(*) FROM pg_extension WHERE extname = 'vector'")
[[ "$EXT_COUNT" -ge 1 ]] || err "pgvector extension 'vector' is not installed."
log "Extension present. OK"

log "Verifying rag_chunks table ..."
TABLE_OID=$(docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
    psql -v ON_ERROR_STOP=1 -t -A -U "$ADMIN_USER" -d "$DB" \
    -c "SELECT to_regclass('public.rag_chunks')")
[[ "$TABLE_OID" == "rag_chunks" ]] || err "rag_chunks table missing after apply."
log "Table present. OK"

log "Verifying indexes and constraint ..."
for IDX_NAME in idx_rag_chunks_embedding_hnsw idx_rag_chunks_embedding_space idx_rag_chunks_doc_type idx_rag_chunks_metadata_gin; do
    N=$(docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
        psql -v ON_ERROR_STOP=1 -t -A -U "$ADMIN_USER" -d "$DB" \
        -c "SELECT COUNT(*) FROM pg_indexes WHERE schemaname = 'public' AND indexname = '$IDX_NAME'")
    [[ "$N" -eq 1 ]] || err "Missing index $IDX_NAME after apply."
    log "  index $IDX_NAME OK"
done
CON_N=$(docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
    psql -v ON_ERROR_STOP=1 -t -A -U "$ADMIN_USER" -d "$DB" \
    -c "SELECT COUNT(*) FROM pg_constraint WHERE conname = 'rag_chunks_embedding_space_check'")
[[ "$CON_N" -ge 1 ]] || err "Embedding-space CHECK constraint missing."
log "Embedding-space constraint present. OK"

log "Verifying Chinook tables remain untouched ..."
CHINOOK_N=$(docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
    psql -v ON_ERROR_STOP=1 -t -A -U "$ADMIN_USER" -d "$DB" \
    -c "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'public' AND table_name IN ('artist','album','track','genre','mediatype','playlist','playlisttrack','employee','customer','invoice','invoiceline')")
[[ "$CHINOOK_N" -eq 11 ]] || err "Expected 11 Chinook tables, found $CHINOOK_N."
ARTIST_N=$(docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
    psql -v ON_ERROR_STOP=1 -t -A -U "$ADMIN_USER" -d "$DB" \
    -c "SELECT COUNT(*) FROM artist")
[[ "$ARTIST_N" -eq 275 ]] || err "artist row count changed ($ARTIST_N != 275)."
log "Chinook intact (11 tables, artist rows = $ARTIST_N). OK"

log "Verifying reader SELECT on rag_chunks (no reader password needed) ..."
READER_SEL=$(docker exec -e PGPASSWORD="${POSTGRES_READER_PASSWORD:-}" "$CONTAINER" \
    psql -t -A -U "$READER_USER" -d "$DB" \
    -c "SELECT COUNT(*) FROM rag_chunks" 2>/dev/null || echo "FAILED")
if [[ "$READER_SEL" == "FAILED" ]]; then
    warn "Reader SELECT probe failed (set POSTGRES_READER_PASSWORD to verify interactively)."
else
    log "Reader SELECT on rag_chunks: OK (count=$READER_SEL)"
fi

log ""
log "============================================================"
log " Stage 6 rag_chunks schema applied and verified."
log "============================================================"
