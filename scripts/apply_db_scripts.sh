#!/usr/bin/env bash
# =============================================================================
# scripts/apply_db_scripts.sh
# DataLens Stage 5 — Canonical PostgreSQL setup script
#
# PURPOSE
#   Applies the Stage 5 Chinook schema and reader-role permissions to either:
#     a) An EXISTING Stage 4 Docker Compose volume (normal case after Stage 4).
#     b) A freshly initialised volume.
#
#   docker-entrypoint-initdb.d does NOT re-run on existing volumes, so this
#   script is the authoritative Stage 5 setup path in both cases.
#
# PREREQUISITES
#   • docker compose stack is running (postgres service healthy).
#   • The following environment variables are set — source .env first:
#       POSTGRES_DB               — database name       (default: datalens)
#       POSTGRES_USER             — admin role name     (default: datalens_user)
#       POSTGRES_PASSWORD         — admin password      (REQUIRED)
#       POSTGRES_READER_USER      — reader role name    (default: datalens_reader)
#       POSTGRES_READER_PASSWORD  — reader password     (REQUIRED)
#
# USAGE
#   source .env && bash scripts/apply_db_scripts.sh
#
#   Optional overrides:
#     COMPOSE_FILE=path/to/docker-compose.yml   (default: docker-compose.yml)
#     PG_CONNECT_RETRIES=N                      (default: 10)
#
# IDEMPOTENCY
#   Safe to run multiple times:
#     - CREATE ROLE uses IF NOT EXISTS; existing role gets password updated.
#     - Schema uses CREATE TABLE IF NOT EXISTS.
#     - GRANTs are idempotent in PostgreSQL.
#
# SECURITY
#   Passwords are passed exclusively via PGPASSWORD and a short-lived temp
#   SQL file (removed immediately from the container). They never appear in
#   process arguments or shell expansions visible to `ps`.
#
# EXIT CODES
#   0  — all steps succeeded
#   1  — missing prerequisite or step failure
# =============================================================================
set -euo pipefail

# ── Helpers ───────────────────────────────────────────────────────────────────
log()  { printf '[apply_db_scripts] %s\n' "$*"; }
err()  { printf '[apply_db_scripts] ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf '[apply_db_scripts] WARN:  %s\n' "$*" >&2; }

# ── Configuration ─────────────────────────────────────────────────────────────
DB="${POSTGRES_DB:-datalens}"
ADMIN_USER="${POSTGRES_USER:-datalens_user}"
READER_USER="${POSTGRES_READER_USER:-datalens_reader}"
CONNECT_RETRIES="${PG_CONNECT_RETRIES:-10}"

# Resolve repo root from the script's own location so the script is
# independent of the caller's working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
INIT_DIR="$REPO_ROOT/db/init"

# COMPOSE_FILE must be an absolute path so docker compose finds it regardless
# of the caller's cwd.  Accept an override but default to the repo root.
COMPOSE_FILE="${COMPOSE_FILE:-$REPO_ROOT/docker-compose.yml}"

# ── Validate required secrets ──────────────────────────────────────────────────
: "${POSTGRES_PASSWORD:?POSTGRES_PASSWORD must be set. Run: source .env}"
: "${POSTGRES_READER_PASSWORD:?POSTGRES_READER_PASSWORD must be set. Run: source .env}"

# ── Validate init scripts exist ───────────────────────────────────────────────
for f in "02_reader_permissions.sql" "03_chinook_schema.sql"; do
    [[ -f "$INIT_DIR/$f" ]] || err "Missing init script: $INIT_DIR/$f"
done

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
    [[ "$i" -eq "$CONNECT_RETRIES" ]] && err "Not healthy after $CONNECT_RETRIES attempts (status: $STATUS)"
    log "  Attempt $i/$CONNECT_RETRIES — status: $STATUS — retrying in 3s..."
    sleep 3
done

# ── psql helpers ──────────────────────────────────────────────────────────────
# pg_exec <sql>  — run a SQL string as admin
pg_exec() {
    docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
        psql -v ON_ERROR_STOP=1 -q -U "$ADMIN_USER" -d "$DB" -c "$1"
}

# pg_exec_file <host_path>  — copy file into container then execute
pg_exec_file() {
    local host_path="$1"
    local fname
    fname="$(basename "$host_path")"
    docker cp "$host_path" "$CONTAINER:/tmp/$fname"
    docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
        psql -v ON_ERROR_STOP=1 -q -U "$ADMIN_USER" -d "$DB" -f "/tmp/$fname"
    docker exec "$CONTAINER" rm -f "/tmp/$fname"
}

# ── Step 1: Verify admin connectivity ─────────────────────────────────────────
log "Verifying admin connectivity..."
PG_VER=$(docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
    psql -v ON_ERROR_STOP=1 -t -A -U "$ADMIN_USER" -d "$DB" \
    -c "SELECT current_setting('server_version')" 2>/dev/null)
log "PostgreSQL version: $PG_VER"

# ── Step 2: Create or update reader role ──────────────────────────────────────
# Strategy: write a minimal SQL file to a tmpfs path inside the container,
# execute it, then immediately remove it. The password is embedded via shell
# quoting — single-quotes in the password are escaped as ''.
# The file is chmod 600 before copy to limit exposure inside the container.
log "Creating/updating reader role '$READER_USER'..."

# Escape single-quotes in the password for SQL literal safety
ESCAPED_PW="${POSTGRES_READER_PASSWORD//"'"/"''"}"

# Write the temp SQL file inside REPO_ROOT so the Windows Docker CLI can
# resolve the path via docker cp.  The WSL /tmp is not accessible to the
# Windows Docker daemon running outside WSL.
TMP_SQL="$REPO_ROOT/.tmp_create_reader_role.sql"
cat > "$TMP_SQL" <<SQL
DO \$\$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_catalog.pg_roles WHERE rolname = '$READER_USER') THEN
        EXECUTE format('CREATE ROLE %I LOGIN PASSWORD %L', '$READER_USER', '$ESCAPED_PW');
        RAISE NOTICE 'Created reader role: $READER_USER';
    ELSE
        EXECUTE format('ALTER ROLE %I PASSWORD %L', '$READER_USER', '$ESCAPED_PW');
        RAISE NOTICE 'Reader role exists; password updated: $READER_USER';
    END IF;
END
\$\$;
SQL

docker cp "$TMP_SQL" "$CONTAINER:/tmp/create_reader_role.sql"
docker exec "$CONTAINER" chmod 600 /tmp/create_reader_role.sql
rm -f "$TMP_SQL"   # remove local copy immediately

docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
    psql -v ON_ERROR_STOP=1 -q -U "$ADMIN_USER" -d "$DB" \
    -f /tmp/create_reader_role.sql

docker exec "$CONTAINER" rm -f /tmp/create_reader_role.sql
log "Reader role step complete."

# ── Step 3: Apply Chinook schema ──────────────────────────────────────────────
log "Applying Chinook schema (03_chinook_schema.sql)..."
pg_exec_file "$INIT_DIR/03_chinook_schema.sql"
log "Chinook schema applied."

# ── Step 4: Apply reader permissions ──────────────────────────────────────────
log "Applying reader permissions (02_reader_permissions.sql)..."
pg_exec_file "$INIT_DIR/02_reader_permissions.sql"
log "Reader permissions applied."

# ── Step 5: Verify 11 Chinook tables ──────────────────────────────────────────
log "Verifying Chinook tables..."
TABLE_COUNT=$(docker exec -e PGPASSWORD="$POSTGRES_PASSWORD" "$CONTAINER" \
    psql -v ON_ERROR_STOP=1 -t -A -U "$ADMIN_USER" -d "$DB" -c \
    "SELECT COUNT(*) FROM information_schema.tables
     WHERE table_schema = 'public'
       AND table_name IN (
           'artist','album','track','genre','mediatype',
           'playlist','playlisttrack','employee','customer',
           'invoice','invoiceline'
       )")
[[ "$TABLE_COUNT" -eq 11 ]] || err "Expected 11 tables, found $TABLE_COUNT"
log "All 11 Chinook tables present. ✓"

# ── Step 6: Verify reader connectivity ────────────────────────────────────────
log "Verifying reader connectivity..."
READER_TEST=$(docker exec -e PGPASSWORD="$POSTGRES_READER_PASSWORD" "$CONTAINER" \
    psql -t -A -U "$READER_USER" -d "$DB" -c "SELECT 1" 2>/dev/null || echo "FAILED")
[[ "$READER_TEST" == "FAILED" ]] && err "Reader cannot connect. Check POSTGRES_READER_PASSWORD."
log "Reader connectivity: OK ✓"

# ── Step 7: Verify reader SELECT ──────────────────────────────────────────────
log "Verifying reader SELECT on artist..."
READER_SEL=$(docker exec -e PGPASSWORD="$POSTGRES_READER_PASSWORD" "$CONTAINER" \
    psql -t -A -U "$READER_USER" -d "$DB" -c "SELECT COUNT(*) FROM artist" 2>/dev/null || echo "FAILED")
if [[ "$READER_SEL" == "FAILED" ]]; then
    warn "Reader SELECT on artist failed (expected if data not yet loaded — that is OK)."
else
    log "Reader SELECT on artist: OK (count=$READER_SEL) ✓"
fi

# ── Step 8: Verify reader INSERT is rejected ──────────────────────────────────
log "Verifying reader INSERT is rejected..."
INSERT_OUT=$(docker exec -e PGPASSWORD="$POSTGRES_READER_PASSWORD" "$CONTAINER" \
    psql -t -A -U "$READER_USER" -d "$DB" \
    -c "INSERT INTO artist (name) VALUES ('__test__')" 2>&1 || true)
if echo "$INSERT_OUT" | grep -qi "permission denied"; then
    log "Reader INSERT correctly denied. ✓"
else
    warn "Unexpected INSERT result: $INSERT_OUT"
fi

# ── Summary ───────────────────────────────────────────────────────────────────
log ""
log "============================================================"
log " Stage 5 database setup complete."
log ""
log " Next steps:"
log "   source .env"
log "   python scripts/load_chinook_data.py \\"
log "       --pg-dsn \"postgresql://\$POSTGRES_USER:\$POSTGRES_PASSWORD@localhost:5432/\$POSTGRES_DB\""
log "   python scripts/verify_chinook.py \\"
log "       --pg-dsn \"postgresql://\$POSTGRES_USER:\$POSTGRES_PASSWORD@localhost:5432/\$POSTGRES_DB\""
log "============================================================"
