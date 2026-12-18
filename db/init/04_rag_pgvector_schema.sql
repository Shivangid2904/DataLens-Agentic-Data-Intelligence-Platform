-- Stage 6: pgvector storage for retrieval corpus chunks.
-- Idempotent: CREATE TABLE / INDEX IF NOT EXISTS and idempotent GRANTs.
-- Applied by scripts/apply_rag_schema.sh on existing Stage 4/5 volumes, or
-- automatically via docker-entrypoint-initdb.d on a fresh volume (after
-- 01_enable_pgvector.sql, which creates the `vector` extension).

-- ── rag_chunks ──────────────────────────────────────────────────────────────
-- One row per (chunk_id, embedding_space). chunk_id is the deterministic
-- corpus identifier built by backend/src/rag/corpus.py, so re-indexing
-- upserts in place instead of accumulating duplicate rows.
CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id        TEXT PRIMARY KEY,
    doc_id          TEXT NOT NULL,
    doc_type        TEXT NOT NULL,
    source          TEXT NOT NULL,
    content         TEXT NOT NULL,
    "tables"        TEXT[] NOT NULL DEFAULT '{}',
    "columns"       TEXT[] NOT NULL DEFAULT '{}',
    "metadata"      JSONB  NOT NULL DEFAULT '{}'::jsonb,
    embedding_space TEXT   NOT NULL,
    embedding       vector(384) NOT NULL,
    updated_at      TIMESTAMPTZ   NOT NULL DEFAULT NOW(),

    -- Embedding-space allowlist: must mirror the EmbeddingSpace enum in
    -- backend/src/rag/schemas.py and SUPPORTED_EMBEDDING_SPACES in
    -- backend/src/rag/stores/pgvector_store.py. Arbitrary space values are
    -- rejected at the database level, complementing application validation.
    CONSTRAINT rag_chunks_embedding_space_check
        CHECK (embedding_space IN ('bge_small_384', 'minilm_384'))
);

-- ── Indexes ─────────────────────────────────────────────────────────────────
-- HNSW cosine index. Parameters: m = 16 (bi-directional links per node — the
-- pgvector default, good recall/space trade-off at corpus scale) and
-- ef_construction = 64 (build-time candidate list — modestly above default
-- for higher-quality graphs at this small corpus size). Query-side ef_search
-- stays at the pgvector default (40), tunable later without rebuilding.
CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_hnsw
    ON rag_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Space-scoped WHERE clauses on every search: B-tree keeps the
-- embedding_space predicate cheap regardless of index choice for distance.
CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_space
    ON rag_chunks USING btree (embedding_space);

-- doc_type equality filter used by metadata-filtered retrieval.
CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc_type
    ON rag_chunks USING btree (doc_type);

-- GIN over JSONB metadata supports containment (@>) metadata predicates.
CREATE INDEX IF NOT EXISTS idx_rag_chunks_metadata_gin
    ON rag_chunks USING gin ("metadata");

-- ── Permissions ────────────────────────────────────────────────────────────
-- Reader role: SELECT only. Writes flow through the admin engine.
-- Idempotent: GRANT is a no-op when already granted.
GRANT SELECT ON TABLE rag_chunks TO datalens_reader;
