-- Stage 4: Enable pgvector extension on initial database creation.
-- This script runs automatically when the PostgreSQL container first initialises
-- the database (via /docker-entrypoint-initdb.d/).
-- Application schema migrations belong to Stage 5.

CREATE EXTENSION IF NOT EXISTS vector;
