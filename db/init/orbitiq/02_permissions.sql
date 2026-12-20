-- Stage 13: OrbitIQ reader permissions.
-- Applied to the `orbitiq` database by db/init/05_orbitiq_setup.sh
-- (fresh volumes) or scripts/setup_orbitiq_db.sh (existing volumes).
-- Idempotent. Mirrors db/init/02_reader_permissions.sql for the second
-- database: SELECT-only access for datalens_reader, no write privileges.

-- 1. Restrict PUBLIC schema creation (defence-in-depth)
REVOKE CREATE ON SCHEMA public FROM PUBLIC;

-- 2. Connect privilege
GRANT CONNECT ON DATABASE orbitiq TO datalens_reader;

-- 3. Schema traversal
GRANT USAGE ON SCHEMA public TO datalens_reader;

-- 4. SELECT on the OrbitIQ tables (guarded so it is safe before data load)
DO $$
DECLARE
    tbl TEXT;
    orbitiq_tables TEXT[] := ARRAY[
        'organizations', 'launch_sites', 'missions', 'organization_mri'
    ];
BEGIN
    FOREACH tbl IN ARRAY orbitiq_tables LOOP
        IF EXISTS (
            SELECT 1 FROM information_schema.tables
            WHERE table_schema = 'public' AND table_name = tbl
        ) THEN
            EXECUTE format('GRANT SELECT ON TABLE public.%I TO datalens_reader', tbl);
        END IF;
    END LOOP;
END
$$;

-- 5. SELECT on the pgvector retrieval table created by 04_rag_pgvector_schema.sql
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = 'rag_chunks'
    ) THEN
        GRANT SELECT ON TABLE public.rag_chunks TO datalens_reader;
    END IF;
END
$$;

-- 6. Default privileges: tables the connecting admin role creates in future
--    automatically get SELECT for the reader. CURRENT_USER resolves to the
--    POSTGRES_USER role the init script runs as, so this is correct for any
--    admin role name (datalens_user, postgres, ...).
ALTER DEFAULT PRIVILEGES FOR ROLE CURRENT_USER IN SCHEMA public
    GRANT SELECT ON TABLES TO datalens_reader;
