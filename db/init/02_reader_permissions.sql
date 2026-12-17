-- Stage 5: Reader role permissions for the DataLens read-only SQL engine.
--
-- This script is applied AFTER the reader role has been created by
-- apply_db_scripts.sh (which injects the password from the environment).
-- It is safe to run multiple times (idempotent).
--
-- What this script does:
--   1. Restricts PUBLIC from creating objects in the public schema.
--   2. Grants CONNECT on the database to the reader role.
--   3. Grants USAGE on the public schema to the reader role.
--   4. Grants SELECT on the 11 Chinook tables to the reader role.
--   5. Sets default privileges so future tables created by the admin role
--      are automatically SELECT-accessible to the reader role.
--
-- The reader role receives NO INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES,
-- TRIGGER, CREATE, or TEMPORARY privileges.

-- 1. Restrict PUBLIC schema creation (defence-in-depth)
REVOKE CREATE ON SCHEMA public FROM PUBLIC;

-- 2. Connect privilege (the role must be able to reach the database)
GRANT CONNECT ON DATABASE datalens TO datalens_reader;

-- 3. Schema traversal
GRANT USAGE ON SCHEMA public TO datalens_reader;

-- 4. SELECT on the 11 Chinook tables explicitly
--    Using IF EXISTS guards so this is safe before the schema script runs,
--    though in practice apply_db_scripts.sh runs the schema first.
DO $$
DECLARE
    tbl TEXT;
    chinook_tables TEXT[] := ARRAY[
        'artist', 'album', 'track', 'genre', 'mediatype',
        'playlist', 'playlisttrack', 'employee', 'customer',
        'invoice', 'invoiceline'
    ];
BEGIN
    FOREACH tbl IN ARRAY chinook_tables LOOP
        IF EXISTS (
            SELECT 1 FROM information_schema.tables
            WHERE table_schema = 'public' AND table_name = tbl
        ) THEN
            EXECUTE format('GRANT SELECT ON TABLE public.%I TO datalens_reader', tbl);
        END IF;
    END LOOP;
END
$$;

-- 5. Default privileges: tables the admin creates in future automatically
--    get SELECT for the reader.  The GRANT is scoped to the admin user so
--    only tables that datalens_user creates are covered.
ALTER DEFAULT PRIVILEGES FOR ROLE datalens_user IN SCHEMA public
    GRANT SELECT ON TABLES TO datalens_reader;
