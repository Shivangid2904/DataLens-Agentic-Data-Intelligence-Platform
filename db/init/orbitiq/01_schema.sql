-- Stage 13: OrbitIQ schema — space mission intelligence.
-- Applied to the dedicated `orbitiq` database by db/init/05_orbitiq_setup.sh
-- (fresh volumes) or scripts/setup_orbitiq_db.sh (existing volumes).
-- Idempotent: CREATE TABLE IF NOT EXISTS throughout.
--
-- Source data: the OrbitIQ Space Mission Intelligence Platform project
-- (data/orbitiq/space_missions_cleaned.csv — 4,323 real launch records,
-- 1957–2020, derived from the public Space Mission dataset).
--
-- Table roles:
--   organizations   — launch organizations/agencies (SpaceX, NASA, ISRO, …)
--   launch_sites    — launch locations (name + country)
--   missions        — one row per launch/mission attempt (fact table)
--   organization_mri— derived per-organization Mission Reliability Index
--                     (populated by scripts/load_orbitiq_data.py)

-- ── organizations ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS organizations (
    organization_id SERIAL PRIMARY KEY,
    name            VARCHAR(255) NOT NULL UNIQUE
);

-- ── launch_sites ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS launch_sites (
    launch_site_id SERIAL PRIMARY KEY,
    name           VARCHAR(500) NOT NULL UNIQUE,
    country        VARCHAR(100) NOT NULL
);

-- ── missions ─────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS missions (
    mission_id          SERIAL PRIMARY KEY,
    organization_id     INTEGER NOT NULL REFERENCES organizations (organization_id),
    launch_site_id      INTEGER NOT NULL REFERENCES launch_sites (launch_site_id),
    rocket_model        VARCHAR(255),
    rocket_status       VARCHAR(50),
    payload_name        VARCHAR(500),
    mission_status      VARCHAR(50) NOT NULL,
    is_success          SMALLINT NOT NULL CHECK (is_success IN (0, 1)),
    cost_usd_millions   NUMERIC(12, 2),
    launch_datetime     TIMESTAMPTZ NOT NULL,
    launch_year         INTEGER NOT NULL,
    launch_month        INTEGER NOT NULL,
    launch_decade       VARCHAR(10) NOT NULL
);

-- ── organization_mri ─────────────────────────────────────────────────────────
-- Mission Reliability Index (MRI) — derived metric, one row per organization.
--
-- VERIFIED (OrbitIQ README): MRI = 0.70 × Success Rate
--                                + 0.20 × Launch Volume Score
--                                + 0.10 × Operational Longevity Score
--
-- PROVISIONAL normalisation (the original project does not define the
-- sub-score scales — documented as provisional pending confirmation):
--   success_rate        = successful_launches / total_launches        (0–1)
--   launch_volume_score = total_launches / max(total_launches)         (0–1)
--   longevity_score     = operational_years / max(operational_years)   (0–1)
--   operational_years   = last_launch_year - first_launch_year + 1
--   mri                 = 0.70*success_rate + 0.20*volume + 0.10*longevity
CREATE TABLE IF NOT EXISTS organization_mri (
    organization_id      INTEGER PRIMARY KEY REFERENCES organizations (organization_id),
    organization_name    VARCHAR(255) NOT NULL,
    total_launches       INTEGER NOT NULL,
    successful_launches  INTEGER NOT NULL,
    failed_launches      INTEGER NOT NULL,
    success_rate         NUMERIC(7, 4) NOT NULL,
    launch_volume_score  NUMERIC(7, 4) NOT NULL,
    longevity_score      NUMERIC(7, 4) NOT NULL,
    operational_years    INTEGER NOT NULL,
    first_launch_year    INTEGER NOT NULL,
    last_launch_year     INTEGER NOT NULL,
    mri                  NUMERIC(7, 4) NOT NULL
);

-- ── Indexes ──────────────────────────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_missions_organization ON missions (organization_id);
CREATE INDEX IF NOT EXISTS idx_missions_launch_site  ON missions (launch_site_id);
CREATE INDEX IF NOT EXISTS idx_missions_launch_year  ON missions (launch_year);
CREATE INDEX IF NOT EXISTS idx_missions_decade       ON missions (launch_decade);
CREATE INDEX IF NOT EXISTS idx_missions_status       ON missions (mission_status);
CREATE INDEX IF NOT EXISTS idx_missions_success      ON missions (is_success);
CREATE INDEX IF NOT EXISTS idx_missions_cost         ON missions (cost_usd_millions);
CREATE INDEX IF NOT EXISTS idx_organization_mri_mri  ON organization_mri (mri DESC);
