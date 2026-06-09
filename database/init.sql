-- =============================================================================
-- PHASE 8 — init.sql  (PostgreSQL Schema + Seed Data)
-- =============================================================================
-- Run this to initialize the database from scratch:
--   psql -U postgres -f database/init.sql
-- Or with Docker:
--   docker exec -it fakenews_db psql -U fakenews -f /docker-entrypoint-initdb.d/init.sql
-- =============================================================================

-- Create database (run as superuser)
-- CREATE DATABASE fakenews_db;
-- CREATE USER fakenews WITH PASSWORD 'fakenews';
-- GRANT ALL PRIVILEGES ON DATABASE fakenews_db TO fakenews;

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- =============================================================================
-- USERS TABLE
-- =============================================================================
CREATE TABLE IF NOT EXISTS users (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    username        VARCHAR(50)  UNIQUE NOT NULL,
    email           VARCHAR(255) UNIQUE NOT NULL,
    hashed_password VARCHAR(255) NOT NULL,
    is_active       BOOLEAN DEFAULT TRUE,
    is_admin        BOOLEAN DEFAULT FALSE,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS ix_users_username ON users(username);
CREATE INDEX IF NOT EXISTS ix_users_email    ON users(email);

-- =============================================================================
-- PREDICTIONS TABLE
-- =============================================================================
CREATE TABLE IF NOT EXISTS predictions (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id             UUID REFERENCES users(id) ON DELETE SET NULL,

    -- Input
    text_content        TEXT NOT NULL,
    source_url          VARCHAR(2048),

    -- Final result
    final_score         FLOAT NOT NULL,
    final_verdict       VARCHAR(20) NOT NULL,
    is_fake             BOOLEAN NOT NULL,
    confidence          FLOAT NOT NULL,

    -- Individual signal scores
    ml_score            FLOAT,
    bert_score          FLOAT,
    baseline_score      FLOAT,
    fact_check_score    FLOAT,
    source_score        FLOAT,

    -- Source info
    source_domain       VARCHAR(255),
    source_verdict      VARCHAR(50),

    -- Metadata
    processing_time_ms  FLOAT,
    explanation         TEXT,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_predictions_created_at ON predictions(created_at);
CREATE INDEX IF NOT EXISTS ix_predictions_verdict    ON predictions(final_verdict);
CREATE INDEX IF NOT EXISTS ix_predictions_user_id    ON predictions(user_id);
CREATE INDEX IF NOT EXISTS ix_predictions_is_fake    ON predictions(is_fake);

-- =============================================================================
-- FACT CHECKS TABLE
-- =============================================================================
CREATE TABLE IF NOT EXISTS fact_checks (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    prediction_id       UUID NOT NULL REFERENCES predictions(id) ON DELETE CASCADE,

    verdict_summary     VARCHAR(50) NOT NULL,
    fact_trust_score    FLOAT NOT NULL,
    claims_analyzed     INTEGER DEFAULT 0,
    claims_supported    INTEGER DEFAULT 0,
    claims_partial      INTEGER DEFAULT 0,
    claims_not_found    INTEGER DEFAULT 0,
    claims_contradicted INTEGER DEFAULT 0,
    evidence_urls       JSONB,
    processing_time_ms  FLOAT,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

-- =============================================================================
-- CLAIM RESULTS TABLE
-- =============================================================================
CREATE TABLE IF NOT EXISTS claim_results (
    id                 UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    fact_check_id      UUID NOT NULL REFERENCES fact_checks(id) ON DELETE CASCADE,

    claim_text         TEXT NOT NULL,
    verdict            VARCHAR(20) NOT NULL,
    similarity_score   FLOAT,
    trust_contribution FLOAT,
    fact_check_rating  VARCHAR(100),
    best_evidence_url  VARCHAR(2048),
    best_evidence_src  VARCHAR(50),
    explanation        TEXT
);

-- =============================================================================
-- SOURCE RECORDS TABLE
-- =============================================================================
CREATE TABLE IF NOT EXISTS source_records (
    id           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    domain       VARCHAR(255) UNIQUE NOT NULL,
    score        FLOAT NOT NULL,
    tier         INTEGER,
    label        VARCHAR(255),
    verdict      VARCHAR(50),
    in_database  BOOLEAN DEFAULT FALSE,
    lookup_count INTEGER DEFAULT 0,
    created_at   TIMESTAMPTZ DEFAULT NOW(),
    updated_at   TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS ix_source_records_domain ON source_records(domain);

-- =============================================================================
-- ANALYTICS VIEW (for Phase 9 dashboard)
-- =============================================================================
CREATE OR REPLACE VIEW prediction_stats AS
SELECT
    DATE_TRUNC('day', created_at) AS day,
    COUNT(*)                       AS total_predictions,
    SUM(CASE WHEN is_fake THEN 1 ELSE 0 END) AS fake_count,
    SUM(CASE WHEN NOT is_fake THEN 1 ELSE 0 END) AS real_count,
    AVG(final_score)               AS avg_score,
    AVG(confidence)                AS avg_confidence,
    AVG(processing_time_ms)        AS avg_processing_ms
FROM predictions
GROUP BY DATE_TRUNC('day', created_at)
ORDER BY day DESC;

-- =============================================================================
-- SEED DATA — Default admin user (password: admin123)
-- Change password immediately in production!
-- =============================================================================
INSERT INTO users (username, email, hashed_password, is_admin)
VALUES (
    'admin',
    'admin@fakenewsdetector.ai',
    '$2b$12$EixZaYVK1fsbw1ZfbX3OXePaWxn96p36WQoeG6Lruj3vjPGga31lW',  -- "secret"
    TRUE
) ON CONFLICT DO NOTHING;
