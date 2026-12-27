-- PostgreSQL + pgvector Reference DDL (Server Mode: Mode B)
-- Aligned with Consolidated Baseline Design v6.0 (Sections 3.1, 3.2, 4.1, 4.2)

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS users (
    user_id VARCHAR(64) PRIMARY KEY,
    role VARCHAR(32) NOT NULL CHECK (role IN ('Administrator', 'Operator', 'Reviewer')),
    password_hash VARCHAR(255) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS cases (
    case_uuid UUID PRIMARY KEY,
    case_number VARCHAR(64) UNIQUE NOT NULL,
    owner_user_id VARCHAR(64) NOT NULL REFERENCES users(user_id),
    case_type VARCHAR(32) NOT NULL CHECK (
        case_type IN ('MissingPerson', 'UnidentifiedBody', 'Investigation', 'ResearchSynthetic')
    ),
    sanitised_desc_text TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_cases_owner ON cases(owner_user_id);

CREATE TABLE IF NOT EXISTS case_assignments (
    case_uuid UUID NOT NULL REFERENCES cases(case_uuid) ON DELETE CASCADE,
    user_id VARCHAR(64) NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    assigned_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (case_uuid, user_id)
);

CREATE INDEX IF NOT EXISTS idx_case_assignments_user ON case_assignments(user_id);

CREATE TABLE IF NOT EXISTS persons (
    person_uuid UUID PRIMARY KEY,
    case_uuid UUID NOT NULL REFERENCES cases(case_uuid) ON DELETE CASCADE,
    full_name_encrypted BYTEA,
    has_external_fp BOOLEAN NOT NULL DEFAULT FALSE,
    has_external_iris BOOLEAN NOT NULL DEFAULT FALSE,
    is_redacted BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_persons_case ON persons(case_uuid);

CREATE TABLE IF NOT EXISTS image_records (
    image_uuid UUID PRIMARY KEY,
    person_uuid UUID NOT NULL REFERENCES persons(person_uuid) ON DELETE CASCADE,
    view_label VARCHAR(32) NOT NULL CHECK (
        view_label IN ('Frontal', 'Left_Profile', 'Right_Profile', 'Oblique', 'Sketch', 'Unknown')
    ),
    phash VARCHAR(64),
    raw_sha256_hash CHAR(64) NOT NULL,
    quality_bin VARCHAR(16) NOT NULL CHECK (quality_bin IN ('Good', 'Fair', 'Poor')),
    quality_score DOUBLE PRECISION,
    metrics_json TEXT,
    original_rel_path TEXT,
    derivative_rel_path TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_image_records_person ON image_records(person_uuid);

CREATE TABLE IF NOT EXISTS face_vectors (
    vector_id UUID PRIMARY KEY,
    person_uuid UUID NOT NULL REFERENCES persons(person_uuid) ON DELETE CASCADE,
    image_uuid UUID NOT NULL,
    view_label VARCHAR(32) NOT NULL CHECK (
        view_label IN ('Frontal', 'Left_Profile', 'Right_Profile', 'Oblique', 'Unknown')
    ),
    quality_score DOUBLE PRECISION NOT NULL,
    quality_bin VARCHAR(16) NOT NULL DEFAULT 'Good' CHECK (quality_bin IN ('Good', 'Fair')),
    embedding vector(512) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_face_vectors_person ON face_vectors(person_uuid);
CREATE INDEX IF NOT EXISTS idx_face_vectors_image ON face_vectors(image_uuid);
CREATE INDEX IF NOT EXISTS idx_face_vectors_hnsw
    ON face_vectors USING hnsw (embedding vector_cosine_ops)
    WITH (m = 32, ef_construction = 128);

CREATE TABLE IF NOT EXISTS search_log (
    log_id UUID PRIMARY KEY,
    query_uuid UUID NOT NULL,
    user_id VARCHAR(64) NOT NULL REFERENCES users(user_id),
    matched_person_uuid UUID REFERENCES persons(person_uuid) ON DELETE SET NULL,
    similarity_score DOUBLE PRECISION,
    hitl_decision VARCHAR(16) CHECK (hitl_decision IN ('Confirm', 'Dismiss', 'Uncertain')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_search_log_query ON search_log(query_uuid);
CREATE INDEX IF NOT EXISTS idx_search_log_user ON search_log(user_id);
