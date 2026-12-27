-- SQLCipher / SQLite Reference DDL (Local Mode: Mode A)
-- Uses WAL mode, busy_timeout, foreign keys, UUIDv4 primary keys, and float32 512-d BLOBs

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    role TEXT NOT NULL CHECK (role IN ('Administrator', 'Operator', 'Reviewer')),
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS cases (
    case_uuid TEXT PRIMARY KEY,
    case_number TEXT UNIQUE NOT NULL,
    owner_user_id TEXT NOT NULL REFERENCES users(user_id),
    case_type TEXT NOT NULL CHECK (
        case_type IN ('MissingPerson', 'UnidentifiedBody', 'Investigation', 'ResearchSynthetic')
    ),
    sanitised_desc_text TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_cases_owner ON cases(owner_user_id);

CREATE TABLE IF NOT EXISTS case_assignments (
    case_uuid TEXT NOT NULL REFERENCES cases(case_uuid) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    assigned_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (case_uuid, user_id)
);

CREATE INDEX IF NOT EXISTS idx_case_assignments_user ON case_assignments(user_id);

CREATE TABLE IF NOT EXISTS persons (
    person_uuid TEXT PRIMARY KEY,
    case_uuid TEXT NOT NULL REFERENCES cases(case_uuid) ON DELETE CASCADE,
    full_name_encrypted BLOB,
    has_external_fp INTEGER NOT NULL DEFAULT 0 CHECK (has_external_fp IN (0, 1)),
    has_external_iris INTEGER NOT NULL DEFAULT 0 CHECK (has_external_iris IN (0, 1)),
    is_redacted INTEGER NOT NULL DEFAULT 0 CHECK (is_redacted IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_persons_case ON persons(case_uuid);

CREATE TABLE IF NOT EXISTS image_records (
    image_uuid TEXT PRIMARY KEY,
    person_uuid TEXT NOT NULL REFERENCES persons(person_uuid) ON DELETE CASCADE,
    view_label TEXT NOT NULL CHECK (
        view_label IN ('Frontal', 'Left_Profile', 'Right_Profile', 'Oblique', 'Sketch', 'Unknown')
    ),
    phash TEXT,
    raw_sha256_hash TEXT NOT NULL,
    quality_bin TEXT NOT NULL CHECK (quality_bin IN ('Good', 'Fair', 'Poor')),
    quality_score REAL,
    metrics_json TEXT,
    original_rel_path TEXT,
    derivative_rel_path TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_image_records_person ON image_records(person_uuid);

CREATE TABLE IF NOT EXISTS face_vectors (
    vector_id TEXT PRIMARY KEY,
    faiss_id INTEGER UNIQUE NOT NULL,
    person_uuid TEXT NOT NULL REFERENCES persons(person_uuid) ON DELETE CASCADE,
    image_uuid TEXT NOT NULL,
    view_label TEXT NOT NULL CHECK (
        view_label IN ('Frontal', 'Left_Profile', 'Right_Profile', 'Oblique', 'Unknown')
    ),
    quality_score REAL NOT NULL,
    quality_bin TEXT NOT NULL DEFAULT 'Good' CHECK (quality_bin IN ('Good', 'Fair')),
    embedding BLOB NOT NULL CHECK (length(embedding) = 2048),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_face_vectors_person ON face_vectors(person_uuid);
CREATE INDEX IF NOT EXISTS idx_face_vectors_image ON face_vectors(image_uuid);
CREATE INDEX IF NOT EXISTS idx_face_vectors_faiss_id ON face_vectors(faiss_id);

CREATE TABLE IF NOT EXISTS index_metadata (
    meta_key TEXT PRIMARY KEY,
    meta_value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS search_log (
    log_id TEXT PRIMARY KEY,
    query_uuid TEXT NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    matched_person_uuid TEXT REFERENCES persons(person_uuid) ON DELETE SET NULL,
    similarity_score REAL,
    hitl_decision TEXT CHECK (hitl_decision IN ('Confirm', 'Dismiss', 'Uncertain')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_search_log_query ON search_log(query_uuid);
CREATE INDEX IF NOT EXISTS idx_search_log_user ON search_log(user_id);
