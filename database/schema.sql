-- 1. Foreign Keys aur Concurrency (WAL mode) ON karna
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 5000;

-- 2. USERS TABLE (Login & 3 Roles: Administrator, Operator, Reviewer)
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('Administrator', 'Operator', 'Reviewer')),
    password_hash TEXT NOT NULL,
    is_active INTEGER DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

-- 3. CASES TABLE (Har officer sirf apne permitted cases dekhega)
CREATE TABLE IF NOT EXISTS cases (
    case_uuid TEXT PRIMARY KEY,
    case_number TEXT UNIQUE NOT NULL,
    owner_user_id TEXT NOT NULL,
    case_type TEXT NOT NULL CHECK (case_type IN ('MissingPerson', 'UnidentifiedBody', 'Investigation', 'ResearchSynthetic')),
    status TEXT DEFAULT 'Open' CHECK (status IN ('Open', 'UnderReview', 'Closed', 'Archived')),
    sanitised_desc_text TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (owner_user_id) REFERENCES users(user_id) ON DELETE RESTRICT
);

-- 4. PERSONS TABLE (Ek case mein multiple persons ho sakte hain)
CREATE TABLE IF NOT EXISTS persons (
    person_uuid TEXT PRIMARY KEY,
    case_uuid TEXT NOT NULL,
    full_name_encrypted BLOB,
    fathers_name_encrypted BLOB,
    has_external_fp INTEGER DEFAULT 0 CHECK (has_external_fp IN (0, 1)),
    has_external_iris INTEGER DEFAULT 0 CHECK (has_external_iris IN (0, 1)),
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (case_uuid) REFERENCES cases(case_uuid) ON DELETE CASCADE
);

-- 5. IMAGE RECORDS TABLE (Har person ki ~10 multi-view photos aur hashes)
CREATE TABLE IF NOT EXISTS image_records (
    image_uuid TEXT PRIMARY KEY,
    person_uuid TEXT NOT NULL,
    view_label TEXT NOT NULL CHECK (view_label IN ('Frontal', 'Left_Profile', 'Right_Profile', 'Oblique', 'Sketch', 'Unknown')),
    raw_sha256_hash TEXT UNIQUE NOT NULL,
    phash TEXT,
    uuid_storage_path TEXT NOT NULL,
    exif_stripped_flag INTEGER DEFAULT 1 CHECK (exif_stripped_flag IN (0, 1)),
    quality_bin TEXT CHECK (quality_bin IN ('Good', 'Fair', 'Poor')),
    quality_score REAL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (person_uuid) REFERENCES persons(person_uuid) ON DELETE CASCADE
);

-- 6. FACE VECTORS TABLE (512-d embeddings store karne ke liye - Batch 2 mein use hoga)
CREATE TABLE IF NOT EXISTS face_vectors (
    vector_id TEXT PRIMARY KEY,
    person_uuid TEXT NOT NULL,
    image_uuid TEXT NOT NULL,
    view_label TEXT NOT NULL CHECK (view_label IN ('Frontal', 'Left_Profile', 'Right_Profile', 'Oblique', 'Unknown')),
    quality_score REAL NOT NULL,
    embedding BLOB NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (person_uuid) REFERENCES persons(person_uuid) ON DELETE CASCADE,
    FOREIGN KEY (image_uuid) REFERENCES image_records(image_uuid) ON DELETE CASCADE
);

-- 7. SEARCH LOG TABLE (HITL Confirm / Dismiss decisions record karne ke liye)
CREATE TABLE IF NOT EXISTS search_log (
    log_id TEXT PRIMARY KEY,
    query_uuid TEXT NOT NULL,
    user_id TEXT NOT NULL,
    matched_person_uuid TEXT,
    similarity_score REAL,
    hitl_decision TEXT CHECK (hitl_decision IN ('Confirm Lead', 'Dismiss', 'Uncertain')),
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE RESTRICT,
    FOREIGN KEY (matched_person_uuid) REFERENCES persons(person_uuid) ON DELETE SET NULL
);

-- 8. INDEXES (Fast searching ke liye)
CREATE INDEX IF NOT EXISTS idx_cases_owner ON cases(owner_user_id);
CREATE INDEX IF NOT EXISTS idx_persons_case ON persons(case_uuid);
CREATE INDEX IF NOT EXISTS idx_images_person ON image_records(person_uuid);
CREATE INDEX IF NOT EXISTS idx_vectors_person ON face_vectors(person_uuid);
