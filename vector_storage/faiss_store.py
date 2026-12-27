"""Mode A Local Vector Store: SQLCipher (AES-256, WAL) + FAISS IndexHNSWFlat.

Implements:
- Encrypted relational persistence in SQLCipher WAL mode with busy_timeout
- AES-256-GCM encrypted HNSW index persistence with atomic temp-file swap
- Startup index/DB reconciliation and compaction rebuild on delete
- Strict RBAC + row-level ACL scoping during HNSW graph search
- Exact vectorized fallback for small authorized subsets (<= 256 vectors)
- External append-only HMAC-SHA256 audit logging and DPDP/BSA atomic erasure
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import faiss
import numpy as np
import sqlcipher3
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .audit import AuditEntry, HMACAuditLogger
from .base import (
    BaseVectorStore,
    aggregate_person_matches,
    delete_vault_files,
    require_erase_role,
    require_write_role,
)
from .config import LocalStorageConfig
from .exceptions import (
    AuthorizationError,
    DuplicateVectorError,
    RecordNotFoundError,
    StorageCorruptionError,
    ValidationError,
)
from .keyring_store import KeyProvider, OSKeyringProvider
from .models import (
    ActorContext,
    CaseType,
    DeleteResult,
    ErasureReceipt,
    HITLDecision,
    QualityBin,
    Role,
    SearchQuery,
    SearchResponse,
    VectorAddRequest,
    VectorHit,
    VectorRecord,
    ViewLabel,
)
from .validation import (
    validate_add_request,
    validate_and_normalize_embedding,
    validate_uuid,
)

_INDEX_AAD = b"forensic-faiss-hnsw-v1"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_SQLITE_SCHEMA_STATEMENTS = (
    "PRAGMA foreign_keys = ON;",
    """
    CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY,
        role TEXT NOT NULL CHECK (role IN ('Administrator', 'Operator', 'Reviewer')),
        password_hash TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
    );
    """,
    """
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
    """,
    "CREATE INDEX IF NOT EXISTS idx_cases_owner ON cases(owner_user_id);",
    """
    CREATE TABLE IF NOT EXISTS case_assignments (
        case_uuid TEXT NOT NULL REFERENCES cases(case_uuid) ON DELETE CASCADE,
        user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        assigned_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
        PRIMARY KEY (case_uuid, user_id)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_case_assignments_user ON case_assignments(user_id);",
    """
    CREATE TABLE IF NOT EXISTS persons (
        person_uuid TEXT PRIMARY KEY,
        case_uuid TEXT NOT NULL REFERENCES cases(case_uuid) ON DELETE CASCADE,
        full_name_encrypted BLOB,
        has_external_fp INTEGER NOT NULL DEFAULT 0 CHECK (has_external_fp IN (0, 1)),
        has_external_iris INTEGER NOT NULL DEFAULT 0 CHECK (has_external_iris IN (0, 1)),
        is_redacted INTEGER NOT NULL DEFAULT 0 CHECK (is_redacted IN (0, 1)),
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_persons_case ON persons(case_uuid);",
    """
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
    """,
    "CREATE INDEX IF NOT EXISTS idx_image_records_person ON image_records(person_uuid);",
    """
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
    """,
    "CREATE INDEX IF NOT EXISTS idx_face_vectors_person ON face_vectors(person_uuid);",
    "CREATE INDEX IF NOT EXISTS idx_face_vectors_image ON face_vectors(image_uuid);",
    "CREATE INDEX IF NOT EXISTS idx_face_vectors_faiss_id ON face_vectors(faiss_id);",
    """
    CREATE TABLE IF NOT EXISTS index_metadata (
        meta_key TEXT PRIMARY KEY,
        meta_value TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS search_log (
        log_id TEXT PRIMARY KEY,
        query_uuid TEXT NOT NULL,
        user_id TEXT NOT NULL REFERENCES users(user_id),
        matched_person_uuid TEXT REFERENCES persons(person_uuid) ON DELETE SET NULL,
        similarity_score REAL,
        hitl_decision TEXT CHECK (hitl_decision IN ('Confirm', 'Dismiss', 'Uncertain')),
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_search_log_query ON search_log(query_uuid);",
    "CREATE INDEX IF NOT EXISTS idx_search_log_user ON search_log(user_id);",
)


_SQL_SELECT_DELETE_BY_VECTORS = (
    "SELECT fv.vector_id, p.case_uuid "
    "FROM face_vectors fv "
    "JOIN persons p ON p.person_uuid = fv.person_uuid "
    "WHERE fv.vector_id IN (SELECT value FROM json_each(?));"
)
_SQL_SELECT_DELETE_BY_IMAGE = (
    "SELECT fv.vector_id, p.case_uuid "
    "FROM face_vectors fv "
    "JOIN persons p ON p.person_uuid = fv.person_uuid "
    "WHERE fv.image_uuid = ?;"
)
_SQL_SELECT_DELETE_BY_PERSON = (
    "SELECT fv.vector_id, p.case_uuid "
    "FROM face_vectors fv "
    "JOIN persons p ON p.person_uuid = fv.person_uuid "
    "WHERE fv.person_uuid = ?;"
)
_SQL_SELECT_DELETE_BY_CASE = (
    "SELECT fv.vector_id, p.case_uuid "
    "FROM face_vectors fv "
    "JOIN persons p ON p.person_uuid = fv.person_uuid "
    "WHERE p.case_uuid = ?;"
)


class FaissVectorStore(BaseVectorStore):
    """Local Mode vector store combining SQLCipher/SQLite WAL and FAISS IndexHNSWFlat."""

    def __init__(
        self,
        config: LocalStorageConfig,
        *,
        key_provider: KeyProvider | None = None,
    ) -> None:
        self.config = config
        self.config.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._key_provider = key_provider or OSKeyringProvider(config.keyring_service_name)

        self._db_key = (
            self._key_provider.get_or_create_secret("sqlcipher_db_key", num_bytes=32)
            if config.use_sqlcipher
            else b""
        )
        self._index_key = (
            self._key_provider.get_or_create_secret("faiss_index_key", num_bytes=32)
            if config.encrypt_faiss_index
            else b""
        )
        hmac_key = self._key_provider.get_or_create_secret("audit_hmac_key", num_bytes=32)
        self._audit = HMACAuditLogger(config.audit_log_path, hmac_key)

        self._conn = self._open_connection()
        self._init_schema()
        self._index: faiss.IndexHNSWFlat = self._load_or_rebuild_index()

    def _open_connection(self) -> Any:
        if self.config.use_sqlcipher:
            conn = sqlcipher3.connect(
                str(self.config.db_path),
                check_same_thread=False,
                isolation_level=None,
            )
            hex_key = self._db_key.hex()
            if not _HEX64_RE.fullmatch(hex_key):
                conn.close()
                raise StorageCorruptionError("Invalid SQLCipher key format")
            try:
                conn.execute(f"PRAGMA key = \"x'{hex_key}'\";")
                conn.execute("SELECT count(*) FROM sqlite_master;").fetchone()
            except Exception as exc:
                conn.close()
                raise StorageCorruptionError(
                    "Failed to unlock SQLCipher database (wrong key or corrupt DB)"
                ) from exc
        else:
            conn = sqlite3.connect(
                str(self.config.db_path),
                check_same_thread=False,
                isolation_level=None,
            )

        conn.row_factory = sqlcipher3.Row if self.config.use_sqlcipher else sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute(f"PRAGMA busy_timeout = {int(self.config.busy_timeout_ms)};")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            for stmt in _SQLITE_SCHEMA_STATEMENTS:
                self._conn.execute(stmt)

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._conn
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def _new_hnsw_index(self) -> faiss.IndexHNSWFlat:
        idx = faiss.IndexHNSWFlat(
            self.config.hnsw.dimension,
            self.config.hnsw.m,
            faiss.METRIC_INNER_PRODUCT,
        )
        idx.hnsw.efConstruction = self.config.hnsw.ef_construction
        idx.hnsw.efSearch = self.config.hnsw.ef_search
        return idx

    def _save_index_atomic(self, index: faiss.IndexHNSWFlat) -> None:
        raw_bytes = faiss.serialize_index(index).tobytes()
        if self.config.encrypt_faiss_index:
            nonce = os.urandom(12)
            ciphertext = AESGCM(self._index_key).encrypt(nonce, raw_bytes, _INDEX_AAD)
            payload = nonce + ciphertext
        else:
            payload = raw_bytes

        target = self.config.index_path
        fd, tmp_name = tempfile.mkstemp(
            prefix=".tmp_faiss_",
            suffix=".part",
            dir=str(target.parent),
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    def _read_index_from_disk(self) -> faiss.IndexHNSWFlat:
        payload = self.config.index_path.read_bytes()
        if self.config.encrypt_faiss_index:
            if len(payload) < 28:
                raise StorageCorruptionError("Encrypted FAISS index file is truncated")
            nonce, ciphertext = payload[:12], payload[12:]
            try:
                raw_bytes = AESGCM(self._index_key).decrypt(nonce, ciphertext, _INDEX_AAD)
            except Exception as exc:
                raise StorageCorruptionError(
                    "Failed to decrypt or authenticate FAISS index file"
                ) from exc
        else:
            raw_bytes = payload

        arr = np.frombuffer(raw_bytes, dtype="uint8")
        index = faiss.deserialize_index(arr)
        if not isinstance(index, faiss.IndexHNSWFlat):
            raise StorageCorruptionError(
                f"Expected IndexHNSWFlat, got {type(index).__name__}"
            )
        index.hnsw.efConstruction = self.config.hnsw.ef_construction
        index.hnsw.efSearch = self.config.hnsw.ef_search
        return index

    def _load_or_rebuild_index(self) -> faiss.IndexHNSWFlat:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt, COALESCE(MAX(faiss_id), -1) AS max_id FROM face_vectors;"
        ).fetchone()
        active_count = int(row["cnt"])
        max_faiss_id = int(row["max_id"])
        meta_row = self._conn.execute(
            "SELECT meta_value FROM index_metadata WHERE meta_key = 'index_ntotal';"
        ).fetchone()
        expected_ntotal = int(meta_row["meta_value"]) if meta_row is not None else -1

        if self.config.index_path.exists() and expected_ntotal >= 0:
            index = self._read_index_from_disk()
            if (
                index.ntotal == expected_ntotal
                and active_count <= index.ntotal
                and max_faiss_id < index.ntotal
            ):
                return index

        return self.rebuild_index(log_event=False)

    def _next_faiss_id(self) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(faiss_id), -1) AS max_id FROM face_vectors;"
        ).fetchone()
        next_in_db = int(row["max_id"]) + 1
        return max(next_in_db, int(self._index.ntotal))

    def _set_index_ntotal_meta(self, ntotal: int) -> None:
        self._conn.execute(
            """
            INSERT INTO index_metadata (meta_key, meta_value)
            VALUES ('index_ntotal', ?)
            ON CONFLICT(meta_key) DO UPDATE SET meta_value = excluded.meta_value;
            """,
            (str(ntotal),),
        )

    def _is_case_authorized(self, case_uuid: str, actor: ActorContext) -> bool:
        row = self._conn.execute(
            """
            SELECT 1 FROM cases c
            WHERE c.case_uuid = ?
              AND (
                  c.owner_user_id = ?
                  OR EXISTS (
                      SELECT 1 FROM case_assignments ca
                      WHERE ca.case_uuid = c.case_uuid AND ca.user_id = ?
                  )
              )
            LIMIT 1;
            """,
            (case_uuid, actor.user_id, actor.user_id),
        ).fetchone()
        return row is not None

    def _require_case_access(
        self,
        case_uuid: str,
        actor: ActorContext,
        *,
        allow_admin: bool = False,
    ) -> None:
        if allow_admin and actor.role == Role.ADMINISTRATOR:
            return
        if not self._is_case_authorized(case_uuid, actor):
            raise AuthorizationError(
                f"User '{actor.user_id}' ({actor.role.value}) is not authorized for case {case_uuid}"
            )

    def _get_person_case_uuid(self, person_uuid: str) -> str:
        row = self._conn.execute(
            "SELECT case_uuid FROM persons WHERE person_uuid = ?;",
            (person_uuid,),
        ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"Person {person_uuid} not found")
        return str(row["case_uuid"])

    def register_user(self, *, user_id: str, role: Role, password_hash: str) -> None:
        if not user_id.strip():
            raise ValidationError("user_id must not be empty")
        with self._transaction():
            self._conn.execute(
                """
                INSERT INTO users (user_id, role, password_hash)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    role = excluded.role,
                    password_hash = excluded.password_hash;
                """,
                (user_id, role.value, password_hash),
            )

    def create_case(
        self,
        *,
        case_uuid: str,
        case_number: str,
        owner_user_id: str,
        case_type: CaseType,
        sanitised_desc_text: str | None = None,
    ) -> None:
        case_id = validate_uuid(
            case_uuid, "case_uuid", require_v4=self.config.require_uuidv4
        )
        with self._transaction():
            owner = self._conn.execute(
                "SELECT 1 FROM users WHERE user_id = ?;",
                (owner_user_id,),
            ).fetchone()
            if owner is None:
                raise RecordNotFoundError(f"Owner user '{owner_user_id}' not found")
            self._conn.execute(
                """
                INSERT INTO cases (case_uuid, case_number, owner_user_id, case_type, sanitised_desc_text)
                VALUES (?, ?, ?, ?, ?);
                """,
                (case_id, case_number, owner_user_id, case_type.value, sanitised_desc_text),
            )

    def assign_case(self, *, case_uuid: str, user_id: str, actor: ActorContext) -> None:
        case_id = validate_uuid(
            case_uuid, "case_uuid", require_v4=self.config.require_uuidv4
        )
        require_write_role(actor)
        with self._transaction():
            exists = self._conn.execute(
                "SELECT owner_user_id FROM cases WHERE case_uuid = ?;",
                (case_id,),
            ).fetchone()
            if exists is None:
                raise RecordNotFoundError(f"Case {case_id} not found")
            if actor.role != Role.ADMINISTRATOR and exists["owner_user_id"] != actor.user_id:
                raise AuthorizationError(
                    f"Only case owner or Administrator can assign case {case_id}"
                )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO case_assignments (case_uuid, user_id)
                VALUES (?, ?);
                """,
                (case_id, user_id),
            )

    def register_person(
        self,
        *,
        person_uuid: str,
        case_uuid: str,
        actor: ActorContext,
        full_name_encrypted: bytes | None = None,
        has_external_fp: bool = False,
        has_external_iris: bool = False,
    ) -> None:
        require_write_role(actor)
        person_id = validate_uuid(
            person_uuid, "person_uuid", require_v4=self.config.require_uuidv4
        )
        case_id = validate_uuid(
            case_uuid, "case_uuid", require_v4=self.config.require_uuidv4
        )
        with self._transaction():
            case_row = self._conn.execute(
                "SELECT 1 FROM cases WHERE case_uuid = ?;",
                (case_id,),
            ).fetchone()
            if case_row is None:
                raise RecordNotFoundError(f"Case {case_id} not found")
            self._require_case_access(
                case_id, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
            self._conn.execute(
                """
                INSERT INTO persons (
                    person_uuid, case_uuid, full_name_encrypted, has_external_fp, has_external_iris
                ) VALUES (?, ?, ?, ?, ?);
                """,
                (
                    person_id,
                    case_id,
                    full_name_encrypted,
                    int(has_external_fp),
                    int(has_external_iris),
                ),
            )

    def register_image(
        self,
        *,
        image_uuid: str,
        person_uuid: str,
        view_label: str,
        raw_sha256_hash: str,
        quality_bin: QualityBin,
        actor: ActorContext,
        phash: str | None = None,
        quality_score: float | None = None,
        metrics_json: str | None = None,
        original_rel_path: str | None = None,
        derivative_rel_path: str | None = None,
    ) -> None:
        require_write_role(actor)
        img_id = validate_uuid(
            image_uuid, "image_uuid", require_v4=self.config.require_uuidv4
        )
        person_id = validate_uuid(
            person_uuid, "person_uuid", require_v4=self.config.require_uuidv4
        )
        with self._transaction():
            case_id = self._get_person_case_uuid(person_id)
            self._require_case_access(
                case_id, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
            self._conn.execute(
                """
                INSERT INTO image_records (
                    image_uuid, person_uuid, view_label, phash, raw_sha256_hash,
                    quality_bin, quality_score, metrics_json, original_rel_path, derivative_rel_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    img_id,
                    person_id,
                    view_label,
                    phash,
                    raw_sha256_hash,
                    quality_bin.value,
                    quality_score,
                    metrics_json,
                    original_rel_path,
                    derivative_rel_path,
                ),
            )

    def add_vector(self, request: VectorAddRequest, *, actor: ActorContext) -> VectorRecord:
        records = self.add_vectors_batch([request], actor=actor)
        return records[0]

    def add_vectors_batch(
        self, requests: Sequence[VectorAddRequest], *, actor: ActorContext
    ) -> list[VectorRecord]:
        require_write_role(actor)
        if not requests:
            return []

        validated = [
            validate_add_request(
                req,
                expected_dim=self.config.hnsw.dimension,
                enforce_quality_gate=self.config.enforce_quality_gate,
                min_quality_score=self.config.min_quality_score,
                require_uuidv4=self.config.require_uuidv4,
            )
            for req in requests
        ]

        seen_ids: set[str] = set()
        for vector_id, *_ in validated:
            if vector_id in seen_ids:
                raise DuplicateVectorError(f"Duplicate vector_id in batch: {vector_id}")
            seen_ids.add(vector_id)

        records: list[VectorRecord] = []
        vectors_matrix = np.vstack([item[3] for item in validated]).astype(
            np.float32, copy=False
        )

        with self._transaction():
            person_cases: dict[str, str] = {}
            for _, person_uuid, *_ in validated:
                if person_uuid not in person_cases:
                    case_id = self._get_person_case_uuid(person_uuid)
                    self._require_case_access(
                        case_id, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
                    )
                    person_cases[person_uuid] = case_id

            start_faiss_id = self._next_faiss_id()
            if start_faiss_id > int(self._index.ntotal):
                # Re-sync index before appending so internal IDs align monotonically
                self._index = self._build_index_from_db()
                start_faiss_id = int(self._index.ntotal)

            created_ts = datetime.now(timezone.utc).isoformat()
            rows_to_insert = []
            for offset, (
                vector_id,
                person_uuid,
                image_uuid,
                norm_vec,
                view_label,
                score,
                qbin,
            ) in enumerate(validated):
                faiss_id = start_faiss_id + offset
                rows_to_insert.append(
                    (
                        vector_id,
                        faiss_id,
                        person_uuid,
                        image_uuid,
                        view_label.value,
                        score,
                        qbin.value,
                        norm_vec.tobytes(),
                        created_ts,
                    )
                )
                records.append(
                    VectorRecord(
                        vector_id=vector_id,
                        person_uuid=person_uuid,
                        case_uuid=person_cases[person_uuid],
                        image_uuid=image_uuid,
                        view_label=view_label,
                        quality_score=score,
                        quality_bin=qbin,
                        created_at=created_ts,
                    )
                )

            try:
                self._conn.executemany(
                    """
                    INSERT INTO face_vectors (
                        vector_id, faiss_id, person_uuid, image_uuid, view_label,
                        quality_score, quality_bin, embedding, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    rows_to_insert,
                )
            except (sqlite3.IntegrityError, sqlcipher3.IntegrityError) as exc:
                raise DuplicateVectorError(
                    f"Vector insert failed constraint check: {exc}"
                ) from exc

            new_ntotal = start_faiss_id + len(validated)
            self._set_index_ntotal_meta(new_ntotal)
            self._index.add(vectors_matrix)
            self._save_index_atomic(self._index)

        self._audit.log_event(
            event_type="VECTOR_ADD",
            actor_user_id=actor.user_id,
            actor_role=actor.role.value,
            target_uuid=records[0].vector_id if len(records) == 1 else None,
            details={
                "count": len(records),
                "vector_ids": [r.vector_id for r in records[:10]],
                "case_uuids": sorted({r.case_uuid for r in records}),
            },
        )
        return records

    def get_vector(
        self,
        vector_id: str,
        *,
        actor: ActorContext,
        include_embedding: bool = False,
    ) -> VectorRecord:
        vid = validate_uuid(
            vector_id, "vector_id", require_v4=self.config.require_uuidv4
        )
        with self._lock:
            row = self._conn.execute(
                """
                SELECT fv.vector_id, fv.person_uuid, p.case_uuid, fv.image_uuid,
                       fv.view_label, fv.quality_score, fv.quality_bin, fv.created_at,
                       fv.embedding
                FROM face_vectors fv
                JOIN persons p ON p.person_uuid = fv.person_uuid
                WHERE fv.vector_id = ?;
                """,
                (vid,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Vector {vid} not found")
            self._require_case_access(str(row["case_uuid"]), actor)
            return self._row_to_record(row, include_embedding=include_embedding)

    def list_person_vectors(
        self,
        person_uuid: str,
        *,
        actor: ActorContext,
        include_embeddings: bool = False,
    ) -> list[VectorRecord]:
        pid = validate_uuid(
            person_uuid, "person_uuid", require_v4=self.config.require_uuidv4
        )
        with self._lock:
            case_id = self._get_person_case_uuid(pid)
            self._require_case_access(case_id, actor)
            rows = self._conn.execute(
                """
                SELECT fv.vector_id, fv.person_uuid, p.case_uuid, fv.image_uuid,
                       fv.view_label, fv.quality_score, fv.quality_bin, fv.created_at,
                       fv.embedding
                FROM face_vectors fv
                JOIN persons p ON p.person_uuid = fv.person_uuid
                WHERE fv.person_uuid = ?
                ORDER BY fv.created_at ASC, fv.vector_id ASC;
                """,
                (pid,),
            ).fetchall()
            return [
                self._row_to_record(row, include_embedding=include_embeddings)
                for row in rows
            ]

    @staticmethod
    def _row_to_record(row: Any, *, include_embedding: bool) -> VectorRecord:
        emb = (
            np.frombuffer(row["embedding"], dtype=np.float32).copy()
            if include_embedding
            else None
        )
        return VectorRecord(
            vector_id=str(row["vector_id"]),
            person_uuid=str(row["person_uuid"]),
            case_uuid=str(row["case_uuid"]),
            image_uuid=str(row["image_uuid"]),
            view_label=ViewLabel(str(row["view_label"])),
            quality_score=float(row["quality_score"]),
            quality_bin=QualityBin(str(row["quality_bin"])),
            created_at=str(row["created_at"]),
            embedding=emb,
        )

    def _authorized_faiss_rows(
        self,
        actor: ActorContext,
        *,
        case_uuid: str | None = None,
        view_labels: list[ViewLabel] | None = None,
    ) -> list[Any]:
        view_json = json.dumps([v.value for v in view_labels]) if view_labels else None
        return self._conn.execute(
            """
            SELECT fv.faiss_id
            FROM face_vectors fv
            JOIN persons p ON p.person_uuid = fv.person_uuid
            JOIN cases c ON c.case_uuid = p.case_uuid
            WHERE (
                c.owner_user_id = ?
                OR EXISTS (
                    SELECT 1 FROM case_assignments ca
                    WHERE ca.case_uuid = c.case_uuid AND ca.user_id = ?
                )
            )
              AND (? IS NULL OR c.case_uuid = ?)
              AND (? IS NULL OR fv.view_label IN (SELECT value FROM json_each(?)));
            """,
            (
                actor.user_id,
                actor.user_id,
                case_uuid,
                case_uuid,
                view_json,
                view_json,
            ),
        ).fetchall()

    def search_vectors(self, query: SearchQuery) -> list[VectorHit]:
        hits, _, _ = self._search_vectors_internal(query)
        return hits

    def _search_vectors_internal(
        self, query: SearchQuery
    ) -> tuple[list[VectorHit], int, float]:
        t0 = time.perf_counter()
        q_vec = validate_and_normalize_embedding(
            query.query_embedding, expected_dim=self.config.hnsw.dimension
        )
        case_filter = (
            validate_uuid(
                query.case_uuid, "case_uuid", require_v4=self.config.require_uuidv4
            )
            if query.case_uuid is not None
            else None
        )

        with self._lock:
            if case_filter is not None and not self._is_case_authorized(
                case_filter, query.actor
            ):
                raise AuthorizationError(
                    f"User '{query.actor.user_id}' is not authorized to search case {case_filter}"
                )

            allowed_rows = self._authorized_faiss_rows(
                query.actor,
                case_uuid=case_filter,
                view_labels=query.view_labels,
            )
            allowed_ids = [int(r["faiss_id"]) for r in allowed_rows]
            total_auth = len(allowed_ids)
            if total_auth == 0:
                return [], 0, (time.perf_counter() - t0) * 1000.0

            policy = self.config.search_policy
            candidate_pool = min(
                total_auth,
                max(query.top_k * policy.candidate_multiplier, policy.min_candidate_pool),
            )

            if total_auth <= policy.exact_scan_fallback_limit:
                hits = self._exact_subset_search(q_vec, allowed_ids, candidate_pool)
            else:
                hits = self._hnsw_filtered_search(q_vec, allowed_ids, candidate_pool)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hits, total_auth, elapsed_ms

    def _exact_subset_search(
        self,
        q_vec: np.ndarray,
        allowed_ids: list[int],
        limit: int,
    ) -> list[VectorHit]:
        rows = self._conn.execute(
            """
            SELECT fv.faiss_id, fv.vector_id, fv.person_uuid, p.case_uuid, fv.image_uuid,
                   fv.view_label, fv.quality_score, fv.quality_bin, fv.embedding
            FROM face_vectors fv
            JOIN persons p ON p.person_uuid = fv.person_uuid
            WHERE fv.faiss_id IN (SELECT value FROM json_each(?));
            """,
            (json.dumps(allowed_ids),),
        ).fetchall()
        if not rows:
            return []

        mat = np.vstack(
            [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]
        )
        sims = np.clip(mat @ q_vec, -1.0, 1.0)
        order = np.argsort(-sims)[:limit]
        return [
            VectorHit(
                vector_id=str(rows[idx]["vector_id"]),
                person_uuid=str(rows[idx]["person_uuid"]),
                case_uuid=str(rows[idx]["case_uuid"]),
                image_uuid=str(rows[idx]["image_uuid"]),
                view_label=ViewLabel(str(rows[idx]["view_label"])),
                quality_score=float(rows[idx]["quality_score"]),
                quality_bin=QualityBin(str(rows[idx]["quality_bin"])),
                similarity_score=float(sims[idx]),
            )
            for idx in order
        ]

    def _hnsw_filtered_search(
        self,
        q_vec: np.ndarray,
        allowed_ids: list[int],
        limit: int,
    ) -> list[VectorHit]:
        selector = faiss.IDSelectorBatch(allowed_ids)
        params = faiss.SearchParametersHNSW()
        params.sel = selector
        params.efSearch = max(self.config.hnsw.ef_search, limit)

        scores, indices = self._index.search(q_vec.reshape(1, -1), limit, params=params)
        matched_pairs = [
            (int(fid), float(max(-1.0, min(1.0, sim))))
            for fid, sim in zip(indices[0], scores[0])
            if fid >= 0
        ]
        if not matched_pairs:
            return []

        faiss_ids = [fid for fid, _ in matched_pairs]
        rows = self._conn.execute(
            """
            SELECT fv.faiss_id, fv.vector_id, fv.person_uuid, p.case_uuid, fv.image_uuid,
                   fv.view_label, fv.quality_score, fv.quality_bin
            FROM face_vectors fv
            JOIN persons p ON p.person_uuid = fv.person_uuid
            WHERE fv.faiss_id IN (SELECT value FROM json_each(?));
            """,
            (json.dumps(faiss_ids),),
        ).fetchall()
        row_by_fid = {int(r["faiss_id"]): r for r in rows}

        hits: list[VectorHit] = []
        for fid, sim in matched_pairs:
            row = row_by_fid.get(fid)
            if row is None:
                continue
            hits.append(
                VectorHit(
                    vector_id=str(row["vector_id"]),
                    person_uuid=str(row["person_uuid"]),
                    case_uuid=str(row["case_uuid"]),
                    image_uuid=str(row["image_uuid"]),
                    view_label=ViewLabel(str(row["view_label"])),
                    quality_score=float(row["quality_score"]),
                    quality_bin=QualityBin(str(row["quality_bin"])),
                    similarity_score=sim,
                )
            )
        return hits

    def search_persons(self, query: SearchQuery) -> SearchResponse:
        query_uuid = (
            validate_uuid(
                query.query_uuid, "query_uuid", require_v4=self.config.require_uuidv4
            )
            if query.query_uuid is not None
            else str(uuid.uuid4())
        )
        threshold = (
            float(query.min_score)
            if query.min_score is not None
            else self.config.search_policy.min_similarity_threshold
        )
        hits, total_auth, elapsed_ms = self._search_vectors_internal(query)
        candidates = aggregate_person_matches(
            hits,
            top_k=query.top_k,
            threshold=threshold,
            policy=self.config.search_policy,
        )

        if query.log_search:
            with self._transaction():
                if candidates:
                    for c in candidates:
                        self._conn.execute(
                            """
                            INSERT INTO search_log (
                                log_id, query_uuid, user_id, matched_person_uuid, similarity_score, hitl_decision
                            ) VALUES (?, ?, ?, ?, ?, NULL);
                            """,
                            (
                                str(uuid.uuid4()),
                                query_uuid,
                                query.actor.user_id,
                                c.person_uuid,
                                c.best_similarity_score,
                            ),
                        )
                else:
                    self._conn.execute(
                        """
                        INSERT INTO search_log (
                            log_id, query_uuid, user_id, matched_person_uuid, similarity_score, hitl_decision
                        ) VALUES (?, ?, ?, NULL, NULL, NULL);
                        """,
                        (str(uuid.uuid4()), query_uuid, query.actor.user_id),
                    )
            self._audit.log_event(
                event_type="VECTOR_SEARCH",
                actor_user_id=query.actor.user_id,
                actor_role=query.actor.role.value,
                target_uuid=query_uuid,
                details={
                    "threshold": threshold,
                    "top_k": query.top_k,
                    "authorized_vectors": total_auth,
                    "returned_candidates": len(candidates),
                    "matched_persons": [c.person_uuid for c in candidates],
                    "elapsed_ms": round(elapsed_ms, 3),
                },
            )

        return SearchResponse(
            query_uuid=query_uuid,
            threshold_applied=threshold,
            total_authorized_vectors=total_auth,
            elapsed_ms=round(elapsed_ms, 3),
            candidates=candidates,
            no_match=len(candidates) == 0,
        )

    def record_hitl_decision(
        self,
        *,
        query_uuid: str,
        matched_person_uuid: str,
        decision: HITLDecision,
        actor: ActorContext,
        similarity_score: float | None = None,
    ) -> str:
        qid = validate_uuid(
            query_uuid, "query_uuid", require_v4=self.config.require_uuidv4
        )
        pid = validate_uuid(
            matched_person_uuid,
            "matched_person_uuid",
            require_v4=self.config.require_uuidv4,
        )
        log_id = str(uuid.uuid4())
        with self._transaction():
            case_id = self._get_person_case_uuid(pid)
            self._require_case_access(case_id, actor)
            updated = self._conn.execute(
                """
                UPDATE search_log
                SET hitl_decision = ?
                WHERE query_uuid = ? AND user_id = ? AND matched_person_uuid = ?;
                """,
                (decision.value, qid, actor.user_id, pid),
            )
            if updated.rowcount == 0:
                self._conn.execute(
                    """
                    INSERT INTO search_log (
                        log_id, query_uuid, user_id, matched_person_uuid, similarity_score, hitl_decision
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (log_id, qid, actor.user_id, pid, similarity_score, decision.value),
                )
        self._audit.log_event(
            event_type="HITL_DECISION",
            actor_user_id=actor.user_id,
            actor_role=actor.role.value,
            target_uuid=qid,
            details={
                "matched_person_uuid": pid,
                "decision": decision.value,
            },
        )
        return log_id

    def delete_vector(
        self,
        vector_id: str,
        *,
        actor: ActorContext,
        reason: str = "manual_delete",
        compact: bool = True,
    ) -> DeleteResult:
        return self.delete_vectors([vector_id], actor=actor, reason=reason, compact=compact)

    def delete_vectors(
        self,
        vector_ids: Sequence[str],
        *,
        actor: ActorContext,
        reason: str = "batch_delete",
        compact: bool = True,
    ) -> DeleteResult:
        require_erase_role(actor)
        if not vector_ids:
            return DeleteResult(
                deleted_vectors=0, compacted=False, remaining_vectors=self.count_vectors()
            )
        normalized_ids = [
            validate_uuid(vid, "vector_id", require_v4=self.config.require_uuidv4)
            for vid in vector_ids
        ]
        return self._delete_by_query(
            select_sql=_SQL_SELECT_DELETE_BY_VECTORS,
            params=(json.dumps(normalized_ids),),
            actor=actor,
            reason=reason,
            compact=compact,
        )

    def delete_by_image(
        self,
        image_uuid: str,
        *,
        actor: ActorContext,
        reason: str = "image_delete",
        compact: bool = True,
    ) -> DeleteResult:
        require_erase_role(actor)
        img_id = validate_uuid(
            image_uuid, "image_uuid", require_v4=self.config.require_uuidv4
        )
        return self._delete_by_query(
            select_sql=_SQL_SELECT_DELETE_BY_IMAGE,
            params=(img_id,),
            actor=actor,
            reason=reason,
            compact=compact,
        )

    def delete_by_person(
        self,
        person_uuid: str,
        *,
        actor: ActorContext,
        reason: str = "person_delete",
        compact: bool = True,
    ) -> DeleteResult:
        require_erase_role(actor)
        pid = validate_uuid(
            person_uuid, "person_uuid", require_v4=self.config.require_uuidv4
        )
        with self._lock:
            case_id = self._get_person_case_uuid(pid)
            self._require_case_access(
                case_id, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
        return self._delete_by_query(
            select_sql=_SQL_SELECT_DELETE_BY_PERSON,
            params=(pid,),
            actor=actor,
            reason=reason,
            compact=compact,
        )

    def delete_by_case(
        self,
        case_uuid: str,
        *,
        actor: ActorContext,
        reason: str = "case_delete",
        compact: bool = True,
    ) -> DeleteResult:
        require_erase_role(actor)
        cid = validate_uuid(
            case_uuid, "case_uuid", require_v4=self.config.require_uuidv4
        )
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM cases WHERE case_uuid = ?;", (cid,)
            ).fetchone()
            if exists is None:
                raise RecordNotFoundError(f"Case {cid} not found")
            self._require_case_access(
                cid, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
        return self._delete_by_query(
            select_sql=_SQL_SELECT_DELETE_BY_CASE,
            params=(cid,),
            actor=actor,
            reason=reason,
            compact=compact,
        )

    def _delete_by_query(
        self,
        *,
        select_sql: str,
        params: tuple[Any, ...],
        actor: ActorContext,
        reason: str,
        compact: bool,
    ) -> DeleteResult:
        deleted_ids: list[str] = []
        with self._transaction():
            rows = self._conn.execute(select_sql, params).fetchall()
            if not rows:
                remaining = int(
                    self._conn.execute("SELECT COUNT(*) FROM face_vectors;").fetchone()[0]
                )
                return DeleteResult(
                    deleted_vectors=0, compacted=False, remaining_vectors=remaining
                )

            for row in rows:
                self._require_case_access(
                    str(row["case_uuid"]),
                    actor,
                    allow_admin=(actor.role == Role.ADMINISTRATOR),
                )
                deleted_ids.append(str(row["vector_id"]))

            self._conn.execute(
                "DELETE FROM face_vectors WHERE vector_id IN (SELECT value FROM json_each(?));",
                (json.dumps(deleted_ids),),
            )
            if compact:
                self._compact_locked()
            remaining = int(
                self._conn.execute("SELECT COUNT(*) FROM face_vectors;").fetchone()[0]
            )

        self._audit.log_event(
            event_type="VECTOR_DELETE",
            actor_user_id=actor.user_id,
            actor_role=actor.role.value,
            details={
                "reason": reason,
                "deleted_vectors": len(deleted_ids),
                "compacted": compact,
                "remaining_vectors": remaining,
            },
        )
        return DeleteResult(
            deleted_vectors=len(deleted_ids),
            compacted=compact,
            remaining_vectors=remaining,
        )

    def compact(self) -> int:
        """Compact FAISS HNSW index in-place from active DB rows and purge tombstones."""
        with self._transaction():
            self._compact_locked()
            return int(self._index.ntotal)

    def rebuild_index(self, *, log_event: bool = True) -> faiss.IndexHNSWFlat:
        """Rebuild FAISS HNSW index from SQLCipher face_vectors table."""
        with self._transaction():
            self._compact_locked()
            index = self._index
        if log_event:
            self._audit.log_event(
                event_type="INDEX_REBUILD",
                actor_user_id="system",
                actor_role=Role.ADMINISTRATOR.value,
                details={"ntotal": int(index.ntotal)},
            )
        return index

    def _build_index_from_db(self) -> faiss.IndexHNSWFlat:
        rows = self._conn.execute(
            "SELECT vector_id, faiss_id, embedding FROM face_vectors ORDER BY faiss_id ASC, vector_id ASC;"
        ).fetchall()
        index = self._new_hnsw_index()
        if not rows:
            return index

        updates = [
            (-(new_fid + 1), row["vector_id"])
            for new_fid, row in enumerate(rows)
            if int(row["faiss_id"]) != new_fid
        ]
        if updates:
            # Two-phase negative-offset renumbering prevents UNIQUE(faiss_id) collisions
            self._conn.executemany(
                "UPDATE face_vectors SET faiss_id = ? WHERE vector_id = ?;",
                updates,
            )
            self._conn.execute(
                "UPDATE face_vectors SET faiss_id = (-faiss_id) - 1 WHERE faiss_id < 0;"
            )

        mat = np.vstack(
            [np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]
        ).astype(np.float32, copy=False)
        index.add(mat)
        return index

    def _compact_locked(self) -> None:
        index = self._build_index_from_db()
        self._set_index_ntotal_meta(int(index.ntotal))
        self._save_index_atomic(index)
        self._index = index

    def atomic_erase_person(
        self,
        person_uuid: str,
        *,
        actor: ActorContext,
        reason: str,
        purge_person_row: bool = False,
    ) -> ErasureReceipt:
        """DPDP Act 2023 & BSA 2023 Sec. 63 atomic erasure for a person record."""
        require_erase_role(actor)
        pid = validate_uuid(
            person_uuid, "person_uuid", require_v4=self.config.require_uuidv4
        )
        with self._transaction():
            case_id = self._get_person_case_uuid(pid)
            self._require_case_access(
                case_id, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
            file_rows = self._conn.execute(
                "SELECT original_rel_path, derivative_rel_path FROM image_records WHERE person_uuid = ?;",
                (pid,),
            ).fetchall()
            deleted_files = delete_vault_files(
                [(r["original_rel_path"], r["derivative_rel_path"]) for r in file_rows],
                originals_dir=self.config.originals_dir,
                derivatives_dir=self.config.derivatives_dir,
            )
            vec_del = self._conn.execute(
                "DELETE FROM face_vectors WHERE person_uuid = ?;", (pid,)
            ).rowcount
            img_del = self._conn.execute(
                "DELETE FROM image_records WHERE person_uuid = ?;", (pid,)
            ).rowcount

            if purge_person_row:
                self._conn.execute("DELETE FROM persons WHERE person_uuid = ?;", (pid,))
            else:
                self._conn.execute(
                    """
                    UPDATE persons
                    SET full_name_encrypted = NULL,
                        has_external_fp = 0,
                        has_external_iris = 0,
                        is_redacted = 1
                    WHERE person_uuid = ?;
                    """,
                    (pid,),
                )
            self._compact_locked()

        tombstone = self._audit.pseudonymise_id(pid)
        audit_entry = self._audit.log_event(
            event_type="ATOMIC_ERASURE_TOMBSTONE",
            actor_user_id=actor.user_id,
            actor_role=actor.role.value,
            pseudonym_token=tombstone,
            details={
                "target_type": "person",
                "reason": reason,
                "deleted_vectors": vec_del,
                "deleted_images": img_del,
                "deleted_files": deleted_files,
                "pii_redacted": True,
                "person_row_purged": purge_person_row,
            },
        )
        return ErasureReceipt(
            target_type="person",
            target_uuid=pid,
            deleted_vectors=vec_del,
            deleted_images=img_del,
            deleted_files=deleted_files,
            pii_redacted=True,
            person_row_purged=purge_person_row,
            tombstone_audit_hmac=audit_entry.hmac_hash,
        )

    def atomic_erase_case(
        self,
        case_uuid: str,
        *,
        actor: ActorContext,
        reason: str,
    ) -> ErasureReceipt:
        """DPDP Act 2023 & BSA 2023 Sec. 63 atomic erasure for an entire case."""
        require_erase_role(actor)
        cid = validate_uuid(
            case_uuid, "case_uuid", require_v4=self.config.require_uuidv4
        )
        with self._transaction():
            exists = self._conn.execute(
                "SELECT 1 FROM cases WHERE case_uuid = ?;", (cid,)
            ).fetchone()
            if exists is None:
                raise RecordNotFoundError(f"Case {cid} not found")
            self._require_case_access(
                cid, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
            file_rows = self._conn.execute(
                """
                SELECT ir.original_rel_path, ir.derivative_rel_path
                FROM image_records ir
                JOIN persons p ON p.person_uuid = ir.person_uuid
                WHERE p.case_uuid = ?;
                """,
                (cid,),
            ).fetchall()
            deleted_files = delete_vault_files(
                [(r["original_rel_path"], r["derivative_rel_path"]) for r in file_rows],
                originals_dir=self.config.originals_dir,
                derivatives_dir=self.config.derivatives_dir,
            )
            vec_del = self._conn.execute(
                """
                DELETE FROM face_vectors
                WHERE person_uuid IN (SELECT person_uuid FROM persons WHERE case_uuid = ?);
                """,
                (cid,),
            ).rowcount
            img_del = self._conn.execute(
                """
                DELETE FROM image_records
                WHERE person_uuid IN (SELECT person_uuid FROM persons WHERE case_uuid = ?);
                """,
                (cid,),
            ).rowcount
            self._conn.execute(
                """
                UPDATE persons
                SET full_name_encrypted = NULL,
                    has_external_fp = 0,
                    has_external_iris = 0,
                    is_redacted = 1
                WHERE case_uuid = ?;
                """,
                (cid,),
            )
            self._conn.execute(
                "UPDATE cases SET sanitised_desc_text = NULL WHERE case_uuid = ?;",
                (cid,),
            )
            self._compact_locked()

        tombstone = self._audit.pseudonymise_id(cid)
        audit_entry = self._audit.log_event(
            event_type="ATOMIC_ERASURE_TOMBSTONE",
            actor_user_id=actor.user_id,
            actor_role=actor.role.value,
            pseudonym_token=tombstone,
            details={
                "target_type": "case",
                "reason": reason,
                "deleted_vectors": vec_del,
                "deleted_images": img_del,
                "deleted_files": deleted_files,
                "pii_redacted": True,
                "person_row_purged": False,
            },
        )
        return ErasureReceipt(
            target_type="case",
            target_uuid=cid,
            deleted_vectors=vec_del,
            deleted_images=img_del,
            deleted_files=deleted_files,
            pii_redacted=True,
            person_row_purged=False,
            tombstone_audit_hmac=audit_entry.hmac_hash,
        )

    def count_vectors(self, *, actor: ActorContext | None = None) -> int:
        with self._lock:
            if actor is None:
                row = self._conn.execute("SELECT COUNT(*) FROM face_vectors;").fetchone()
                return int(row[0])
            row = self._conn.execute(
                """
                SELECT COUNT(*)
                FROM face_vectors fv
                JOIN persons p ON p.person_uuid = fv.person_uuid
                JOIN cases c ON c.case_uuid = p.case_uuid
                WHERE c.owner_user_id = ?
                   OR EXISTS (
                       SELECT 1 FROM case_assignments ca
                       WHERE ca.case_uuid = c.case_uuid AND ca.user_id = ?
                   );
                """,
                (actor.user_id, actor.user_id),
            ).fetchone()
            return int(row[0])

    def index_ntotal(self) -> int:
        with self._lock:
            return int(self._index.ntotal)

    def verify_audit_chain(self) -> list[AuditEntry]:
        return HMACAuditLogger.verify_chain(
            self.config.audit_log_path, self._audit._hmac_key
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
