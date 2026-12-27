"""Mode B Server Vector Store: PostgreSQL + pgvector HNSW (vector_cosine_ops).

Implements:
- PostgreSQL + pgvector schema initialization with HNSW cosine index
- 100% parameterized psycopg v3 queries with row-level case ACL joins
- HNSW ef_search and iterative_scan tuning per query
- Per-person MAX similarity aggregation & HITL audit trail
- Transactional delete and DPDP Act 2023 / BSA 2023 Sec. 63 atomic erasure
"""

from __future__ import annotations

import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from .audit import AuditEntry, HMACAuditLogger
from .base import (
    BaseVectorStore,
    aggregate_person_matches,
    delete_vault_files,
    require_erase_role,
    require_write_role,
)
from .config import PgVectorConfig
from .exceptions import (
    AuthorizationError,
    DuplicateVectorError,
    RecordNotFoundError,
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


def build_pgvector_schema_statements(*, dimension: int, m: int, ef_construction: int) -> tuple[str, ...]:
    """Build idempotent PostgreSQL + pgvector DDL statements."""
    dim = int(dimension)
    m_val = int(m)
    efc_val = int(ef_construction)
    return (
        "CREATE EXTENSION IF NOT EXISTS vector;",
        """
        CREATE TABLE IF NOT EXISTS users (
            user_id VARCHAR(64) PRIMARY KEY,
            role VARCHAR(32) NOT NULL CHECK (role IN ('Administrator', 'Operator', 'Reviewer')),
            password_hash VARCHAR(255) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """,
        """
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
        """,
        "CREATE INDEX IF NOT EXISTS idx_cases_owner ON cases(owner_user_id);",
        """
        CREATE TABLE IF NOT EXISTS case_assignments (
            case_uuid UUID NOT NULL REFERENCES cases(case_uuid) ON DELETE CASCADE,
            user_id VARCHAR(64) NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
            assigned_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (case_uuid, user_id)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_case_assignments_user ON case_assignments(user_id);",
        """
        CREATE TABLE IF NOT EXISTS persons (
            person_uuid UUID PRIMARY KEY,
            case_uuid UUID NOT NULL REFERENCES cases(case_uuid) ON DELETE CASCADE,
            full_name_encrypted BYTEA,
            has_external_fp BOOLEAN NOT NULL DEFAULT FALSE,
            has_external_iris BOOLEAN NOT NULL DEFAULT FALSE,
            is_redacted BOOLEAN NOT NULL DEFAULT FALSE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_persons_case ON persons(case_uuid);",
        """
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
        """,
        "CREATE INDEX IF NOT EXISTS idx_image_records_person ON image_records(person_uuid);",
        f"""
        CREATE TABLE IF NOT EXISTS face_vectors (
            vector_id UUID PRIMARY KEY,
            person_uuid UUID NOT NULL REFERENCES persons(person_uuid) ON DELETE CASCADE,
            image_uuid UUID NOT NULL,
            view_label VARCHAR(32) NOT NULL CHECK (
                view_label IN ('Frontal', 'Left_Profile', 'Right_Profile', 'Oblique', 'Unknown')
            ),
            quality_score DOUBLE PRECISION NOT NULL,
            quality_bin VARCHAR(16) NOT NULL DEFAULT 'Good' CHECK (quality_bin IN ('Good', 'Fair')),
            embedding vector({dim}) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_face_vectors_person ON face_vectors(person_uuid);",
        "CREATE INDEX IF NOT EXISTS idx_face_vectors_image ON face_vectors(image_uuid);",
        f"""
        CREATE INDEX IF NOT EXISTS idx_face_vectors_hnsw
            ON face_vectors USING hnsw (embedding vector_cosine_ops)
            WITH (m = {m_val}, ef_construction = {efc_val});
        """,
        """
        CREATE TABLE IF NOT EXISTS search_log (
            log_id UUID PRIMARY KEY,
            query_uuid UUID NOT NULL,
            user_id VARCHAR(64) NOT NULL REFERENCES users(user_id),
            matched_person_uuid UUID REFERENCES persons(person_uuid) ON DELETE SET NULL,
            similarity_score DOUBLE PRECISION,
            hitl_decision VARCHAR(16) CHECK (hitl_decision IN ('Confirm', 'Dismiss', 'Uncertain')),
            created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_search_log_query ON search_log(query_uuid);",
        "CREATE INDEX IF NOT EXISTS idx_search_log_user ON search_log(user_id);",
    )


_PG_SELECT_DELETE_BY_VECTORS = """
    SELECT fv.vector_id::text, p.case_uuid::text
    FROM face_vectors fv
    JOIN persons p ON p.person_uuid = fv.person_uuid
    WHERE fv.vector_id = ANY(%s::uuid[]);
"""
_PG_SELECT_DELETE_BY_IMAGE = """
    SELECT fv.vector_id::text, p.case_uuid::text
    FROM face_vectors fv
    JOIN persons p ON p.person_uuid = fv.person_uuid
    WHERE fv.image_uuid = %s::uuid;
"""
_PG_SELECT_DELETE_BY_PERSON = """
    SELECT fv.vector_id::text, p.case_uuid::text
    FROM face_vectors fv
    JOIN persons p ON p.person_uuid = fv.person_uuid
    WHERE fv.person_uuid = %s::uuid;
"""
_PG_SELECT_DELETE_BY_CASE = """
    SELECT fv.vector_id::text, p.case_uuid::text
    FROM face_vectors fv
    JOIN persons p ON p.person_uuid = fv.person_uuid
    WHERE p.case_uuid = %s::uuid;
"""


class PgVectorStore(BaseVectorStore):
    """Server Mode vector store backed by PostgreSQL + pgvector HNSW."""

    def __init__(
        self,
        config: PgVectorConfig,
        *,
        connection_factory: Callable[[str], Any] | None = None,
        key_provider: KeyProvider | None = None,
        init_schema: bool = True,
    ) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._key_provider = key_provider or OSKeyringProvider(config.keyring_service_name)
        hmac_key = self._key_provider.get_or_create_secret("audit_hmac_key", num_bytes=32)
        self._audit = HMACAuditLogger(config.audit_log_path, hmac_key)

        if connection_factory is not None:
            self._conn = connection_factory(config.dsn)
        else:
            self._conn = psycopg.connect(config.dsn)
            register_vector(self._conn)

        if init_schema:
            self.initialize_schema()

    def initialize_schema(self) -> None:
        stmts = build_pgvector_schema_statements(
            dimension=self.config.hnsw.dimension,
            m=self.config.hnsw.m,
            ef_construction=self.config.hnsw.ef_construction,
        )
        with self._transaction() as cur:
            for stmt in stmts:
                cur.execute(stmt)

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        with self._lock:
            with self._conn.cursor() as cur:
                try:
                    yield cur
                    self._conn.commit()
                except Exception:
                    self._conn.rollback()
                    raise

    def _is_case_authorized(self, cur: Any, case_uuid: str, actor: ActorContext) -> bool:
        cur.execute(
            """
            SELECT 1 FROM cases c
            WHERE c.case_uuid = %s::uuid
              AND (
                  c.owner_user_id = %s
                  OR EXISTS (
                      SELECT 1 FROM case_assignments ca
                      WHERE ca.case_uuid = c.case_uuid AND ca.user_id = %s
                  )
              )
            LIMIT 1;
            """,
            (case_uuid, actor.user_id, actor.user_id),
        )
        return cur.fetchone() is not None

    def _require_case_access(
        self,
        cur: Any,
        case_uuid: str,
        actor: ActorContext,
        *,
        allow_admin: bool = False,
    ) -> None:
        if allow_admin and actor.role == Role.ADMINISTRATOR:
            return
        if not self._is_case_authorized(cur, case_uuid, actor):
            raise AuthorizationError(
                f"User '{actor.user_id}' ({actor.role.value}) is not authorized for case {case_uuid}"
            )

    def _get_person_case_uuid(self, cur: Any, person_uuid: str) -> str:
        cur.execute(
            "SELECT case_uuid::text FROM persons WHERE person_uuid = %s::uuid;",
            (person_uuid,),
        )
        row = cur.fetchone()
        if row is None:
            raise RecordNotFoundError(f"Person {person_uuid} not found")
        return str(row[0])

    def register_user(self, *, user_id: str, role: Role, password_hash: str) -> None:
        if not user_id.strip():
            raise ValidationError("user_id must not be empty")
        with self._transaction() as cur:
            cur.execute(
                """
                INSERT INTO users (user_id, role, password_hash)
                VALUES (%s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET
                    role = EXCLUDED.role,
                    password_hash = EXCLUDED.password_hash;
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
        with self._transaction() as cur:
            cur.execute("SELECT 1 FROM users WHERE user_id = %s;", (owner_user_id,))
            if cur.fetchone() is None:
                raise RecordNotFoundError(f"Owner user '{owner_user_id}' not found")
            cur.execute(
                """
                INSERT INTO cases (case_uuid, case_number, owner_user_id, case_type, sanitised_desc_text)
                VALUES (%s::uuid, %s, %s, %s, %s);
                """,
                (case_id, case_number, owner_user_id, case_type.value, sanitised_desc_text),
            )

    def assign_case(self, *, case_uuid: str, user_id: str, actor: ActorContext) -> None:
        require_write_role(actor)
        case_id = validate_uuid(
            case_uuid, "case_uuid", require_v4=self.config.require_uuidv4
        )
        with self._transaction() as cur:
            cur.execute(
                "SELECT owner_user_id FROM cases WHERE case_uuid = %s::uuid;",
                (case_id,),
            )
            row = cur.fetchone()
            if row is None:
                raise RecordNotFoundError(f"Case {case_id} not found")
            if actor.role != Role.ADMINISTRATOR and str(row[0]) != actor.user_id:
                raise AuthorizationError(
                    f"Only case owner or Administrator can assign case {case_id}"
                )
            cur.execute(
                """
                INSERT INTO case_assignments (case_uuid, user_id)
                VALUES (%s::uuid, %s)
                ON CONFLICT (case_uuid, user_id) DO NOTHING;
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
        with self._transaction() as cur:
            cur.execute("SELECT 1 FROM cases WHERE case_uuid = %s::uuid;", (case_id,))
            if cur.fetchone() is None:
                raise RecordNotFoundError(f"Case {case_id} not found")
            self._require_case_access(
                cur, case_id, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
            cur.execute(
                """
                INSERT INTO persons (
                    person_uuid, case_uuid, full_name_encrypted, has_external_fp, has_external_iris
                ) VALUES (%s::uuid, %s::uuid, %s, %s, %s);
                """,
                (person_id, case_id, full_name_encrypted, has_external_fp, has_external_iris),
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
        with self._transaction() as cur:
            case_id = self._get_person_case_uuid(cur, person_id)
            self._require_case_access(
                cur, case_id, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
            cur.execute(
                """
                INSERT INTO image_records (
                    image_uuid, person_uuid, view_label, phash, raw_sha256_hash,
                    quality_bin, quality_score, metrics_json, original_rel_path, derivative_rel_path
                ) VALUES (%s::uuid, %s::uuid, %s, %s, %s, %s, %s, %s, %s, %s);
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
        return self.add_vectors_batch([request], actor=actor)[0]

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
        created_ts = datetime.now(timezone.utc)

        with self._transaction() as cur:
            person_cases: dict[str, str] = {}
            for _, person_uuid, *_ in validated:
                if person_uuid not in person_cases:
                    case_id = self._get_person_case_uuid(cur, person_uuid)
                    self._require_case_access(
                        cur, case_id, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
                    )
                    person_cases[person_uuid] = case_id

            for (
                vector_id,
                person_uuid,
                image_uuid,
                norm_vec,
                view_label,
                score,
                qbin,
            ) in validated:
                try:
                    cur.execute(
                        """
                        INSERT INTO face_vectors (
                            vector_id, person_uuid, image_uuid, view_label,
                            quality_score, quality_bin, embedding, created_at
                        ) VALUES (%s::uuid, %s::uuid, %s::uuid, %s, %s, %s, %s, %s);
                        """,
                        (
                            vector_id,
                            person_uuid,
                            image_uuid,
                            view_label.value,
                            score,
                            qbin.value,
                            Vector(norm_vec),
                            created_ts,
                        ),
                    )
                except psycopg.IntegrityError as exc:
                    raise DuplicateVectorError(
                        f"Vector {vector_id} violates integrity constraints: {exc}"
                    ) from exc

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

        self._audit.log_event(
            event_type="VECTOR_ADD",
            actor_user_id=actor.user_id,
            actor_role=actor.role.value,
            target_uuid=records[0].vector_id if len(records) == 1 else None,
            details={
                "backend": "pgvector",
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
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT fv.vector_id::text, fv.person_uuid::text, p.case_uuid::text,
                       fv.image_uuid::text, fv.view_label, fv.quality_score,
                       fv.quality_bin, fv.created_at, fv.embedding
                FROM face_vectors fv
                JOIN persons p ON p.person_uuid = fv.person_uuid
                WHERE fv.vector_id = %s::uuid;
                """,
                (vid,),
            )
            row = cur.fetchone()
            if row is None:
                raise RecordNotFoundError(f"Vector {vid} not found")
            self._require_case_access(cur, str(row[2]), actor)
            return self._tuple_to_record(row, include_embedding=include_embedding)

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
        with self._transaction() as cur:
            case_id = self._get_person_case_uuid(cur, pid)
            self._require_case_access(cur, case_id, actor)
            cur.execute(
                """
                SELECT fv.vector_id::text, fv.person_uuid::text, p.case_uuid::text,
                       fv.image_uuid::text, fv.view_label, fv.quality_score,
                       fv.quality_bin, fv.created_at, fv.embedding
                FROM face_vectors fv
                JOIN persons p ON p.person_uuid = fv.person_uuid
                WHERE fv.person_uuid = %s::uuid
                ORDER BY fv.created_at ASC, fv.vector_id ASC;
                """,
                (pid,),
            )
            rows = cur.fetchall()
            return [
                self._tuple_to_record(row, include_embedding=include_embeddings)
                for row in rows
            ]

    @staticmethod
    def _tuple_to_record(row: Sequence[Any], *, include_embedding: bool) -> VectorRecord:
        emb = (
            np.asarray(row[8], dtype=np.float32).copy()
            if include_embedding and row[8] is not None
            else None
        )
        return VectorRecord(
            vector_id=str(row[0]),
            person_uuid=str(row[1]),
            case_uuid=str(row[2]),
            image_uuid=str(row[3]),
            view_label=ViewLabel(str(row[4])),
            quality_score=float(row[5]),
            quality_bin=QualityBin(str(row[6])),
            created_at=row[7],
            embedding=emb,
        )

    def _configure_hnsw_session(self, cur: Any, ef_search: int) -> None:
        cur.execute("SET LOCAL hnsw.ef_search = %s;", (int(ef_search),))
        if self.config.use_iterative_scan:
            cur.execute("SAVEPOINT sp_iter_scan;")
            try:
                cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
            except Exception:
                cur.execute("ROLLBACK TO SAVEPOINT sp_iter_scan;")
            else:
                cur.execute("RELEASE SAVEPOINT sp_iter_scan;")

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

        policy = self.config.search_policy
        with self._transaction() as cur:
            if case_filter is not None and not self._is_case_authorized(
                cur, case_filter, query.actor
            ):
                raise AuthorizationError(
                    f"User '{query.actor.user_id}' is not authorized to search case {case_filter}"
                )

            view_list = [v.value for v in query.view_labels] if query.view_labels else None
            cur.execute(
                """
                SELECT COUNT(*)
                FROM face_vectors fv
                JOIN persons p ON p.person_uuid = fv.person_uuid
                JOIN cases c ON c.case_uuid = p.case_uuid
                WHERE (
                    c.owner_user_id = %s
                    OR EXISTS (
                        SELECT 1 FROM case_assignments ca
                        WHERE ca.case_uuid = c.case_uuid AND ca.user_id = %s
                    )
                )
                  AND (%s::uuid IS NULL OR c.case_uuid = %s::uuid)
                  AND (%s::text[] IS NULL OR fv.view_label = ANY(%s::text[]));
                """,
                (
                    query.actor.user_id,
                    query.actor.user_id,
                    case_filter,
                    case_filter,
                    view_list,
                    view_list,
                ),
            )
            total_auth = int(cur.fetchone()[0])
            if total_auth == 0:
                return [], 0, (time.perf_counter() - t0) * 1000.0

            candidate_pool = min(
                total_auth,
                max(query.top_k * policy.candidate_multiplier, policy.min_candidate_pool),
            )
            self._configure_hnsw_session(
                cur, max(self.config.hnsw.ef_search, candidate_pool)
            )

            vec_param = Vector(q_vec)
            cur.execute(
                """
                SELECT fv.vector_id::text,
                       fv.person_uuid::text,
                       p.case_uuid::text,
                       fv.image_uuid::text,
                       fv.view_label,
                       fv.quality_score,
                       fv.quality_bin,
                       (fv.embedding <=> %s) AS dist
                FROM face_vectors fv
                JOIN persons p ON p.person_uuid = fv.person_uuid
                JOIN cases c ON c.case_uuid = p.case_uuid
                WHERE (
                    c.owner_user_id = %s
                    OR EXISTS (
                        SELECT 1 FROM case_assignments ca
                        WHERE ca.case_uuid = c.case_uuid AND ca.user_id = %s
                    )
                )
                  AND (%s::uuid IS NULL OR c.case_uuid = %s::uuid)
                  AND (%s::text[] IS NULL OR fv.view_label = ANY(%s::text[]))
                ORDER BY fv.embedding <=> %s ASC
                LIMIT %s;
                """,
                (
                    vec_param,
                    query.actor.user_id,
                    query.actor.user_id,
                    case_filter,
                    case_filter,
                    view_list,
                    view_list,
                    vec_param,
                    candidate_pool,
                ),
            )
            rows = cur.fetchall()

        hits = [
            VectorHit(
                vector_id=str(row[0]),
                person_uuid=str(row[1]),
                case_uuid=str(row[2]),
                image_uuid=str(row[3]),
                view_label=ViewLabel(str(row[4])),
                quality_score=float(row[5]),
                quality_bin=QualityBin(str(row[6])),
                similarity_score=float(max(-1.0, min(1.0, 1.0 - float(row[7])))),
            )
            for row in rows
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hits, total_auth, elapsed_ms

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
            with self._transaction() as cur:
                if candidates:
                    for c in candidates:
                        cur.execute(
                            """
                            INSERT INTO search_log (
                                log_id, query_uuid, user_id, matched_person_uuid, similarity_score, hitl_decision
                            ) VALUES (%s::uuid, %s::uuid, %s, %s::uuid, %s, NULL);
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
                    cur.execute(
                        """
                        INSERT INTO search_log (
                            log_id, query_uuid, user_id, matched_person_uuid, similarity_score, hitl_decision
                        ) VALUES (%s::uuid, %s::uuid, %s, NULL, NULL, NULL);
                        """,
                        (str(uuid.uuid4()), query_uuid, query.actor.user_id),
                    )
            self._audit.log_event(
                event_type="VECTOR_SEARCH",
                actor_user_id=query.actor.user_id,
                actor_role=query.actor.role.value,
                target_uuid=query_uuid,
                details={
                    "backend": "pgvector",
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
        with self._transaction() as cur:
            case_id = self._get_person_case_uuid(cur, pid)
            self._require_case_access(cur, case_id, actor)
            cur.execute(
                """
                UPDATE search_log
                SET hitl_decision = %s
                WHERE query_uuid = %s::uuid
                  AND user_id = %s
                  AND matched_person_uuid = %s::uuid;
                """,
                (decision.value, qid, actor.user_id, pid),
            )
            if cur.rowcount == 0:
                cur.execute(
                    """
                    INSERT INTO search_log (
                        log_id, query_uuid, user_id, matched_person_uuid, similarity_score, hitl_decision
                    ) VALUES (%s::uuid, %s::uuid, %s, %s::uuid, %s, %s);
                    """,
                    (log_id, qid, actor.user_id, pid, similarity_score, decision.value),
                )
        self._audit.log_event(
            event_type="HITL_DECISION",
            actor_user_id=actor.user_id,
            actor_role=actor.role.value,
            target_uuid=qid,
            details={
                "backend": "pgvector",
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
            select_sql=_PG_SELECT_DELETE_BY_VECTORS,
            params=(normalized_ids,),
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
            select_sql=_PG_SELECT_DELETE_BY_IMAGE,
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
        with self._transaction() as cur:
            case_id = self._get_person_case_uuid(cur, pid)
            self._require_case_access(
                cur, case_id, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
        return self._delete_by_query(
            select_sql=_PG_SELECT_DELETE_BY_PERSON,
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
        with self._transaction() as cur:
            cur.execute("SELECT 1 FROM cases WHERE case_uuid = %s::uuid;", (cid,))
            if cur.fetchone() is None:
                raise RecordNotFoundError(f"Case {cid} not found")
            self._require_case_access(
                cur, cid, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
        return self._delete_by_query(
            select_sql=_PG_SELECT_DELETE_BY_CASE,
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
        with self._transaction() as cur:
            cur.execute(select_sql, params)
            rows = cur.fetchall()
            if not rows:
                cur.execute("SELECT COUNT(*) FROM face_vectors;")
                remaining = int(cur.fetchone()[0])
                return DeleteResult(
                    deleted_vectors=0, compacted=False, remaining_vectors=remaining
                )

            for row in rows:
                self._require_case_access(
                    cur,
                    str(row[1]),
                    actor,
                    allow_admin=(actor.role == Role.ADMINISTRATOR),
                )
                deleted_ids.append(str(row[0]))

            cur.execute(
                "DELETE FROM face_vectors WHERE vector_id = ANY(%s::uuid[]);",
                (deleted_ids,),
            )
            if compact:
                cur.execute("REINDEX INDEX idx_face_vectors_hnsw;")
            cur.execute("SELECT COUNT(*) FROM face_vectors;")
            remaining = int(cur.fetchone()[0])

        self._audit.log_event(
            event_type="VECTOR_DELETE",
            actor_user_id=actor.user_id,
            actor_role=actor.role.value,
            details={
                "backend": "pgvector",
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

    def atomic_erase_person(
        self,
        person_uuid: str,
        *,
        actor: ActorContext,
        reason: str,
        purge_person_row: bool = False,
    ) -> ErasureReceipt:
        require_erase_role(actor)
        pid = validate_uuid(
            person_uuid, "person_uuid", require_v4=self.config.require_uuidv4
        )
        with self._transaction() as cur:
            case_id = self._get_person_case_uuid(cur, pid)
            self._require_case_access(
                cur, case_id, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
            cur.execute(
                "SELECT original_rel_path, derivative_rel_path FROM image_records WHERE person_uuid = %s::uuid;",
                (pid,),
            )
            file_rows = cur.fetchall()
            deleted_files = delete_vault_files(
                [(r[0], r[1]) for r in file_rows],
                originals_dir=self.config.originals_dir,
                derivatives_dir=self.config.derivatives_dir,
            )
            cur.execute("DELETE FROM face_vectors WHERE person_uuid = %s::uuid;", (pid,))
            vec_del = int(cur.rowcount)
            cur.execute("DELETE FROM image_records WHERE person_uuid = %s::uuid;", (pid,))
            img_del = int(cur.rowcount)
            if purge_person_row:
                cur.execute("DELETE FROM persons WHERE person_uuid = %s::uuid;", (pid,))
            else:
                cur.execute(
                    """
                    UPDATE persons
                    SET full_name_encrypted = NULL,
                        has_external_fp = FALSE,
                        has_external_iris = FALSE,
                        is_redacted = TRUE
                    WHERE person_uuid = %s::uuid;
                    """,
                    (pid,),
                )
            cur.execute("REINDEX INDEX idx_face_vectors_hnsw;")

        tombstone = self._audit.pseudonymise_id(pid)
        audit_entry = self._audit.log_event(
            event_type="ATOMIC_ERASURE_TOMBSTONE",
            actor_user_id=actor.user_id,
            actor_role=actor.role.value,
            pseudonym_token=tombstone,
            details={
                "backend": "pgvector",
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
        require_erase_role(actor)
        cid = validate_uuid(
            case_uuid, "case_uuid", require_v4=self.config.require_uuidv4
        )
        with self._transaction() as cur:
            cur.execute("SELECT 1 FROM cases WHERE case_uuid = %s::uuid;", (cid,))
            if cur.fetchone() is None:
                raise RecordNotFoundError(f"Case {cid} not found")
            self._require_case_access(
                cur, cid, actor, allow_admin=(actor.role == Role.ADMINISTRATOR)
            )
            cur.execute(
                """
                SELECT ir.original_rel_path, ir.derivative_rel_path
                FROM image_records ir
                JOIN persons p ON p.person_uuid = ir.person_uuid
                WHERE p.case_uuid = %s::uuid;
                """,
                (cid,),
            )
            file_rows = cur.fetchall()
            deleted_files = delete_vault_files(
                [(r[0], r[1]) for r in file_rows],
                originals_dir=self.config.originals_dir,
                derivatives_dir=self.config.derivatives_dir,
            )
            cur.execute(
                """
                DELETE FROM face_vectors
                WHERE person_uuid IN (SELECT person_uuid FROM persons WHERE case_uuid = %s::uuid);
                """,
                (cid,),
            )
            vec_del = int(cur.rowcount)
            cur.execute(
                """
                DELETE FROM image_records
                WHERE person_uuid IN (SELECT person_uuid FROM persons WHERE case_uuid = %s::uuid);
                """,
                (cid,),
            )
            img_del = int(cur.rowcount)
            cur.execute(
                """
                UPDATE persons
                SET full_name_encrypted = NULL,
                    has_external_fp = FALSE,
                    has_external_iris = FALSE,
                    is_redacted = TRUE
                WHERE case_uuid = %s::uuid;
                """,
                (cid,),
            )
            cur.execute(
                "UPDATE cases SET sanitised_desc_text = NULL WHERE case_uuid = %s::uuid;",
                (cid,),
            )
            cur.execute("REINDEX INDEX idx_face_vectors_hnsw;")

        tombstone = self._audit.pseudonymise_id(cid)
        audit_entry = self._audit.log_event(
            event_type="ATOMIC_ERASURE_TOMBSTONE",
            actor_user_id=actor.user_id,
            actor_role=actor.role.value,
            pseudonym_token=tombstone,
            details={
                "backend": "pgvector",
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
        with self._transaction() as cur:
            if actor is None:
                cur.execute("SELECT COUNT(*) FROM face_vectors;")
                return int(cur.fetchone()[0])
            cur.execute(
                """
                SELECT COUNT(*)
                FROM face_vectors fv
                JOIN persons p ON p.person_uuid = fv.person_uuid
                JOIN cases c ON c.case_uuid = p.case_uuid
                WHERE c.owner_user_id = %s
                   OR EXISTS (
                       SELECT 1 FROM case_assignments ca
                       WHERE ca.case_uuid = c.case_uuid AND ca.user_id = %s
                   );
                """,
                (actor.user_id, actor.user_id),
            )
            return int(cur.fetchone()[0])

    def verify_audit_chain(self) -> list[AuditEntry]:
        return HMACAuditLogger.verify_chain(
            self.config.audit_log_path, self._audit._hmac_key
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
