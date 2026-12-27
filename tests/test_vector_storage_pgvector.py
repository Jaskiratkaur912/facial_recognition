"""Tests for Mode B: PgVectorStore (PostgreSQL + pgvector HNSW) & SQL DDL integrity."""

from __future__ import annotations

import hashlib
import re
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from tests.vector_storage_fixtures import make_req, make_unit_vec, perturb_vec
from vector_storage import (
    ActorContext,
    CaseType,
    EphemeralKeyProvider,
    HITLDecision,
    PgVectorConfig,
    PgVectorStore,
    Role,
    SearchQuery,
    ViewLabel,
    build_pgvector_schema_statements,
)
from vector_storage.exceptions import AuthorizationError


class FakePgCursor:
    """In-memory fake psycopg cursor validating SQL clauses, params, and pgvector cosine ops."""

    def __init__(self, db: dict[str, Any]) -> None:
        self.db = db
        self._rows: list[tuple[Any, ...]] = []
        self.rowcount: int = 0

    def __enter__(self) -> "FakePgCursor":
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.strip().split())
        self._rows = []
        self.rowcount = 0

        if norm.startswith(
            (
                "CREATE EXTENSION",
                "CREATE TABLE",
                "CREATE INDEX",
                "SET LOCAL",
                "SAVEPOINT",
                "RELEASE SAVEPOINT",
                "ROLLBACK TO SAVEPOINT",
            )
        ):
            self.db["ddl_log"].append(norm)
            return

        if norm.startswith("REINDEX INDEX idx_face_vectors_hnsw"):
            self.db["reindexed"] += 1
            return

        if norm.startswith("INSERT INTO users"):
            uid, role, pw = params
            self.db["users"][uid] = {"user_id": uid, "role": role, "password_hash": pw}
            self.rowcount = 1
            return

        if norm.startswith("SELECT 1 FROM users WHERE user_id"):
            self._rows = [(1,)] if params[0] in self.db["users"] else []
            return

        if norm.startswith("INSERT INTO cases"):
            cid, cnum, owner, ctype, desc = params
            self.db["cases"][cid] = {
                "case_uuid": cid,
                "case_number": cnum,
                "owner_user_id": owner,
                "case_type": ctype,
                "sanitised_desc_text": desc,
            }
            self.rowcount = 1
            return

        if norm.startswith("SELECT 1 FROM cases WHERE case_uuid"):
            self._rows = [(1,)] if params[0] in self.db["cases"] else []
            return

        if norm.startswith("SELECT owner_user_id FROM cases WHERE case_uuid"):
            c = self.db["cases"].get(params[0])
            self._rows = [(c["owner_user_id"],)] if c else []
            return

        if norm.startswith("SELECT 1 FROM cases c WHERE c.case_uuid"):
            cid, uid1, uid2 = params
            c = self.db["cases"].get(cid)
            ok = c is not None and (
                c["owner_user_id"] == uid1 or (cid, uid2) in self.db["case_assignments"]
            )
            self._rows = [(1,)] if ok else []
            return

        if norm.startswith("INSERT INTO case_assignments"):
            cid, uid = params
            self.db["case_assignments"].add((cid, uid))
            self.rowcount = 1
            return

        if norm.startswith("INSERT INTO persons"):
            pid, cid, name_enc, fp, iris = params
            self.db["persons"][pid] = {
                "person_uuid": pid,
                "case_uuid": cid,
                "full_name_encrypted": name_enc,
                "has_external_fp": fp,
                "has_external_iris": iris,
                "is_redacted": False,
            }
            self.rowcount = 1
            return

        if norm.startswith("SELECT case_uuid::text FROM persons WHERE person_uuid"):
            p = self.db["persons"].get(params[0])
            self._rows = [(p["case_uuid"],)] if p else []
            return

        if norm.startswith("INSERT INTO face_vectors"):
            vid, pid, iid, vlabel, qscore, qbin, vec, created = params
            arr = np.asarray(
                vec.to_numpy() if hasattr(vec, "to_numpy") else vec, dtype=np.float32
            )
            self.db["face_vectors"][vid] = {
                "vector_id": vid,
                "person_uuid": pid,
                "image_uuid": iid,
                "view_label": vlabel,
                "quality_score": qscore,
                "quality_bin": qbin,
                "embedding": arr,
                "created_at": created,
            }
            self.rowcount = 1
            return

        if norm.startswith("SELECT COUNT(*) FROM face_vectors fv JOIN persons"):
            uid1, uid2, case_filter, _, view_list, _ = params
            view_filter = set(view_list) if view_list is not None else None
            cnt = len(self._matching_acl_vectors(uid1, uid2, case_filter, view_filter))
            self._rows = [(cnt,)]
            return

        if norm.startswith(
            "SELECT fv.vector_id::text, fv.person_uuid::text, p.case_uuid::text, fv.image_uuid::text, fv.view_label, fv.quality_score, fv.quality_bin, (fv.embedding <=> %s) AS dist"
        ):
            qvec = np.asarray(
                params[0].to_numpy() if hasattr(params[0], "to_numpy") else params[0],
                dtype=np.float32,
            )
            uid1, uid2, case_filter, _, view_list, _, _, limit = params[1:]
            view_filter = set(view_list) if view_list is not None else None

            candidates = self._matching_acl_vectors(uid1, uid2, case_filter, view_filter)
            scored = []
            for fv in candidates:
                dist = float(1.0 - np.dot(fv["embedding"], qvec))
                p = self.db["persons"][fv["person_uuid"]]
                scored.append(
                    (
                        fv["vector_id"],
                        fv["person_uuid"],
                        p["case_uuid"],
                        fv["image_uuid"],
                        fv["view_label"],
                        fv["quality_score"],
                        fv["quality_bin"],
                        dist,
                    )
                )
            scored.sort(key=lambda r: r[7])
            self._rows = scored[: int(limit)]
            return

        if norm.startswith(
            "SELECT fv.vector_id::text, p.case_uuid::text FROM face_vectors fv JOIN persons p"
        ):
            if "fv.vector_id = ANY(%s::uuid[])" in norm:
                targets = set(params[0])
                rows = [
                    (fv["vector_id"], self.db["persons"][fv["person_uuid"]]["case_uuid"])
                    for fv in self.db["face_vectors"].values()
                    if fv["vector_id"] in targets
                ]
            elif "fv.person_uuid = %s::uuid" in norm:
                pid = params[0]
                rows = [
                    (fv["vector_id"], self.db["persons"][fv["person_uuid"]]["case_uuid"])
                    for fv in self.db["face_vectors"].values()
                    if fv["person_uuid"] == pid
                ]
            elif "p.case_uuid = %s::uuid" in norm:
                cid = params[0]
                rows = [
                    (fv["vector_id"], self.db["persons"][fv["person_uuid"]]["case_uuid"])
                    for fv in self.db["face_vectors"].values()
                    if self.db["persons"][fv["person_uuid"]]["case_uuid"] == cid
                ]
            else:  # pragma: no cover
                raise AssertionError(f"Unhandled delete select SQL: {norm}")
            self._rows = rows
            return

        if norm.startswith("DELETE FROM face_vectors WHERE vector_id = ANY"):
            targets = set(params[0])
            for vid in list(targets):
                if vid in self.db["face_vectors"]:
                    del self.db["face_vectors"][vid]
                    self.rowcount += 1
            return

        if norm.startswith("DELETE FROM face_vectors WHERE person_uuid = %s::uuid"):
            pid = params[0]
            for vid in [
                k for k, v in self.db["face_vectors"].items() if v["person_uuid"] == pid
            ]:
                del self.db["face_vectors"][vid]
                self.rowcount += 1
            return

        if norm.startswith("DELETE FROM image_records WHERE person_uuid = %s::uuid"):
            self.rowcount = 0
            return

        if norm.startswith("SELECT original_rel_path, derivative_rel_path FROM image_records"):
            self._rows = []
            return

        if norm.startswith("UPDATE persons SET full_name_encrypted = NULL"):
            pid = params[0]
            if pid in self.db["persons"]:
                self.db["persons"][pid]["full_name_encrypted"] = None
                self.db["persons"][pid]["is_redacted"] = True
                self.rowcount = 1
            return

        if norm.startswith("SELECT COUNT(*) FROM face_vectors;"):
            self._rows = [(len(self.db["face_vectors"]),)]
            return

        if norm.startswith("INSERT INTO search_log"):
            self.db["search_log"].append(params)
            self.rowcount = 1
            return

        if norm.startswith("UPDATE search_log SET hitl_decision"):
            decision, qid, uid, pid = params
            matched = 0
            for idx, entry in enumerate(self.db["search_log"]):
                if entry[1] == qid and entry[2] == uid and entry[3] == pid:
                    self.db["search_log"][idx] = (*entry[:5], decision)
                    matched += 1
            self.rowcount = matched
            return

        raise AssertionError(f"Unhandled SQL in FakePgCursor: {norm}")

    def _matching_acl_vectors(
        self,
        uid1: str,
        uid2: str,
        case_filter: str | None,
        view_filter: set[str] | None,
    ) -> list[dict[str, Any]]:
        out = []
        for fv in self.db["face_vectors"].values():
            p = self.db["persons"][fv["person_uuid"]]
            c = self.db["cases"][p["case_uuid"]]
            authorized = (
                c["owner_user_id"] == uid1
                or (c["case_uuid"], uid2) in self.db["case_assignments"]
            )
            if not authorized:
                continue
            if case_filter is not None and c["case_uuid"] != case_filter:
                continue
            if view_filter is not None and fv["view_label"] not in view_filter:
                continue
            out.append(fv)
        return out

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class FakePgConnection:
    def __init__(self) -> None:
        self.db: dict[str, Any] = {
            "ddl_log": [],
            "reindexed": 0,
            "users": {},
            "cases": {},
            "case_assignments": set(),
            "persons": {},
            "face_vectors": {},
            "search_log": [],
        }
        self.closed = False

    def cursor(self) -> FakePgCursor:
        return FakePgCursor(self.db)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class TestVectorStoragePgVector(unittest.TestCase):
    def test_pgvector_ddl_file_and_hnsw_index_present(self) -> None:
        sql_file = (
            Path(__file__).resolve().parents[1]
            / "vector_storage"
            / "sql"
            / "pgvector_schema.sql"
        )
        content = sql_file.read_text(encoding="utf-8")
        self.assertIn("CREATE EXTENSION IF NOT EXISTS vector;", content)
        self.assertIn("embedding vector(512) NOT NULL", content)
        self.assertIn("USING hnsw (embedding vector_cosine_ops)", content)
        self.assertIn("ON DELETE CASCADE", content)

        stmts = build_pgvector_schema_statements(dimension=512, m=32, ef_construction=128)
        joined = "\n".join(stmts)
        self.assertIsNotNone(re.search(r"USING hnsw \(embedding vector_cosine_ops\)", joined))

    def test_pgvector_store_add_search_acl_delete_and_erasure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_conn = FakePgConnection()
            cfg = PgVectorConfig(
                dsn="postgresql://localhost:5432/forensic_test",
                audit_log_path=Path(td) / "pg_audit.jsonl",
            )
            keys = EphemeralKeyProvider(
                {"audit_hmac_key": hashlib.sha256(b"pg-hmac").digest()}
            )
            store = PgVectorStore(
                cfg,
                connection_factory=lambda _dsn: fake_conn,
                key_provider=keys,
            )

            self.assertTrue(
                any(
                    "USING hnsw (embedding vector_cosine_ops)" in s
                    for s in fake_conn.db["ddl_log"]
                )
            )

            op_a = ActorContext(user_id="officer_a", role=Role.OPERATOR)
            op_b = ActorContext(user_id="officer_b", role=Role.OPERATOR)
            admin = ActorContext(user_id="admin_1", role=Role.ADMINISTRATOR)
            store.register_user(user_id=op_a.user_id, role=Role.OPERATOR, password_hash="h1")
            store.register_user(user_id=op_b.user_id, role=Role.OPERATOR, password_hash="h2")
            store.register_user(
                user_id=admin.user_id, role=Role.ADMINISTRATOR, password_hash="h3"
            )

            case_a = str(uuid.uuid4())
            case_b = str(uuid.uuid4())
            store.create_case(
                case_uuid=case_a,
                case_number="PG-CASE-1",
                owner_user_id=op_a.user_id,
                case_type=CaseType.INVESTIGATION,
            )
            store.create_case(
                case_uuid=case_b,
                case_number="PG-CASE-2",
                owner_user_id=op_b.user_id,
                case_type=CaseType.MISSING_PERSON,
            )

            pa = str(uuid.uuid4())
            pb = str(uuid.uuid4())
            store.register_person(person_uuid=pa, case_uuid=case_a, actor=op_a)
            store.register_person(person_uuid=pb, case_uuid=case_b, actor=op_b)

            vec_a = make_unit_vec(401)
            vec_b = make_unit_vec(402)
            rec_a = store.add_vector(
                make_req(pa, vec_a, view_label=ViewLabel.RIGHT_PROFILE), actor=op_a
            )
            rec_b = store.add_vector(
                make_req(pb, vec_b, view_label=ViewLabel.FRONTAL), actor=op_b
            )

            no_leak = store.search_persons(
                SearchQuery(query_embedding=vec_b, actor=op_a, top_k=5, min_score=0.5)
            )
            self.assertTrue(no_leak.no_match)

            hit = store.search_persons(
                SearchQuery(
                    query_embedding=perturb_vec(vec_a, noise_scale=0.01, seed=7),
                    actor=op_a,
                    top_k=5,
                    min_score=0.5,
                )
            )
            self.assertEqual(len(hit.candidates), 1)
            self.assertEqual(hit.candidates[0].person_uuid, pa)
            self.assertEqual(hit.candidates[0].best_view_label, ViewLabel.RIGHT_PROFILE)

            store.record_hitl_decision(
                query_uuid=hit.query_uuid,
                matched_person_uuid=pa,
                decision=HITLDecision.CONFIRM,
                actor=op_a,
            )

            with self.assertRaises(AuthorizationError):
                store.delete_vector(rec_b.vector_id, actor=op_a)

            del_res = store.delete_vector(rec_a.vector_id, actor=op_a)
            self.assertEqual(del_res.deleted_vectors, 1)
            self.assertEqual(del_res.remaining_vectors, 1)
            self.assertEqual(fake_conn.db["reindexed"], 1)

            receipt = store.atomic_erase_person(pb, actor=admin, reason="Lawful erasure")
            self.assertEqual(receipt.deleted_vectors, 1)
            self.assertTrue(fake_conn.db["persons"][pb]["is_redacted"])
            self.assertGreaterEqual(len(store.verify_audit_chain()), 4)

            store.close()
            self.assertTrue(fake_conn.closed)


if __name__ == "__main__":
    unittest.main()
