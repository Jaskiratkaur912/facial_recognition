"""Shared test helpers for Role 2 (vector_storage) unittest suite."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from vector_storage import (
    ActorContext,
    CaseType,
    EphemeralKeyProvider,
    FaissVectorStore,
    LocalStorageConfig,
    QualityBin,
    Role,
    VectorAddRequest,
    ViewLabel,
)


def make_unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec


def perturb_vec(base: np.ndarray, noise_scale: float = 0.08, seed: int = 999) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = base + rng.standard_normal(base.shape[0]).astype(np.float32) * noise_scale
    noisy /= np.linalg.norm(noisy)
    return noisy


def build_seeded_local_env(root: Path) -> dict[str, Any]:
    originals_dir = root / "originals"
    derivatives_dir = root / "derivatives"
    originals_dir.mkdir(parents=True, exist_ok=True)
    derivatives_dir.mkdir(parents=True, exist_ok=True)

    cfg = LocalStorageConfig(
        base_dir=root / "vault_db",
        use_sqlcipher=True,
        encrypt_faiss_index=True,
        originals_dir=originals_dir,
        derivatives_dir=derivatives_dir,
    )
    keys = EphemeralKeyProvider(
        {
            "sqlcipher_db_key": hashlib.sha256(b"test-sqlcipher-key").digest(),
            "faiss_index_key": hashlib.sha256(b"test-faiss-key").digest(),
            "audit_hmac_key": hashlib.sha256(b"test-hmac-key").digest(),
        }
    )
    store = FaissVectorStore(cfg, key_provider=keys)

    op_a = ActorContext(user_id="officer_a", role=Role.OPERATOR)
    op_b = ActorContext(user_id="officer_b", role=Role.OPERATOR)
    rev_a = ActorContext(user_id="reviewer_a", role=Role.REVIEWER)
    admin = ActorContext(user_id="admin_1", role=Role.ADMINISTRATOR)

    for actor in (op_a, op_b, rev_a, admin):
        store.register_user(
            user_id=actor.user_id,
            role=actor.role,
            password_hash="$argon2id$v=19$m=65536,t=3,p=4$dummyhash",
        )

    case_a = str(uuid.uuid4())
    case_b = str(uuid.uuid4())
    store.create_case(
        case_uuid=case_a,
        case_number="CASE-DL-2026-001",
        owner_user_id=op_a.user_id,
        case_type=CaseType.MISSING_PERSON,
        sanitised_desc_text="Adult male wearing dark jacket near ISBT",
    )
    store.create_case(
        case_uuid=case_b,
        case_number="CASE-DL-2026-002",
        owner_user_id=op_b.user_id,
        case_type=CaseType.INVESTIGATION,
        sanitised_desc_text="Confidential case owned by officer B",
    )
    store.assign_case(case_uuid=case_a, user_id=rev_a.user_id, actor=op_a)

    person_a1 = str(uuid.uuid4())
    person_a2 = str(uuid.uuid4())
    person_b1 = str(uuid.uuid4())

    store.register_person(
        person_uuid=person_a1,
        case_uuid=case_a,
        actor=op_a,
        full_name_encrypted=b"enc:Subject-A1-PII",
        has_external_fp=True,
    )
    store.register_person(
        person_uuid=person_a2,
        case_uuid=case_a,
        actor=op_a,
        full_name_encrypted=b"enc:Subject-A2-PII",
    )
    store.register_person(
        person_uuid=person_b1,
        case_uuid=case_b,
        actor=op_b,
        full_name_encrypted=b"enc:Subject-B1-PII",
    )

    return {
        "store": store,
        "config": cfg,
        "keys": keys,
        "op_a": op_a,
        "op_b": op_b,
        "rev_a": rev_a,
        "admin": admin,
        "case_a": case_a,
        "case_b": case_b,
        "person_a1": person_a1,
        "person_a2": person_a2,
        "person_b1": person_b1,
        "originals_dir": originals_dir,
        "derivatives_dir": derivatives_dir,
    }


def make_req(
    person_uuid: str,
    embedding: np.ndarray,
    *,
    view_label: str | ViewLabel = ViewLabel.FRONTAL,
    quality_score: float = 0.92,
    quality_bin: str | QualityBin = QualityBin.GOOD,
    vector_id: str | None = None,
    image_uuid: str | None = None,
) -> VectorAddRequest:
    return VectorAddRequest(
        vector_id=vector_id or str(uuid.uuid4()),
        person_uuid=person_uuid,
        image_uuid=image_uuid or str(uuid.uuid4()),
        embedding=embedding,
        view_label=view_label,
        quality_score=quality_score,
        quality_bin=quality_bin,
    )
