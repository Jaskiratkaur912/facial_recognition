"""Abstract VectorStore interface and shared forensic domain helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from .audit import AuditEntry
from .config import SearchPolicyConfig
from .exceptions import AuthorizationError
from .models import (
    ActorContext,
    CaseType,
    ConfidenceBand,
    DeleteResult,
    ErasureReceipt,
    HITLDecision,
    PersonMatchCandidate,
    QualityBin,
    Role,
    SearchQuery,
    SearchResponse,
    VectorAddRequest,
    VectorHit,
    VectorRecord,
    ViewLabel,
)
from .validation import safe_resolve_within

NON_FRONTAL_VIEWS = {
    ViewLabel.LEFT_PROFILE,
    ViewLabel.RIGHT_PROFILE,
    ViewLabel.OBLIQUE,
    ViewLabel.UNKNOWN,
}


def require_write_role(actor: ActorContext) -> None:
    """Enforce RBAC write permission: Reviewers are strictly read-only."""
    if actor.role == Role.REVIEWER:
        raise AuthorizationError(
            f"Reviewer '{actor.user_id}' has read-only permissions and cannot mutate face vectors"
        )


def require_erase_role(actor: ActorContext) -> None:
    """Enforce RBAC permission for vector deletion and DPDP atomic erasure."""
    if actor.role == Role.REVIEWER:
        raise AuthorizationError(
            f"Reviewer '{actor.user_id}' cannot delete or erase records"
        )


def classify_confidence(score: float, policy: SearchPolicyConfig) -> ConfidenceBand:
    """Map cosine similarity score to a calibrated confidence band."""
    if score >= policy.high_confidence_threshold:
        return ConfidenceBand.HIGH
    if score >= policy.medium_confidence_threshold:
        return ConfidenceBand.MEDIUM
    return ConfidenceBand.LOW


def aggregate_person_matches(
    hits: Sequence[VectorHit],
    *,
    top_k: int,
    threshold: float,
    policy: SearchPolicyConfig,
) -> list[PersonMatchCandidate]:
    """Group individual vector hits by person_uuid and retain max similarity per person.

    Per Section 6 of the technical specification, per-photo embeddings are never
    averaged; each person's score is the maximum similarity across their views.
    """
    grouped: dict[str, list[VectorHit]] = defaultdict(list)
    for hit in hits:
        grouped[hit.person_uuid].append(hit)

    candidates: list[PersonMatchCandidate] = []
    for person_uuid, person_hits in grouped.items():
        best_hit = max(
            person_hits,
            key=lambda h: (h.similarity_score, h.quality_score, h.vector_id),
        )
        if best_hit.similarity_score < threshold:
            continue

        matched_views = sum(1 for h in person_hits if h.similarity_score >= threshold)
        band = classify_confidence(best_hit.similarity_score, policy)

        caveats: list[str] = []
        if best_hit.view_label in NON_FRONTAL_VIEWS:
            caveats.append(
                f"Non-frontal best match ({best_hit.view_label.value}); verify facial geometry across views"
            )
        if best_hit.quality_bin == QualityBin.FAIR:
            caveats.append(
                "Best matching reference image has Fair quality; inspect original vault record"
            )
        if band == ConfidenceBand.LOW:
            caveats.append(
                "Low similarity lead; treat with elevated caution during human review"
            )

        candidates.append(
            PersonMatchCandidate(
                rank=0,
                person_uuid=person_uuid,
                case_uuid=best_hit.case_uuid,
                best_similarity_score=round(float(best_hit.similarity_score), 6),
                confidence_band=band,
                best_vector_id=best_hit.vector_id,
                best_image_uuid=best_hit.image_uuid,
                best_view_label=best_hit.view_label,
                best_quality_score=best_hit.quality_score,
                best_quality_bin=best_hit.quality_bin,
                matched_view_count=matched_views,
                caveats=caveats,
            )
        )

    candidates.sort(
        key=lambda c: (-c.best_similarity_score, -c.best_quality_score, c.person_uuid)
    )
    shortlisted = candidates[:top_k]
    for rank, candidate in enumerate(shortlisted, start=1):
        candidate.rank = rank
    return shortlisted


def delete_vault_files(
    file_refs: Sequence[tuple[str | None, str | None]],
    *,
    originals_dir: Path | None,
    derivatives_dir: Path | None,
) -> int:
    """Safely delete associated original and derivative image files for atomic erasure."""
    deleted = 0
    for orig_rel, deriv_rel in file_refs:
        if orig_rel and originals_dir is not None:
            deleted += _unlink_safe(originals_dir, orig_rel)
        if deriv_rel and derivatives_dir is not None:
            deleted += _unlink_safe(derivatives_dir, deriv_rel)
    return deleted


def _unlink_safe(root_dir: Path, rel_path: str) -> int:
    target = safe_resolve_within(root_dir, rel_path)
    if not target.exists():
        return 0
    try:
        target.chmod(0o600)
    except OSError:
        pass
    target.unlink()
    # Prune empty UUID subdirectories up to root_dir without removing root_dir itself
    root_resolved = root_dir.resolve()
    parent = target.parent
    while parent != root_resolved:
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent
    return 1


class BaseVectorStore(ABC):
    """Unified interface implemented by Local (FAISS) and Server (pgvector) backends."""

    @abstractmethod
    def register_user(self, *, user_id: str, role: Role, password_hash: str) -> None:
        ...

    @abstractmethod
    def create_case(
        self,
        *,
        case_uuid: str,
        case_number: str,
        owner_user_id: str,
        case_type: CaseType,
        sanitised_desc_text: str | None = None,
    ) -> None:
        ...

    @abstractmethod
    def assign_case(self, *, case_uuid: str, user_id: str, actor: ActorContext) -> None:
        ...

    @abstractmethod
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
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def add_vector(self, request: VectorAddRequest, *, actor: ActorContext) -> VectorRecord:
        ...

    @abstractmethod
    def add_vectors_batch(
        self, requests: Sequence[VectorAddRequest], *, actor: ActorContext
    ) -> list[VectorRecord]:
        ...

    @abstractmethod
    def get_vector(
        self,
        vector_id: str,
        *,
        actor: ActorContext,
        include_embedding: bool = False,
    ) -> VectorRecord:
        ...

    @abstractmethod
    def list_person_vectors(
        self,
        person_uuid: str,
        *,
        actor: ActorContext,
        include_embeddings: bool = False,
    ) -> list[VectorRecord]:
        ...

    @abstractmethod
    def search_vectors(self, query: SearchQuery) -> list[VectorHit]:
        ...

    @abstractmethod
    def search_persons(self, query: SearchQuery) -> SearchResponse:
        ...

    @abstractmethod
    def record_hitl_decision(
        self,
        *,
        query_uuid: str,
        matched_person_uuid: str,
        decision: HITLDecision,
        actor: ActorContext,
        similarity_score: float | None = None,
    ) -> str:
        ...

    @abstractmethod
    def delete_vector(
        self,
        vector_id: str,
        *,
        actor: ActorContext,
        reason: str = "manual_delete",
        compact: bool = True,
    ) -> DeleteResult:
        ...

    @abstractmethod
    def delete_vectors(
        self,
        vector_ids: Sequence[str],
        *,
        actor: ActorContext,
        reason: str = "batch_delete",
        compact: bool = True,
    ) -> DeleteResult:
        ...

    @abstractmethod
    def delete_by_image(
        self,
        image_uuid: str,
        *,
        actor: ActorContext,
        reason: str = "image_delete",
        compact: bool = True,
    ) -> DeleteResult:
        ...

    @abstractmethod
    def delete_by_person(
        self,
        person_uuid: str,
        *,
        actor: ActorContext,
        reason: str = "person_delete",
        compact: bool = True,
    ) -> DeleteResult:
        ...

    @abstractmethod
    def delete_by_case(
        self,
        case_uuid: str,
        *,
        actor: ActorContext,
        reason: str = "case_delete",
        compact: bool = True,
    ) -> DeleteResult:
        ...

    @abstractmethod
    def atomic_erase_person(
        self,
        person_uuid: str,
        *,
        actor: ActorContext,
        reason: str,
        purge_person_row: bool = False,
    ) -> ErasureReceipt:
        ...

    @abstractmethod
    def atomic_erase_case(
        self,
        case_uuid: str,
        *,
        actor: ActorContext,
        reason: str,
    ) -> ErasureReceipt:
        ...

    @abstractmethod
    def count_vectors(self, *, actor: ActorContext | None = None) -> int:
        ...

    @abstractmethod
    def verify_audit_chain(self) -> list[AuditEntry]:
        ...

    @abstractmethod
    def close(self) -> None:
        ...
