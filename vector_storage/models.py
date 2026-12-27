"""Pydantic models and domain enums aligned with Consolidated Baseline Design v6.0."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


MANDATORY_HITL_BANNER = (
    "Possible investigative lead only — mandatory Human-in-the-Loop (HITL) "
    "verification required. Similarity scores do not constitute legal identity."
)


class Role(str, Enum):
    ADMINISTRATOR = "Administrator"
    OPERATOR = "Operator"
    REVIEWER = "Reviewer"


class CaseType(str, Enum):
    MISSING_PERSON = "MissingPerson"
    UNIDENTIFIED_BODY = "UnidentifiedBody"
    INVESTIGATION = "Investigation"
    RESEARCH_SYNTHETIC = "ResearchSynthetic"


class ViewLabel(str, Enum):
    FRONTAL = "Frontal"
    LEFT_PROFILE = "Left_Profile"
    RIGHT_PROFILE = "Right_Profile"
    OBLIQUE = "Oblique"
    UNKNOWN = "Unknown"


class QualityBin(str, Enum):
    GOOD = "Good"
    FAIR = "Fair"
    POOR = "Poor"


class ConfidenceBand(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class HITLDecision(str, Enum):
    CONFIRM = "Confirm"
    DISMISS = "Dismiss"
    UNCERTAIN = "Uncertain"


class ActorContext(BaseModel):
    """Authenticated caller identity used for RBAC + row-level ACL enforcement."""

    user_id: str = Field(..., min_length=1, max_length=64)
    role: Role


class VectorAddRequest(BaseModel):
    """Input payload for adding a single 512-d face embedding to the vector store."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_id: str | None = None
    person_uuid: str
    image_uuid: str
    embedding: Any
    view_label: str | ViewLabel = ViewLabel.UNKNOWN
    quality_score: float
    quality_bin: str | QualityBin = QualityBin.GOOD
    is_generative_synthetic: bool = False
    source_vault: str = "originals"


class VectorRecord(BaseModel):
    """Stored face vector metadata (and optional embedding) returned by store lookups."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_id: str
    person_uuid: str
    case_uuid: str
    image_uuid: str
    view_label: ViewLabel
    quality_score: float
    quality_bin: QualityBin
    created_at: datetime | str
    embedding: np.ndarray | None = None


class SearchQuery(BaseModel):
    """Parameters for ACL-scoped cosine similarity search."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    query_embedding: Any
    actor: ActorContext
    top_k: int = Field(default=5, ge=1, le=100)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    case_uuid: str | None = None
    view_labels: list[ViewLabel] | None = None
    query_uuid: str | None = None
    log_search: bool = True


class VectorHit(BaseModel):
    """Raw per-vector similarity match prior to per-person MAX aggregation."""

    vector_id: str
    person_uuid: str
    case_uuid: str
    image_uuid: str
    view_label: ViewLabel
    quality_score: float
    quality_bin: QualityBin
    similarity_score: float


class PersonMatchCandidate(BaseModel):
    """Aggregated per-person candidate shortlist entry (max score across person views)."""

    rank: int
    person_uuid: str
    case_uuid: str
    best_similarity_score: float
    confidence_band: ConfidenceBand
    best_vector_id: str
    best_image_uuid: str
    best_view_label: ViewLabel
    best_quality_score: float
    best_quality_bin: QualityBin
    matched_view_count: int
    caveats: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    """Top-K HITL-ready candidate shortlist response."""

    query_uuid: str
    advisory_notice: str = MANDATORY_HITL_BANNER
    threshold_applied: float
    total_authorized_vectors: int
    elapsed_ms: float
    candidates: list[PersonMatchCandidate]
    no_match: bool


class DeleteResult(BaseModel):
    """Summary of vector deletion and HNSW index compaction."""

    deleted_vectors: int
    compacted: bool
    remaining_vectors: int


class ErasureReceipt(BaseModel):
    """Audit receipt for atomic DPDP Act 2023 / BSA 2023 Sec. 63 erasure."""

    target_type: Literal["person", "case"]
    target_uuid: str
    deleted_vectors: int
    deleted_images: int
    deleted_files: int
    pii_redacted: bool
    person_row_purged: bool
    tombstone_audit_hmac: str
