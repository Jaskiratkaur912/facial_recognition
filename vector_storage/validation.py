"""Input validation, L2 normalization, UUIDv4 checks, and synthetic/quality guards."""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .exceptions import QualityGateError, SyntheticBlockedError, ValidationError
from .models import QualityBin, VectorAddRequest, ViewLabel

EMBEDDING_DIM = 512
_NORM_EPS = 1e-6


def validate_uuid(value: str, field_name: str, *, require_v4: bool = True) -> str:
    """Validate canonical UUID string (and enforce UUIDv4 to prevent IDOR enumeration)."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field_name} must be a non-empty UUID string")
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise ValidationError(f"{field_name} is not a valid UUID: {value!r}") from exc
    if require_v4 and parsed.version != 4:
        raise ValidationError(
            f"{field_name} must be a non-sequential UUIDv4 (got version {parsed.version})"
        )
    return str(parsed)


def validate_and_normalize_embedding(
    embedding: Any,
    *,
    expected_dim: int = EMBEDDING_DIM,
) -> np.ndarray:
    """Validate shape/finiteness and return a contiguous 1D float32 L2-unit vector."""
    try:
        arr = np.asarray(embedding, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Embedding could not be converted to float32 array") from exc

    if arr.ndim != 1 or arr.shape[0] != expected_dim:
        raise ValidationError(
            f"Embedding must have shape ({expected_dim},), got {arr.shape}"
        )

    if not np.all(np.isfinite(arr)):
        raise ValidationError("Embedding contains NaN or infinite values")

    norm = float(np.linalg.norm(arr))
    if norm < _NORM_EPS:
        raise ValidationError("Embedding has near-zero L2 norm and cannot be normalized")

    normalized = (arr / norm).astype(np.float32, copy=False)
    return np.ascontiguousarray(normalized, dtype=np.float32)


def validate_view_label(view_label: str | ViewLabel) -> ViewLabel:
    """Validate multi-view label and block forensic sketches from biometric matching."""
    raw = view_label.value if isinstance(view_label, ViewLabel) else str(view_label)
    if raw == "Sketch":
        raise SyntheticBlockedError(
            "Sketch exhibits are barred from automated facial vector indexing (Add-On A guardrail)"
        )
    try:
        return ViewLabel(raw)
    except ValueError as exc:
        allowed = ", ".join(v.value for v in ViewLabel)
        raise ValidationError(
            f"Invalid view_label {raw!r}; allowed values: {allowed}"
        ) from exc


def validate_quality_gate(
    quality_score: float,
    quality_bin: str | QualityBin,
    *,
    enforce_gate: bool = True,
    min_quality_score: float = 0.0,
) -> tuple[float, QualityBin]:
    """Enforce finite quality score and block Poor-quality inputs when gate is enabled."""
    if not isinstance(quality_score, (int, float)) or isinstance(quality_score, bool):
        raise ValidationError("quality_score must be a numeric float")
    score = float(quality_score)
    if not math.isfinite(score) or score < 0.0:
        raise ValidationError("quality_score must be finite and non-negative")

    raw_bin = quality_bin.value if isinstance(quality_bin, QualityBin) else str(quality_bin)
    try:
        parsed_bin = QualityBin(raw_bin)
    except ValueError as exc:
        raise ValidationError(f"Invalid quality_bin {raw_bin!r}") from exc

    if enforce_gate:
        if parsed_bin == QualityBin.POOR:
            raise QualityGateError(
                "Images classified as 'Poor' must abstain from gallery vector indexing"
            )
        if score < min_quality_score:
            raise QualityGateError(
                f"quality_score {score:.4f} is below required minimum {min_quality_score:.4f}"
            )
    return score, parsed_bin


def validate_add_request(
    req: VectorAddRequest,
    *,
    expected_dim: int = EMBEDDING_DIM,
    enforce_quality_gate: bool = True,
    min_quality_score: float = 0.0,
    require_uuidv4: bool = True,
) -> tuple[str, str, str, np.ndarray, ViewLabel, float, QualityBin]:
    """Validate an entire vector ingestion payload before touching database or HNSW."""
    if req.is_generative_synthetic:
        raise SyntheticBlockedError(
            "Generative/age-progressed synthetic faces are architecturally blocked from vector indexing"
        )
    vault_lower = req.source_vault.strip().lower().replace("\\", "/")
    if "research_derivatives" in vault_lower or "synthetic" in vault_lower:
        raise SyntheticBlockedError(
            f"Source vault {req.source_vault!r} is quarantined from biometric vector indexing"
        )

    vector_id = (
        validate_uuid(req.vector_id, "vector_id", require_v4=require_uuidv4)
        if req.vector_id is not None
        else str(uuid.uuid4())
    )
    person_uuid = validate_uuid(req.person_uuid, "person_uuid", require_v4=require_uuidv4)
    image_uuid = validate_uuid(req.image_uuid, "image_uuid", require_v4=require_uuidv4)
    normalized = validate_and_normalize_embedding(req.embedding, expected_dim=expected_dim)
    view_label = validate_view_label(req.view_label)
    score, quality_bin = validate_quality_gate(
        req.quality_score,
        req.quality_bin,
        enforce_gate=enforce_quality_gate,
        min_quality_score=min_quality_score,
    )
    return vector_id, person_uuid, image_uuid, normalized, view_label, score, quality_bin


def safe_resolve_within(root_dir: Path, relative_path: str) -> Path:
    """Resolve a stored relative path strictly inside root_dir to prevent ../ traversal."""
    if not relative_path or Path(relative_path).is_absolute():
        raise ValidationError(f"Invalid relative storage path: {relative_path!r}")
    root_resolved = root_dir.resolve()
    candidate = (root_resolved / relative_path).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValidationError(
            f"Path traversal detected: {relative_path!r} escapes {root_resolved}"
        ) from exc
    return candidate
