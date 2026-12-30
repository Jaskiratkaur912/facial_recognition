"""Computer-vision quality assessment package (Phase 2B — Slot B2 / Chunk 3)."""

from .quality import (
    MetricResult,
    QualityDependencyError,
    QualityError,
    QualityReport,
    QualityThresholds,
    assess_image_quality,
    check_blur,
    check_contrast,
    check_eye_distance,
    check_head_angle,
    check_lighting,
    check_occlusion,
)

__all__ = [
    "MetricResult",
    "QualityDependencyError",
    "QualityError",
    "QualityReport",
    "QualityThresholds",
    "assess_image_quality",
    "check_blur",
    "check_contrast",
    "check_eye_distance",
    "check_head_angle",
    "check_lighting",
    "check_occlusion",
]
