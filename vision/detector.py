from __future__ import annotations

import io
import uuid
from dataclasses import dataclass, field
from typing import Literal, Optional, Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError

DetectionStatus = Literal[
    "ok", "no_face", "multiple_faces", "corrupt_input", "model_error"
]


@dataclass(frozen=True)
class FaceDetection:
    face_index: int
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) clamped to image bounds
    confidence: float  # [0.0, 1.0]
    landmarks_5pt: Optional[tuple[tuple[float, float], ...]] = None


@dataclass(frozen=True)
class DetectionResult:
    image_uuid: uuid.UUID
    status: DetectionStatus
    image_width: int
    image_height: int
    detections: tuple[FaceDetection, ...] = field(default_factory=tuple)
    error_detail: Optional[str] = None


class VaultReader(Protocol):
    def read_working_verified(self, image_uuid: uuid.UUID) -> bytes: ...


class FaceDetectorBackend(Protocol):
    def detect_array(self, rgb_image: np.ndarray) -> list[FaceDetection]: ...


def _decode_rgb(image_bytes: bytes) -> np.ndarray:
    """Decode sanitised PNG bytes safely (enforces MAX_IMAGE_PIXELS externally)."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _clamp_bbox(
    bbox: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    return (
        max(0, min(int(x1), width)),
        max(0, min(int(y1), height)),
        max(0, min(int(x2), width)),
        max(0, min(int(y2), height)),
    )


def detect_faces_from_vault(
    image_uuid: uuid.UUID,
    vault: VaultReader,
    backend: FaceDetectorBackend,
    min_confidence: float = 0.5,
) -> DetectionResult:
    """Run offline face localisation on a verified vault image."""
    try:
        raw_bytes = vault.read_working_verified(image_uuid)
        rgb = _decode_rgb(raw_bytes)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return DetectionResult(
            image_uuid=image_uuid,
            status="corrupt_input",
            image_width=0,
            image_height=0,
            error_detail=str(exc),
        )

    height, width = rgb.shape[:2]
    raw_detections = backend.detect_array(rgb)

    filtered = [d for d in raw_detections if d.confidence >= min_confidence]
    filtered.sort(key=lambda d: d.confidence, reverse=True)

    normalised = tuple(
        FaceDetection(
            face_index=idx,
            bbox=_clamp_bbox(det.bbox, width, height),
            confidence=float(det.confidence),
            landmarks_5pt=det.landmarks_5pt,
        )
        for idx, det in enumerate(filtered)
    )

    if not normalised:
        status: DetectionStatus = "no_face"
    elif len(normalised) > 1:
        status = "multiple_faces"
    else:
        status = "ok"

    return DetectionResult(
        image_uuid=image_uuid,
        status=status,
        image_width=width,
        image_height=height,
        detections=normalised,
    )