"""Image & landmark quality triage — 6-dimension checks (FR-07 / Chunk 3).

Dimensions implemented:
1. Blur: resize ROI to standard width, mild Gaussian smoothing (suppresses noise),
   then OpenCV Laplacian variance.
2. Lighting: average grayscale brightness (0–255) + near-black / near-white clipping.
3. Contrast: standard deviation of the grayscale image.
4. Eye distance (inter-ocular resolution): pixel distance between left & right eye
   landmarks (< 18 px is Poor per Blueprint v6.0 Sec. 6.3).
5. Head angle (yaw, pitch, roll in degrees): yaw > 60 deg is Poor per Sec. 6.3.
6. Occlusion: reads `occluded` from `vision/landmarks.py`. When `occluded is None`
   ("not checked"), reports `"Not Checked"` and adds a warning — never pretends clear.

`landmarks.py` contract supported (both dict and object/dataclass):
- `get_landmarks(image_bgr)` returns: `status`, `points` (x, y pixels),
  `head_angle` (yaw, pitch, roll in degrees), `unreliable`, `occluded` (`None` = not checked).
- `get_ratios(result)` returns ratios, or `None` values if unreliable.

Important notes:
- Default thresholds in `QualityThresholds` are TEMPORARY until calibrated on
  consented test photographs.
- Only 8-bit unsigned (`uint8`) images are accepted; non-uint8 arrays raise `QualityError`.
- Minimum face-crop size (`min_crop_size`, default 32x32 px) is enforced.
- Never imputes missing/occluded keypoints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Optional, Tuple, Union

import numpy as np

QualityRating = Literal["Good", "Fair", "Poor", "Not Checked"]
BBox = Tuple[int, int, int, int]  # (x1, y1, x2, y2)


class QualityError(Exception):
    """Base error raised for invalid quality-check inputs."""


class QualityDependencyError(QualityError):
    """Raised when required OpenCV dependency (`opencv-python-headless`) is missing."""


@dataclass(frozen=True)
class QualityThresholds:
    """Temporary, configurable cut-offs for Good / Fair / Poor quality ratings.

    Calibrate these values against consented test photos before operational use.
    """

    # Standardisation & input floors
    standard_width: int = 160
    min_crop_size: int = 32

    # 1. Blur — variance of Laplacian after resize + mild Gaussian denoise (higher = sharper)
    blur_gaussian_kernel: int = 5
    blur_good_min: float = 100.0
    blur_fair_min: float = 40.0

    # 2. Lighting — mean grayscale intensity in [0, 255]
    brightness_good_min: float = 70.0
    brightness_good_max: float = 190.0
    brightness_fair_min: float = 40.0
    brightness_fair_max: float = 220.0

    # Lighting clipping — large near-black or near-white regions
    near_black_max: int = 15
    near_white_min: int = 240
    clipped_fair_ratio: float = 0.15  # >= 15% clipped -> Fair
    clipped_poor_ratio: float = 0.30  # >= 30% clipped -> Poor

    # 3. Contrast — std dev of grayscale intensity (higher = more contrast)
    contrast_good_min: float = 40.0
    contrast_fair_min: float = 20.0

    # 4. Eye distance (inter-ocular resolution in pixels; spec floor = 18 px)
    interocular_good_min: float = 40.0
    interocular_fair_min: float = 18.0

    # 5. Head angle limits in degrees (spec limit: yaw > 60 deg -> Poor)
    yaw_good_max: float = 20.0
    yaw_fair_max: float = 60.0
    pitch_good_max: float = 15.0
    pitch_fair_max: float = 30.0
    roll_good_max: float = 15.0
    roll_fair_max: float = 30.0


@dataclass(frozen=True)
class MetricResult:
    """Single quality dimension measurement and rating."""

    name: str
    value: Optional[float]
    rating: QualityRating
    diagnostic: str
    details: dict | None = None

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "value": round(self.value, 4) if self.value is not None else None,
            "rating": self.rating,
            "diagnostic": self.diagnostic,
            "details": self.details,
        }


@dataclass(frozen=True)
class QualityReport:
    """Combined 3-dim (image-only) or 6-dim (image + landmarks) quality report."""

    blur: MetricResult
    lighting: MetricResult
    contrast: MetricResult
    overall_rating: QualityRating
    roi_used: Optional[BBox]
    warnings: Tuple[str, ...]
    eye_distance: Optional[MetricResult] = None
    head_angle: Optional[MetricResult] = None
    occlusion: Optional[MetricResult] = None
    landmark_unreliable: Optional[bool] = None
    is_temporary_thresholds: bool = True

    def as_dict(self) -> dict:
        """Serialisable dictionary representation for FastAPI / reports."""
        return {
            "blur": self.blur.as_dict(),
            "lighting": self.lighting.as_dict(),
            "contrast": self.contrast.as_dict(),
            "eye_distance": self.eye_distance.as_dict() if self.eye_distance is not None else None,
            "head_angle": self.head_angle.as_dict() if self.head_angle is not None else None,
            "occlusion": self.occlusion.as_dict() if self.occlusion is not None else None,
            "landmark_unreliable": self.landmark_unreliable,
            "overall_rating": self.overall_rating,
            "roi_used": list(self.roi_used) if self.roi_used is not None else None,
            "warnings": list(self.warnings),
            "is_temporary_thresholds": self.is_temporary_thresholds,
        }


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from either a dict-like result or an object/dataclass."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _import_cv2():
    try:
        import cv2  # type: ignore[import-untyped]
    except ImportError as exc:
        raise QualityDependencyError(
            "OpenCV (opencv-python-headless) is required for image quality checking."
        ) from exc
    return cv2


def _ensure_grayscale(image: np.ndarray) -> np.ndarray:
    """Validate uint8 dtype and convert 2D grayscale or 3/4-channel BGR/BGRA to 2D uint8."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise QualityError("Image array must be a non-empty NumPy ndarray.")
    if image.dtype != np.uint8:
        raise QualityError(
            f"Unsupported image dtype {image.dtype}; expected uint8 (0–255). "
            "Convert 16-bit or float images explicitly before quality scoring."
        )
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] in (3, 4):
        bgr = image[:, :, :3]
        try:
            cv2 = _import_cv2()
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        except QualityDependencyError:
            b = bgr[:, :, 0].astype(np.float64)
            g = bgr[:, :, 1].astype(np.float64)
            r = bgr[:, :, 2].astype(np.float64)
            return np.clip(0.114 * b + 0.587 * g + 0.299 * r, 0, 255).astype(np.uint8)
    raise QualityError(f"Unsupported image shape for quality analysis: {image.shape}")


def _decode_input(image_input: Union[bytes, np.ndarray]) -> np.ndarray:
    """Decode JPEG/PNG bytes (e.g. from PhotoVault.read_working_verified) or accept ndarray."""
    if isinstance(image_input, np.ndarray):
        return _ensure_grayscale(image_input)

    if isinstance(image_input, (bytes, bytearray)):
        if not image_input:
            raise QualityError("Image bytes cannot be empty.")
        cv2 = _import_cv2()
        buf = np.frombuffer(image_input, dtype=np.uint8)
        decoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if decoded is None or decoded.size == 0:
            raise QualityError("Could not decode image bytes into a valid JPEG/PNG image.")
        return _ensure_grayscale(decoded)

    raise QualityError(f"Unsupported image input type: {type(image_input).__name__}")


def _crop_face_roi(
    gray: np.ndarray,
    face_bbox: Optional[BBox],
    min_crop_size: int,
) -> Tuple[np.ndarray, Optional[BBox]]:
    h, w = gray.shape[:2]
    if face_bbox is None:
        if h < min_crop_size or w < min_crop_size:
            raise QualityError(
                f"Image ({w}x{h}) is smaller than minimum size ({min_crop_size}x{min_crop_size})."
            )
        return gray, None

    if len(face_bbox) != 4:
        raise QualityError("face_bbox must be a 4-tuple (x1, y1, x2, y2).")
    x1, y1, x2, y2 = (int(v) for v in face_bbox)
    x1_c = max(0, min(w, x1))
    y1_c = max(0, min(h, y1))
    x2_c = max(0, min(w, x2))
    y2_c = max(0, min(h, y2))
    crop_w = x2_c - x1_c
    crop_h = y2_c - y1_c
    if crop_w <= 0 or crop_h <= 0:
        raise QualityError(f"face_bbox {face_bbox} yields an empty crop for image size ({w}x{h}).")
    if crop_w < min_crop_size or crop_h < min_crop_size:
        raise QualityError(
            f"Face crop ({crop_w}x{crop_h}) is smaller than minimum allowed "
            f"({min_crop_size}x{min_crop_size})."
        )
    return gray[y1_c:y2_c, x1_c:x2_c], (x1_c, y1_c, x2_c, y2_c)


def _worst_rating(*ratings: QualityRating) -> QualityRating:
    scored = [r for r in ratings if r != "Not Checked"]
    if not scored:
        return "Not Checked"
    if "Poor" in scored:
        return "Poor"
    if "Fair" in scored:
        return "Fair"
    return "Good"


def _resize_to_standard_width(gray: np.ndarray, target_width: int, cv2) -> np.ndarray:
    """Resize grayscale ROI to `target_width` keeping aspect ratio."""
    h, w = gray.shape[:2]
    if w == target_width or target_width <= 0:
        return gray
    new_h = max(1, int(round(h * (target_width / float(w)))))
    interp = cv2.INTER_AREA if target_width < w else cv2.INTER_LINEAR
    return cv2.resize(gray, (target_width, new_h), interpolation=interp)


def check_blur(
    gray: np.ndarray,
    thresholds: QualityThresholds = QualityThresholds(),
) -> MetricResult:
    """Dimension 1: sharpness via standard-width resize, Gaussian denoise, and Laplacian variance."""
    gray_2d = _ensure_grayscale(gray)
    cv2 = _import_cv2()

    resized = _resize_to_standard_width(gray_2d, thresholds.standard_width, cv2)
    k = thresholds.blur_gaussian_kernel
    if k % 2 == 0 or k < 3:
        k = 5
    denoised = cv2.GaussianBlur(resized, (k, k), 0)
    variance = float(cv2.Laplacian(denoised, cv2.CV_64F).var())

    if variance >= thresholds.blur_good_min:
        rating: QualityRating = "Good"
        diagnostic = "Sharp image; Laplacian variance meets Good threshold."
    elif variance >= thresholds.blur_fair_min:
        rating = "Fair"
        diagnostic = "Mild blur detected; consider re-capturing if possible."
    else:
        rating = "Poor"
        diagnostic = "Severe blur detected; hold camera steady and re-capture."

    return MetricResult(
        name="blur",
        value=variance,
        rating=rating,
        diagnostic=diagnostic,
        details={
            "standard_width": thresholds.standard_width,
            "gaussian_kernel": k,
            "original_shape": list(gray_2d.shape),
            "scored_shape": list(resized.shape),
        },
    )


def check_lighting(
    gray: np.ndarray,
    thresholds: QualityThresholds = QualityThresholds(),
) -> MetricResult:
    """Dimension 2: illumination via mean brightness and clipped near-black / near-white areas."""
    gray_2d = _ensure_grayscale(gray)
    mean_brightness = float(np.mean(gray_2d))
    near_black_ratio = float(np.mean(gray_2d <= thresholds.near_black_max))
    near_white_ratio = float(np.mean(gray_2d >= thresholds.near_white_min))

    if thresholds.brightness_good_min <= mean_brightness <= thresholds.brightness_good_max:
        mean_rating: QualityRating = "Good"
        mean_diag = "Balanced average illumination."
    elif mean_brightness < thresholds.brightness_fair_min:
        mean_rating = "Poor"
        mean_diag = "Image is too dark; increase lighting or re-capture."
    elif mean_brightness > thresholds.brightness_fair_max:
        mean_rating = "Poor"
        mean_diag = "Image is too bright / overexposed; reduce glare and re-capture."
    elif mean_brightness < thresholds.brightness_good_min:
        mean_rating = "Fair"
        mean_diag = "Image is slightly dark."
    else:
        mean_rating = "Fair"
        mean_diag = "Image is slightly bright."

    clip_notes: list[str] = []
    clip_rating: QualityRating = "Good"
    if near_black_ratio >= thresholds.clipped_poor_ratio:
        clip_rating = "Poor"
        clip_notes.append(f"large near-black area ({near_black_ratio * 100:.1f}%)")
    elif near_black_ratio >= thresholds.clipped_fair_ratio:
        clip_rating = _worst_rating(clip_rating, "Fair")
        clip_notes.append(f"noticeable near-black area ({near_black_ratio * 100:.1f}%)")

    if near_white_ratio >= thresholds.clipped_poor_ratio:
        clip_rating = "Poor"
        clip_notes.append(f"large near-white area ({near_white_ratio * 100:.1f}%)")
    elif near_white_ratio >= thresholds.clipped_fair_ratio:
        clip_rating = _worst_rating(clip_rating, "Fair")
        clip_notes.append(f"noticeable near-white area ({near_white_ratio * 100:.1f}%)")

    final_rating = _worst_rating(mean_rating, clip_rating)
    diagnostic = f"{mean_diag} Clipped regions: {', '.join(clip_notes)}." if clip_notes else mean_diag

    return MetricResult(
        name="lighting",
        value=mean_brightness,
        rating=final_rating,
        diagnostic=diagnostic,
        details={
            "near_black_ratio": round(near_black_ratio, 4),
            "near_white_ratio": round(near_white_ratio, 4),
        },
    )


def check_contrast(
    gray: np.ndarray,
    thresholds: QualityThresholds = QualityThresholds(),
) -> MetricResult:
    """Dimension 3: contrast via standard deviation of grayscale intensities."""
    gray_2d = _ensure_grayscale(gray)
    std_dev = float(np.std(gray_2d))

    if std_dev >= thresholds.contrast_good_min:
        rating: QualityRating = "Good"
        diagnostic = "Adequate tonal contrast."
    elif std_dev >= thresholds.contrast_fair_min:
        rating = "Fair"
        diagnostic = "Low contrast; image appears somewhat flat."
    else:
        rating = "Poor"
        diagnostic = "Very flat/low contrast; details may be washed out."

    return MetricResult(name="contrast", value=std_dev, rating=rating, diagnostic=diagnostic)


def _extract_eye_points(
    points: Any,
    eye_indices: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Extract (left_eye, right_eye) pixel coordinates from a landmarks `points` structure."""
    if points is None:
        return None

    if isinstance(points, dict):
        left = points.get("left_eye")
        right = points.get("right_eye")
        if left is not None and right is not None and len(left) >= 2 and len(right) >= 2:
            return (float(left[0]), float(left[1])), (float(right[0]), float(right[1]))
        return None

    if isinstance(points, (list, tuple)):
        idx_l, idx_r = eye_indices if eye_indices is not None else (0, 1)
        if max(idx_l, idx_r) >= len(points) or min(idx_l, idx_r) < 0:
            return None
        left = points[idx_l]
        right = points[idx_r]
        if len(left) >= 2 and len(right) >= 2:
            return (float(left[0]), float(left[1])), (float(right[0]), float(right[1]))
    return None


def check_eye_distance(
    landmark_result: Any,
    *,
    eye_indices: Optional[Tuple[int, int]] = None,
    thresholds: QualityThresholds = QualityThresholds(),
) -> MetricResult:
    """Dimension 4: inter-ocular pixel distance from `landmarks.py` output.

    Blueprint v6.0 Sec. 6.3: inter-pupillary distance < 18 px invalidates geometric
    ratios and downgrades quality triage. Missing points are never imputed.
    """
    points = _get_field(landmark_result, "points")
    eyes = _extract_eye_points(points, eye_indices=eye_indices)
    if eyes is None:
        return MetricResult(
            name="eye_distance",
            value=None,
            rating="Poor",
            diagnostic="Unreliable / Unavailable: eye landmark coordinates missing.",
        )

    (lx, ly), (rx, ry) = eyes
    dist = float(math.hypot(rx - lx, ry - ly))

    if dist >= thresholds.interocular_good_min:
        rating: QualityRating = "Good"
        diagnostic = f"Adequate inter-ocular resolution ({dist:.1f} px)."
    elif dist >= thresholds.interocular_fair_min:
        rating = "Fair"
        diagnostic = f"Low inter-ocular resolution ({dist:.1f} px); closer photo recommended."
    else:
        rating = "Poor"
        diagnostic = (
            f"Inter-ocular distance ({dist:.1f} px) is below the 18 px minimum floor; "
            "geometric ratios are unavailable."
        )

    return MetricResult(
        name="eye_distance",
        value=dist,
        rating=rating,
        diagnostic=diagnostic,
        details={"left_eye": [round(lx, 2), round(ly, 2)], "right_eye": [round(rx, 2), round(ry, 2)]},
    )


def _extract_head_angle(head_angle: Any) -> Optional[Tuple[float, float, float]]:
    if head_angle is None:
        return None
    if isinstance(head_angle, dict):
        if not all(k in head_angle and head_angle[k] is not None for k in ("yaw", "pitch", "roll")):
            return None
        return float(head_angle["yaw"]), float(head_angle["pitch"]), float(head_angle["roll"])
    if isinstance(head_angle, (list, tuple)) and len(head_angle) >= 3:
        if any(v is None for v in head_angle[:3]):
            return None
        return float(head_angle[0]), float(head_angle[1]), float(head_angle[2])
    yaw = getattr(head_angle, "yaw", None)
    pitch = getattr(head_angle, "pitch", None)
    roll = getattr(head_angle, "roll", None)
    if None in (yaw, pitch, roll):
        return None
    return float(yaw), float(pitch), float(roll)


def check_head_angle(
    landmark_result: Any,
    thresholds: QualityThresholds = QualityThresholds(),
) -> MetricResult:
    """Dimension 5: head pose (yaw, pitch, roll in degrees) from `landmarks.py` output.

    Blueprint v6.0 Sec. 6.3: yaw > 60 deg triggers Quality Gate rejection (Poor).
    """
    raw_angle = _get_field(landmark_result, "head_angle")
    angles = _extract_head_angle(raw_angle)
    unreliable = bool(_get_field(landmark_result, "unreliable", False))

    if angles is None:
        return MetricResult(
            name="head_angle",
            value=None,
            rating="Poor",
            diagnostic="Unreliable / Unavailable: head angle (yaw/pitch/roll) missing.",
        )

    yaw, pitch, roll = angles
    ay, ap, ar = abs(yaw), abs(pitch), abs(roll)

    if ay > thresholds.yaw_fair_max or ap > thresholds.pitch_fair_max or ar > thresholds.roll_fair_max:
        rating: QualityRating = "Poor"
        diagnostic = (
            f"Extreme head pose (yaw={yaw:.1f}°, pitch={pitch:.1f}°, roll={roll:.1f}°); "
            "re-capture closer to frontal if possible."
        )
    elif ay > thresholds.yaw_good_max or ap > thresholds.pitch_good_max or ar > thresholds.roll_good_max:
        rating = "Fair"
        diagnostic = (
            f"Oblique head pose (yaw={yaw:.1f}°, pitch={pitch:.1f}°, roll={roll:.1f}°)."
        )
    else:
        rating = "Good"
        diagnostic = f"Near-frontal pose (yaw={yaw:.1f}°, pitch={pitch:.1f}°, roll={roll:.1f}°)."

    if unreliable and rating == "Good":
        rating = "Fair"
        diagnostic = f"{diagnostic} Marked unreliable by landmarks.py."

    return MetricResult(
        name="head_angle",
        value=ay,
        rating=rating,
        diagnostic=diagnostic,
        details={
            "yaw": round(yaw, 2),
            "pitch": round(pitch, 2),
            "roll": round(roll, 2),
            "landmarks_unreliable": unreliable,
        },
    )


def check_occlusion(landmark_result: Any) -> MetricResult:
    """Dimension 6: occlusion check from `landmarks.py` output.

    When `occluded is None`, occlusion has NOT been checked — return `"Not Checked"`
    rather than falsely reporting `"Good"`.
    """
    occluded = _get_field(landmark_result, "occluded", None)

    if occluded is None:
        return MetricResult(
            name="occlusion",
            value=None,
            rating="Not Checked",
            diagnostic="Not Checked: landmarks.py returned occluded=None.",
        )

    if isinstance(occluded, bool):
        if occluded:
            return MetricResult(
                name="occlusion",
                value=1.0,
                rating="Poor",
                diagnostic="Facial occlusion detected; dependent ratios may be unreliable.",
            )
        return MetricResult(
            name="occlusion",
            value=0.0,
            rating="Good",
            diagnostic="No occlusion detected.",
        )

    if isinstance(occluded, (list, tuple, set, dict)):
        count = len(occluded)
        if count > 0:
            return MetricResult(
                name="occlusion",
                value=float(count),
                rating="Poor",
                diagnostic=f"Occlusion detected in {count} region(s)/point(s).",
                details={"occluded": list(occluded.keys()) if isinstance(occluded, dict) else list(occluded)},
            )
        return MetricResult(
            name="occlusion",
            value=0.0,
            rating="Good",
            diagnostic="No occlusion detected.",
        )

    return MetricResult(
        name="occlusion",
        value=None,
        rating="Not Checked",
        diagnostic=f"Not Checked: unrecognised occluded value type ({type(occluded).__name__}).",
    )


def assess_image_quality(
    image_input: Union[bytes, np.ndarray],
    *,
    face_bbox: Optional[BBox] = None,
    landmark_result: Any = None,
    eye_indices: Optional[Tuple[int, int]] = None,
    thresholds: QualityThresholds = QualityThresholds(),
) -> QualityReport:
    """Run 3-dim (image-only) or full 6-dim (with `landmark_result`) quality triage."""
    gray_full = _decode_input(image_input)
    roi, used_bbox = _crop_face_roi(gray_full, face_bbox, thresholds.min_crop_size)

    blur_res = check_blur(roi, thresholds)
    light_res = check_lighting(roi, thresholds)
    contrast_res = check_contrast(roi, thresholds)

    eye_res: Optional[MetricResult] = None
    angle_res: Optional[MetricResult] = None
    occ_res: Optional[MetricResult] = None
    lm_unreliable: Optional[bool] = None

    warnings: list[str] = [
        "Thresholds are temporary defaults until calibrated on consented test photos."
    ]
    if used_bbox is None:
        warnings.append(
            "Full-frame check used (no face_bbox); a sharp background can hide a blurred face."
        )

    all_metrics: list[MetricResult] = [blur_res, light_res, contrast_res]

    if landmark_result is not None:
        lm_unreliable = bool(_get_field(landmark_result, "unreliable", False))
        eye_res = check_eye_distance(landmark_result, eye_indices=eye_indices, thresholds=thresholds)
        angle_res = check_head_angle(landmark_result, thresholds=thresholds)
        occ_res = check_occlusion(landmark_result)
        all_metrics.extend([eye_res, angle_res, occ_res])

        if lm_unreliable:
            warnings.append("landmarks.py flagged this pose as unreliable (head angle only).")

    for metric in all_metrics:
        if metric.rating in ("Fair", "Poor", "Not Checked"):
            warnings.append(f"{metric.name}: {metric.diagnostic}")

    return QualityReport(
        blur=blur_res,
        lighting=light_res,
        contrast=contrast_res,
        eye_distance=eye_res,
        head_angle=angle_res,
        occlusion=occ_res,
        landmark_unreliable=lm_unreliable,
        overall_rating=_worst_rating(*(m.rating for m in all_metrics)),
        roi_used=used_bbox,
        warnings=tuple(warnings),
        is_temporary_thresholds=True,
    )
