"""Image quality triage — blur, lighting, and contrast checks (FR-07 / Chunk 3).

Current scope (independent of landmarks.py):
- Blur: resize ROI to a standard width, apply mild Gaussian smoothing to suppress
  high-frequency pixel noise, then compute OpenCV Laplacian variance.
- Lighting: average grayscale brightness (0–255) AND near-black / near-white
  clipped-area fractions (catches backlit or blown-out halves with normal mean).
- Contrast: standard deviation of the grayscale image.

Important notes:
- Default threshold values in `QualityThresholds` are TEMPORARY until calibrated on
  consented test photographs.
- Only 8-bit unsigned (`uint8`) images are accepted; non-uint8 arrays raise `QualityError`.
- A minimum face-crop size (`min_crop_size`, default 32x32 px) is enforced.
- A sharp background can hide a blurred face. Pass `face_bbox=(x1, y1, x2, y2)` to
  restrict checks to the face crop once face detection / landmarks are wired in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple, Union

import numpy as np

QualityRating = Literal["Good", "Fair", "Poor"]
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

    # Blur — variance of Laplacian after resize + mild Gaussian denoise (higher = sharper)
    blur_gaussian_kernel: int = 5
    blur_good_min: float = 100.0
    blur_fair_min: float = 40.0

    # Lighting — mean grayscale intensity in [0, 255]
    brightness_good_min: float = 70.0
    brightness_good_max: float = 190.0
    brightness_fair_min: float = 40.0
    brightness_fair_max: float = 220.0

    # Lighting clipping — large near-black or near-white regions
    near_black_max: int = 15
    near_white_min: int = 240
    clipped_fair_ratio: float = 0.15  # >= 15% clipped -> Fair
    clipped_poor_ratio: float = 0.30  # >= 30% clipped -> Poor

    # Contrast — std dev of grayscale intensity (higher = more contrast)
    contrast_good_min: float = 40.0
    contrast_fair_min: float = 20.0


@dataclass(frozen=True)
class MetricResult:
    """Single quality dimension measurement and rating."""

    name: str
    value: float
    rating: QualityRating
    diagnostic: str
    details: dict | None = None


@dataclass(frozen=True)
class QualityReport:
    """Combined blur, lighting, and contrast quality report."""

    blur: MetricResult
    lighting: MetricResult
    contrast: MetricResult
    overall_rating: QualityRating
    roi_used: Optional[BBox]
    warnings: Tuple[str, ...]
    is_temporary_thresholds: bool = True

    def as_dict(self) -> dict:
        """Serialisable dictionary representation for FastAPI / reports."""
        return {
            "blur": {
                "name": self.blur.name,
                "value": round(self.blur.value, 4),
                "rating": self.blur.rating,
                "diagnostic": self.blur.diagnostic,
                "details": self.blur.details,
            },
            "lighting": {
                "name": self.lighting.name,
                "value": round(self.lighting.value, 4),
                "rating": self.lighting.rating,
                "diagnostic": self.lighting.diagnostic,
                "details": self.lighting.details,
            },
            "contrast": {
                "name": self.contrast.name,
                "value": round(self.contrast.value, 4),
                "rating": self.contrast.rating,
                "diagnostic": self.contrast.diagnostic,
                "details": self.contrast.details,
            },
            "overall_rating": self.overall_rating,
            "roi_used": list(self.roi_used) if self.roi_used is not None else None,
            "warnings": list(self.warnings),
            "is_temporary_thresholds": self.is_temporary_thresholds,
        }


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
    if "Poor" in ratings:
        return "Poor"
    if "Fair" in ratings:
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
    """Measure image sharpness using standard-width resize, noise smoothing, and Laplacian variance."""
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
    """Measure illumination via mean brightness and clipped near-black / near-white areas."""
    gray_2d = _ensure_grayscale(gray)
    mean_brightness = float(np.mean(gray_2d))
    near_black_ratio = float(np.mean(gray_2d <= thresholds.near_black_max))
    near_white_ratio = float(np.mean(gray_2d >= thresholds.near_white_min))

    # Mean brightness rating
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

    # Clipped shadow / highlight region rating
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
    if clip_notes:
        diagnostic = f"{mean_diag} Clipped regions: {', '.join(clip_notes)}."
    else:
        diagnostic = mean_diag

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
    """Measure image contrast using the standard deviation of grayscale intensities."""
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


def assess_image_quality(
    image_input: Union[bytes, np.ndarray],
    *,
    face_bbox: Optional[BBox] = None,
    thresholds: QualityThresholds = QualityThresholds(),
) -> QualityReport:
    """Run blur, lighting, and contrast quality checks on an image or face crop."""
    gray_full = _decode_input(image_input)
    roi, used_bbox = _crop_face_roi(gray_full, face_bbox, thresholds.min_crop_size)

    blur_res = check_blur(roi, thresholds)
    light_res = check_lighting(roi, thresholds)
    contrast_res = check_contrast(roi, thresholds)

    warnings: list[str] = [
        "Thresholds are temporary defaults until calibrated on consented test photos."
    ]
    if used_bbox is None:
        warnings.append(
            "Full-frame check used (no face_bbox); a sharp background can hide a blurred face."
        )

    for metric in (blur_res, light_res, contrast_res):
        if metric.rating in ("Fair", "Poor"):
            warnings.append(f"{metric.name}: {metric.diagnostic}")

    return QualityReport(
        blur=blur_res,
        lighting=light_res,
        contrast=contrast_res,
        overall_rating=_worst_rating(blur_res.rating, light_res.rating, contrast_res.rating),
        roi_used=used_bbox,
        warnings=tuple(warnings),
        is_temporary_thresholds=True,
    )
