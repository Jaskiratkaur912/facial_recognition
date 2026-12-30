"""Unit tests for vision/quality.py (blur, lighting, contrast, input hardening).

Uses real OpenCV when installed (`pip install -r requirements.txt`).
If OpenCV is absent in the test environment, a minimal pure-NumPy/Pillow stub
implements Laplacian, GaussianBlur, resize, cvtColor, and imdecode so every test runs.

Run:
    python -m unittest tests/test_quality.py -v
"""

from __future__ import annotations

import io
import types
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
from PIL import Image

from vision import (
    QualityDependencyError,
    QualityError,
    QualityThresholds,
    assess_image_quality,
    check_blur,
    check_contrast,
    check_eye_distance,
    check_head_angle,
    check_lighting,
    check_occlusion,
)

try:
    import cv2 as _REAL_CV2  # type: ignore[import-untyped]
except ImportError:
    _REAL_CV2 = None


def _make_cv2_stub():
    """Minimal exact stub for running tests when cv2 is not installed."""
    stub = types.SimpleNamespace(
        CV_64F=6,
        COLOR_BGR2GRAY=6,
        IMREAD_GRAYSCALE=0,
        INTER_AREA=3,
        INTER_LINEAR=1,
    )

    def _laplacian(gray: np.ndarray, ddepth: int) -> np.ndarray:
        arr = gray.astype(np.float64)
        padded = np.pad(arr, 1, mode="edge")
        return (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            - 4.0 * padded[1:-1, 1:-1]
        )

    def _gaussian_blur(gray: np.ndarray, ksize: tuple[int, int], sigmaX: float) -> np.ndarray:
        k = ksize[0]
        r = k // 2
        sigma = sigmaX if sigmaX > 0 else 0.3 * ((k - 1) * 0.5 - 1) + 0.8
        coords = np.arange(-r, r + 1, dtype=np.float64)
        kern_1d = np.exp(-0.5 * (coords / sigma) ** 2)
        kern_1d /= kern_1d.sum()

        arr = gray.astype(np.float64)
        # Separable convolution: horizontal then vertical.
        h_pad = np.pad(arr, ((0, 0), (r, r)), mode="edge")
        tmp = np.zeros_like(arr)
        for idx, w in enumerate(kern_1d):
            tmp += w * h_pad[:, idx : idx + arr.shape[1]]
        v_pad = np.pad(tmp, ((r, r), (0, 0)), mode="edge")
        out = np.zeros_like(arr)
        for idx, w in enumerate(kern_1d):
            out += w * v_pad[idx : idx + arr.shape[0], :]
        return np.clip(out, 0, 255).astype(np.uint8)

    def _resize(gray: np.ndarray, dsize: tuple[int, int], interpolation: int = 1) -> np.ndarray:
        pil_img = Image.fromarray(gray, mode="L")
        resample = Image.Resampling.BILINEAR if interpolation == 1 else Image.Resampling.BOX
        return np.asarray(pil_img.resize(dsize, resample=resample), dtype=np.uint8)

    def _cvt_color(img: np.ndarray, code: int) -> np.ndarray:
        b = img[:, :, 0].astype(np.float64)
        g = img[:, :, 1].astype(np.float64)
        r = img[:, :, 2].astype(np.float64)
        return np.clip(0.114 * b + 0.587 * g + 0.299 * r, 0, 255).astype(np.uint8)

    def _imdecode(buf: np.ndarray, flags: int):
        try:
            with Image.open(io.BytesIO(buf.tobytes())) as im:
                return np.asarray(im.convert("L"), dtype=np.uint8)
        except Exception:
            return None

    stub.Laplacian = _laplacian
    stub.GaussianBlur = _gaussian_blur
    stub.resize = _resize
    stub.cvtColor = _cvt_color
    stub.imdecode = _imdecode
    return stub


def _cv2_ctx():
    if _REAL_CV2 is not None:
        return nullcontext()
    return patch.dict("sys.modules", {"cv2": _make_cv2_stub()})


def _make_sharp_checkerboard(size: int = 160, tile: int = 8, low: int = 40, high: int = 210) -> np.ndarray:
    grid = np.indices((size, size)).sum(axis=0) // tile
    return np.where(grid % 2 == 0, low, high).astype(np.uint8)


def _box_blur(gray: np.ndarray, radius: int = 6) -> np.ndarray:
    arr = gray.astype(np.float64)
    padded = np.pad(arr, radius, mode="edge")
    h, w = gray.shape
    k = 2 * radius + 1
    out = np.zeros_like(arr)
    for dy in range(k):
        for dx in range(k):
            out += padded[dy : dy + h, dx : dx + w]
    return np.clip(out / (k * k), 0, 255).astype(np.uint8)


def _encode_image(gray_or_rgb: np.ndarray, fmt: str) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(gray_or_rgb).save(buf, format=fmt)
    return buf.getvalue()


class TestImageQuality(unittest.TestCase):
    def test_sharp_image_rates_good(self) -> None:
        sharp = _make_sharp_checkerboard(size=160, tile=8, low=40, high=210)
        with _cv2_ctx():
            report = assess_image_quality(sharp)

        self.assertEqual(report.blur.rating, "Good")
        self.assertGreater(report.blur.value, 100.0)
        self.assertEqual(report.lighting.rating, "Good")
        self.assertEqual(report.contrast.rating, "Good")
        self.assertEqual(report.overall_rating, "Good")
        self.assertTrue(report.is_temporary_thresholds)
        self.assertTrue(any("face_bbox" in w for w in report.warnings))

    def test_blurred_image_rates_poor(self) -> None:
        sharp = _make_sharp_checkerboard(size=160, tile=8, low=40, high=210)
        blurred = _box_blur(sharp, radius=7)
        with _cv2_ctx():
            sharp_res = check_blur(sharp)
            blur_res = check_blur(blurred)

        self.assertLess(blur_res.value, sharp_res.value)
        self.assertEqual(blur_res.rating, "Poor")
        self.assertIn("blur", blur_res.diagnostic.lower())

    def test_noise_does_not_pass_as_sharp(self) -> None:
        rng = np.random.default_rng(123)
        noisy = np.clip(128 + rng.normal(0, 28, size=(160, 160)), 0, 255).astype(np.uint8)
        with _cv2_ctx():
            noise_res = check_blur(noisy)
        self.assertNotEqual(noise_res.rating, "Good")
        self.assertLess(noise_res.value, 100.0)

    def test_standard_width_resize_normalises_blur_score(self) -> None:
        small = _make_sharp_checkerboard(size=80, tile=4, low=40, high=210)
        large = _make_sharp_checkerboard(size=320, tile=16, low=40, high=210)
        with _cv2_ctx():
            r_small = check_blur(small)
            r_large = check_blur(large)
        self.assertEqual(r_small.details["scored_shape"], [160, 160])
        self.assertEqual(r_large.details["scored_shape"], [160, 160])
        self.assertEqual(r_small.rating, r_large.rating)

    def test_dark_and_bright_images_rate_poor(self) -> None:
        dark = np.full((100, 100), 15, dtype=np.uint8)
        bright = np.full((100, 100), 245, dtype=np.uint8)
        r_dark = check_lighting(dark)
        r_bright = check_lighting(bright)
        self.assertEqual(r_dark.rating, "Poor")
        self.assertIn("dark", r_dark.diagnostic.lower())
        self.assertEqual(r_bright.rating, "Poor")
        self.assertIn("bright", r_bright.diagnostic.lower())

    def test_large_near_black_and_near_white_areas_flagged(self) -> None:
        # Mean brightness is ~127.5 (would look "Good" on mean alone!),
        # yet 50% near-black + 50% near-white must be flagged Poor.
        split = np.zeros((100, 100), dtype=np.uint8)
        split[:, :50] = 5
        split[:, 50:] = 250
        res = check_lighting(split)
        self.assertAlmostEqual(res.value, 127.5, places=1)
        self.assertEqual(res.rating, "Poor")
        self.assertIn("near-black", res.diagnostic.lower())
        self.assertIn("near-white", res.diagnostic.lower())
        self.assertAlmostEqual(res.details["near_black_ratio"], 0.5, places=2)
        self.assertAlmostEqual(res.details["near_white_ratio"], 0.5, places=2)

    def test_flat_image_rates_poor_contrast(self) -> None:
        flat = np.full((100, 100), 128, dtype=np.uint8)
        res = check_contrast(flat)
        self.assertAlmostEqual(res.value, 0.0, places=3)
        self.assertEqual(res.rating, "Poor")
        self.assertIn("flat", res.diagnostic.lower())

    def test_fair_ratings_for_lighting_and_contrast(self) -> None:
        slightly_dark = np.full((64, 64), 55, dtype=np.uint8)
        slightly_bright = np.full((64, 64), 205, dtype=np.uint8)
        low_contrast = _make_sharp_checkerboard(size=64, low=100, high=155)
        self.assertEqual(check_lighting(slightly_dark).rating, "Fair")
        self.assertEqual(check_lighting(slightly_bright).rating, "Fair")
        self.assertEqual(check_contrast(low_contrast).rating, "Fair")

    def test_sharp_background_hides_blurred_face_until_roi_used(self) -> None:
        frame = _make_sharp_checkerboard(size=200, tile=8, low=40, high=210)
        face_bbox = (60, 60, 140, 140)
        frame[60:140, 60:140] = 128
        with _cv2_ctx():
            full_report = assess_image_quality(frame)
            roi_report = assess_image_quality(frame, face_bbox=face_bbox)
        self.assertEqual(full_report.blur.rating, "Good")
        self.assertEqual(roi_report.blur.rating, "Poor")
        self.assertEqual(roi_report.roi_used, face_bbox)

    def test_jpeg_and_png_bytes_and_colour_images(self) -> None:
        gray = _make_sharp_checkerboard(size=160, tile=8, low=40, high=210)
        jpg_bytes = _encode_image(gray, "JPEG")
        png_bytes = _encode_image(gray, "PNG")
        bgr = np.stack([gray, gray, gray], axis=-1)
        bgra = np.concatenate([bgr, np.full((160, 160, 1), 255, dtype=np.uint8)], axis=-1)

        with _cv2_ctx():
            r_jpg = assess_image_quality(jpg_bytes)
            r_png = assess_image_quality(png_bytes)
            r_bgr = assess_image_quality(bgr)
            r_bgra = assess_image_quality(bgra)

        for r in (r_jpg, r_png, r_bgr, r_bgra):
            self.assertEqual(r.overall_rating, "Good")

    def test_non_uint8_and_tiny_crop_rejected(self) -> None:
        with self.assertRaises(QualityError):
            assess_image_quality(np.zeros((64, 64), dtype=np.float32))
        with self.assertRaises(QualityError):
            assess_image_quality(np.zeros((64, 64), dtype=np.uint16))
        with self.assertRaises(QualityError):
            assess_image_quality(np.zeros((64, 64), dtype=np.int32))
        with self.assertRaises(QualityError):
            assess_image_quality(np.zeros((100, 100), dtype=np.uint8), face_bbox=(10, 10, 25, 25))
        with self.assertRaises(QualityError):
            assess_image_quality(np.zeros((16, 16), dtype=np.uint8))

    def test_as_dict_and_missing_cv2_errors(self) -> None:
        img = _make_sharp_checkerboard(size=160, tile=8, low=40, high=210)
        strict = QualityThresholds(blur_good_min=999_999.0, blur_fair_min=500_000.0)
        with _cv2_ctx():
            payload = assess_image_quality(img, face_bbox=(0, 0, 160, 160), thresholds=strict).as_dict()
        self.assertEqual(payload["overall_rating"], "Poor")
        self.assertEqual(payload["roi_used"], [0, 0, 160, 160])
        self.assertTrue(payload["is_temporary_thresholds"])

        with patch.dict("sys.modules", {"cv2": None}):
            with self.assertRaises(QualityDependencyError):
                check_blur(np.zeros((64, 64), dtype=np.uint8))

    def test_eye_distance_good_fair_poor_and_missing(self) -> None:
        lm_good = {"status": "ok", "points": {"left_eye": (100, 100), "right_eye": (150, 100)}}
        lm_fair = {"status": "ok", "points": {"left_eye": (100, 100), "right_eye": (125, 100)}}
        lm_poor = {"status": "ok", "points": {"left_eye": (100, 100), "right_eye": (112, 100)}}
        lm_missing = {"status": "no_face", "points": None}

        self.assertEqual(check_eye_distance(lm_good).rating, "Good")
        self.assertAlmostEqual(check_eye_distance(lm_good).value, 50.0, places=2)
        self.assertEqual(check_eye_distance(lm_fair).rating, "Fair")
        self.assertEqual(check_eye_distance(lm_poor).rating, "Poor")
        self.assertEqual(check_eye_distance(lm_missing).rating, "Poor")
        self.assertIsNone(check_eye_distance(lm_missing).value)

    def test_head_angle_good_fair_poor_and_unreliable(self) -> None:
        lm_good = {"head_angle": {"yaw": 5.0, "pitch": 3.0, "roll": 2.0}, "unreliable": False}
        lm_fair = {"head_angle": {"yaw": 35.0, "pitch": 5.0, "roll": 0.0}, "unreliable": False}
        lm_poor = {"head_angle": {"yaw": 68.0, "pitch": 5.0, "roll": 0.0}, "unreliable": True}
        lm_flag_only = {"head_angle": (5.0, 5.0, 5.0), "unreliable": True}
        lm_missing = {"head_angle": None}

        self.assertEqual(check_head_angle(lm_good).rating, "Good")
        self.assertEqual(check_head_angle(lm_fair).rating, "Fair")
        self.assertEqual(check_head_angle(lm_poor).rating, "Poor")
        self.assertEqual(check_head_angle(lm_flag_only).rating, "Fair")
        self.assertEqual(check_head_angle(lm_missing).rating, "Poor")

    def test_occlusion_not_checked_vs_present_vs_clear(self) -> None:
        self.assertEqual(check_occlusion({"occluded": None}).rating, "Not Checked")
        self.assertIsNone(check_occlusion({"occluded": None}).value)
        self.assertEqual(check_occlusion({"occluded": True}).rating, "Poor")
        self.assertEqual(check_occlusion({"occluded": ["eyes"]}).rating, "Poor")
        self.assertEqual(check_occlusion({"occluded": False}).rating, "Good")
        self.assertEqual(check_occlusion({"occluded": []}).rating, "Good")

    def test_full_6dim_assessment_with_object_style_landmarks(self) -> None:
        lm_obj = types.SimpleNamespace(
            status="ok",
            points=[(40, 60), (92, 60), (66, 95)],
            head_angle=types.SimpleNamespace(yaw=8.0, pitch=2.0, roll=1.0),
            unreliable=False,
            occluded=None,  # Current landmarks.py state: not checked yet
        )
        sharp = _make_sharp_checkerboard(size=160, tile=8, low=40, high=210)
        with _cv2_ctx():
            report = assess_image_quality(sharp, landmark_result=lm_obj, eye_indices=(0, 1))

        self.assertEqual(report.overall_rating, "Good")
        self.assertEqual(report.eye_distance.rating, "Good")
        self.assertEqual(report.head_angle.rating, "Good")
        self.assertEqual(report.occlusion.rating, "Not Checked")
        self.assertFalse(report.landmark_unreliable)
        self.assertTrue(any("occluded=None" in w for w in report.warnings))
        payload = report.as_dict()
        self.assertEqual(payload["occlusion"]["rating"], "Not Checked")
        self.assertIsNotNone(payload["eye_distance"])
        self.assertIsNotNone(payload["head_angle"])


if __name__ == "__main__":
    unittest.main()
