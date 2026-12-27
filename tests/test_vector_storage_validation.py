"""Validation, L2 normalization, UUIDv4, path traversal, and guardrail tests."""

from __future__ import annotations

import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np

from vector_storage.exceptions import (
    QualityGateError,
    SyntheticBlockedError,
    ValidationError,
)
from vector_storage.models import QualityBin, VectorAddRequest, ViewLabel
from vector_storage.validation import (
    safe_resolve_within,
    validate_add_request,
    validate_and_normalize_embedding,
    validate_uuid,
)


class TestVectorStorageValidation(unittest.TestCase):
    def test_embedding_l2_normalization(self) -> None:
        raw = np.full(512, 3.0, dtype=np.float32)
        normed = validate_and_normalize_embedding(raw)
        self.assertEqual(normed.shape, (512,))
        self.assertEqual(normed.dtype, np.float32)
        self.assertTrue(np.isclose(np.linalg.norm(normed), 1.0, atol=1e-5))

    def test_invalid_embeddings_rejected(self) -> None:
        bad_vectors = [
            np.ones(511, dtype=np.float32),
            np.ones(513, dtype=np.float32),
            np.ones((2, 512), dtype=np.float32),
            np.zeros(512, dtype=np.float32),
            np.array([np.nan] + [1.0] * 511, dtype=np.float32),
            np.array([np.inf] + [1.0] * 511, dtype=np.float32),
        ]
        for idx, bad_vec in enumerate(bad_vectors):
            with self.subTest(idx=idx):
                with self.assertRaises(ValidationError):
                    validate_and_normalize_embedding(bad_vec)

    def test_sketch_and_generative_synthetic_blocked(self) -> None:
        pid = str(uuid.uuid4())
        iid = str(uuid.uuid4())
        vec = np.ones(512, dtype=np.float32)

        req_sketch = VectorAddRequest(
            person_uuid=pid,
            image_uuid=iid,
            embedding=vec,
            view_label="Sketch",
            quality_score=0.9,
            quality_bin=QualityBin.GOOD,
        )
        with self.assertRaises(SyntheticBlockedError):
            validate_add_request(req_sketch)

        req_synth = VectorAddRequest(
            person_uuid=pid,
            image_uuid=iid,
            embedding=vec,
            view_label=ViewLabel.FRONTAL,
            quality_score=0.9,
            quality_bin=QualityBin.GOOD,
            is_generative_synthetic=True,
        )
        with self.assertRaises(SyntheticBlockedError):
            validate_add_request(req_synth)

        req_vault = VectorAddRequest(
            person_uuid=pid,
            image_uuid=iid,
            embedding=vec,
            view_label=ViewLabel.FRONTAL,
            quality_score=0.9,
            quality_bin=QualityBin.GOOD,
            source_vault="research_derivatives/gfpgan/out.png",
        )
        with self.assertRaises(SyntheticBlockedError):
            validate_add_request(req_vault)

    def test_poor_quality_blocked_by_gate(self) -> None:
        req = VectorAddRequest(
            person_uuid=str(uuid.uuid4()),
            image_uuid=str(uuid.uuid4()),
            embedding=np.ones(512, dtype=np.float32),
            view_label=ViewLabel.FRONTAL,
            quality_score=0.15,
            quality_bin=QualityBin.POOR,
        )
        with self.assertRaises(QualityGateError):
            validate_add_request(req, enforce_quality_gate=True)

    def test_uuidv4_enforced_prevents_idor_sequential_or_v1(self) -> None:
        v1_uuid = str(uuid.uuid1())
        with self.assertRaises(ValidationError):
            validate_uuid(v1_uuid, "person_uuid", require_v4=True)
        with self.assertRaises(ValidationError):
            validate_uuid("12345", "person_uuid", require_v4=True)

        v4_uuid = str(uuid.uuid4())
        self.assertEqual(validate_uuid(v4_uuid, "person_uuid", require_v4=True), v4_uuid)

    def test_path_traversal_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "originals"
            root.mkdir()
            with self.assertRaises(ValidationError):
                safe_resolve_within(root, "../outside.png")
            with self.assertRaises(ValidationError):
                safe_resolve_within(root, "/etc/passwd")
            valid = safe_resolve_within(root, "case1/person1/img1.png")
            self.assertTrue(str(valid).startswith(str(root.resolve())))


if __name__ == "__main__":
    unittest.main()
