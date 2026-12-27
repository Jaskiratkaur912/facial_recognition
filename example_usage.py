"""Quick runnable demo showing how Roles 1, 5, and 6 integrate with PhotoVault.

NOTE FOR ROLE 6 (BATCH IMPORTER):
Because PhotoVault decodes images in a spawned worker process by default,
always guard your script entrypoint with `if __name__ == "__main__":`.
"""

from __future__ import annotations

import io
import secrets
import tempfile
from pathlib import Path

from PIL import Image

from photo_vault import PhotoVault, ValidationError, VaultConfig, generate_uuid4


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with PhotoVault(VaultConfig(vault_root=Path(tmp) / "forensic_vault")) as vault:
            case_uuid = generate_uuid4()
            person_uuid = generate_uuid4()
            hmac_key = secrets.token_bytes(32)  # Load from OS Keyring via load_hmac_key_from_keyring()
            hmac_key_id = "vault-hmac-v1"

            buf = io.BytesIO()
            Image.new("RGB", (320, 240), color=(70, 110, 150)).save(buf, format="JPEG")
            sample_jpeg = buf.getvalue()

            # 1) Save untouched original in originals/ and sanitised PNG in working/.
            original = vault.store_original(
                sample_jpeg,
                case_uuid=case_uuid,
                person_uuid=person_uuid,
            )
            print("Stored original:", original.original_relative_path)
            print("  raw_sha256_hash:", original.raw_sha256_hash)
            print("Stored working PNG:", original.working_relative_path)
            print("  working_sha256_hash:", original.working_sha256_hash)
            print("  read_only:", original.is_read_only)

            # 2) Verify original bytes with single-read check.
            verified_bytes = vault.read_original_verified(
                case_uuid, person_uuid, original.image_uuid, original.raw_sha256_hash
            )
            print("Original verified (bytes identical):", verified_bytes == sample_jpeg)

            # 3) Create real OpenCV CLAHE derivative (requires opencv-python-headless).
            try:
                deriv = vault.create_derivative(
                    case_uuid=case_uuid,
                    person_uuid=person_uuid,
                    parent_image_uuid=original.image_uuid,
                    parent_raw_sha256=original.raw_sha256_hash,
                    parent_working_sha256=original.working_sha256_hash,
                    operation="CLAHE",
                    hmac_key=hmac_key,
                    hmac_key_id=hmac_key_id,
                )
                print("Stored derivative:", deriv.relative_path)
                print("  watermark:", deriv.watermark_text)
            except ValidationError as exc:
                print("Derivative skipped (install requirements.txt):", exc)

            # 4) Journaled, retry-safe erasure across all four directories (journal_id required).
            receipt = vault.erase_person(
                case_uuid,
                person_uuid,
                actor_id="demo-officer-001",
                reason="End of demo cleanup",
                journal_id=generate_uuid4(),
            )
            print("Erasure status:", receipt.status, "| actor:", receipt.actor_id)
            print("Erased files:", len(receipt.deleted_files))


if __name__ == "__main__":
    main()
