# Facial Recognition Blueprint v6.0 — Forensic Case Management & CV Tracker

> **Repository:** [Jaskiratkaur912/facial_recognition](https://github.com/Jaskiratkaur912/facial_recognition)  
> **Active Tracker Sheet:** [Facial Recognition Blueprint v6.0 - Team Sheet & Tracker V11 (CV Split)](https://docs.google.com/spreadsheets/d/1d0dKKn7QTE0wskaoyfzrC8G7uaOyoHXTq4K0Xndviqo/edit?gid=1898449523#gid=1898449523)  
> **Reference Blueprint:** `Facial_Recognition_Blueprint_v8_Consolidated` (aligned to Blueprint v6.0 requirements: FR-01 to FR-11, Add-On A, NFR 4.3, STRIDE)

---

## 1. Project Overview & Guardrails

This project implements a **privacy-first, offline-capable forensic case management and multi-view facial analysis system**. Rather than relying on unverified cloud APIs or black-box suspect identification, it enforces strict cryptographic hygiene, role-based access control, deterministic derivatives, and auditable erasure workflows.

### Non-Negotiable Blueprint Guardrails
* **No 1:N suspect ID or embedding matching** in metadata search flows.
* **No AI-restored faces** in matching/comparison workflows.
* **No imputation of missing keypoints** — occluded or low-confidence landmarks must be explicitly flagged as `Unreliable`.
* **Fail closed on auth, ACL, and checksum mismatches** — never leak unauthorized case data or filesystem paths.
* **Loopback-only API binding (`127.0.0.1`)** for local execution.

---

## 2. Current Repository Baseline (Phase 1 Wrap-Up)

* **Present in repo:**
  * `database/` & `data/` — SQLite/SQLCipher schema and initialization scripts.
  * `vector_storage/` & `scripts/` — Vector indexing and HNSW/storage helpers.
  * `photo_vault/` & `example_usage.py` — Vault storage, verified working PNG reads, and erasure hooks.
  * `audit_log/` — HMAC-chained audit logging and reconciliation support.
  * `ingest/` & `tests/` — Batch importer CLI and hardened unit tests.
* **Remaining to close Phase 1 & merge to `main`:**
  * Complete `auth/` (BCrypt/PBKDF2, CSRF, session timeout/lockout, RBAC + `owner_user_id` ACL).
  * Wire persisted `raw_sha256_hash` duplicate checks, DB/vector purges on erasure, and `ErasureReceipt` / `ErasureIncompleteError` audit records.
  * Add `tests/test_phase1_e2e.py`, update `.gitignore`, create `main`, and merge `feat/phase1-photo-vault`.

---

## 3. Team Operating Model (6 Members, 2-Person Slots, CV Split)



* **One PR = One Folder** for flex contributors (do not edit `photo_vault/`, `audit_log/`, `database/`, or `vision/` directly).
* **48-Hour Fallback Rule:** If a flex/optional task slips past 48 hours of its target, core members ship a minimal stub (e.g., plain JSON report or feature-flagged bot).
* **3-Core UI Fallback:** If frontend capacity is constrained, demo via FastAPI `/docs` or a minimal Streamlit view.



## 4. CV / ML Chunk Handoff Contracts

1. **Chunk 1 → Chunk 2:** Read sanitised PNG bytes strictly via `PhotoVault.read_working_verified()`; pass bounding boxes and confidence scores to `vision/landmarks.py`.
2. **Chunk 2 → Chunk 3:** Pass landmark coordinates and per-keypoint occlusion/visibility masks so `vision/quality.py` computes 6-dimension triage (`Good`/`Fair`/`Poor`) without re-running detection.

---

## 6. Local Setup, Verification & Hygiene

```bash
# 1. Create & activate virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scriptsctivate on Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Initialize audit key (OS Keyring / env provider)
python scripts/init_audit_key.py

# 4. Run unit & integration tests
python -m unittest discover -s tests -v
```
