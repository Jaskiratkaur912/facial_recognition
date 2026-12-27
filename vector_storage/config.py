"""Configuration schemas for Local (FAISS + SQLCipher) and Server (pgvector) modes."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field


class HNSWConfig(BaseModel):
    """HNSW index parameters shared across FAISS and pgvector backends."""

    dimension: int = Field(default=512, ge=1, le=4096)
    m: int = Field(default=32, ge=4, le=128)
    ef_construction: int = Field(default=128, ge=16, le=1000)
    ef_search: int = Field(default=64, ge=8, le=1000)


class SearchPolicyConfig(BaseModel):
    """Thresholds and aggregation parameters for ACL-scoped Top-K person search."""

    default_top_k: int = Field(default=5, ge=1, le=100)
    min_similarity_threshold: float = Field(default=0.35, ge=-1.0, le=1.0)
    high_confidence_threshold: float = Field(default=0.65, ge=-1.0, le=1.0)
    medium_confidence_threshold: float = Field(default=0.45, ge=-1.0, le=1.0)
    exact_scan_fallback_limit: int = Field(default=256, ge=0, le=10000)
    candidate_multiplier: int = Field(default=20, ge=1, le=200)
    min_candidate_pool: int = Field(default=100, ge=10, le=5000)


class LocalStorageConfig(BaseModel):
    """Configuration for Mode A: Standalone Local Laptop (SQLCipher AES-256 + FAISS HNSW)."""

    base_dir: Path
    db_filename: str = "forensic_vectors.db"
    index_filename: str = "face_index.faiss.enc"
    audit_log_filename: str = "audit_chain.jsonl"
    use_sqlcipher: bool = True
    encrypt_faiss_index: bool = True
    busy_timeout_ms: int = Field(default=5000, ge=100, le=60000)
    enforce_quality_gate: bool = True
    min_quality_score: float = Field(default=0.0, ge=0.0)
    require_uuidv4: bool = True
    keyring_service_name: str = "forensic-vector-storage"
    originals_dir: Path | None = None
    derivatives_dir: Path | None = None
    hnsw: HNSWConfig = Field(default_factory=HNSWConfig)
    search_policy: SearchPolicyConfig = Field(default_factory=SearchPolicyConfig)

    @property
    def db_path(self) -> Path:
        return self.base_dir / self.db_filename

    @property
    def index_path(self) -> Path:
        return self.base_dir / self.index_filename

    @property
    def audit_log_path(self) -> Path:
        return self.base_dir / self.audit_log_filename


class PgVectorConfig(BaseModel):
    """Configuration for Mode B: Police LAN / VPN Server Handover (PostgreSQL + pgvector HNSW)."""

    dsn: str
    audit_log_path: Path
    enforce_quality_gate: bool = True
    min_quality_score: float = Field(default=0.0, ge=0.0)
    require_uuidv4: bool = True
    keyring_service_name: str = "forensic-vector-storage"
    originals_dir: Path | None = None
    derivatives_dir: Path | None = None
    use_iterative_scan: bool = True
    hnsw: HNSWConfig = Field(default_factory=HNSWConfig)
    search_policy: SearchPolicyConfig = Field(default_factory=SearchPolicyConfig)
