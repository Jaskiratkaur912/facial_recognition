"""Task 2: Hardened Multi-View Face Vector Storage (FAISS HNSW + pgvector HNSW)."""

from __future__ import annotations

from .audit import AuditEntry, HMACAuditLogger
from .base import BaseVectorStore, aggregate_person_matches
from .config import HNSWConfig, LocalStorageConfig, PgVectorConfig, SearchPolicyConfig
from .exceptions import (
    AuditChainError,
    AuthorizationError,
    DuplicateVectorError,
    QualityGateError,
    RecordNotFoundError,
    StorageCorruptionError,
    SyntheticBlockedError,
    ValidationError,
    VectorStorageError,
)
from .faiss_store import FaissVectorStore
from .integration import purge_vectors_for_vault_receipt
from .keyring_store import EphemeralKeyProvider, KeyProvider, OSKeyringProvider
from .models import (
    MANDATORY_HITL_BANNER,
    ActorContext,
    CaseType,
    ConfidenceBand,
    DeleteResult,
    ErasureReceipt,
    HITLDecision,
    PersonMatchCandidate,
    QualityBin,
    Role,
    SearchQuery,
    SearchResponse,
    VectorAddRequest,
    VectorHit,
    VectorRecord,
    ViewLabel,
)
from .pgvector_store import PgVectorStore, build_pgvector_schema_statements


def create_vector_store(
    config: LocalStorageConfig | PgVectorConfig,
    *,
    key_provider: KeyProvider | None = None,
) -> BaseVectorStore:
    """Factory returning Local (FAISS+SQLCipher) or Server (pgvector) store."""
    if isinstance(config, LocalStorageConfig):
        return FaissVectorStore(config, key_provider=key_provider)
    if isinstance(config, PgVectorConfig):
        return PgVectorStore(config, key_provider=key_provider)
    raise TypeError(f"Unsupported storage config type: {type(config).__name__}")


__all__ = [
    "ActorContext",
    "AuditChainError",
    "AuditEntry",
    "AuthorizationError",
    "BaseVectorStore",
    "CaseType",
    "ConfidenceBand",
    "DeleteResult",
    "DuplicateVectorError",
    "EphemeralKeyProvider",
    "ErasureReceipt",
    "FaissVectorStore",
    "HITLDecision",
    "HMACAuditLogger",
    "HNSWConfig",
    "KeyProvider",
    "LocalStorageConfig",
    "MANDATORY_HITL_BANNER",
    "OSKeyringProvider",
    "PersonMatchCandidate",
    "PgVectorConfig",
    "PgVectorStore",
    "QualityBin",
    "QualityGateError",
    "RecordNotFoundError",
    "Role",
    "SearchPolicyConfig",
    "SearchQuery",
    "SearchResponse",
    "StorageCorruptionError",
    "SyntheticBlockedError",
    "ValidationError",
    "VectorAddRequest",
    "VectorHit",
    "VectorRecord",
    "VectorStorageError",
    "ViewLabel",
    "aggregate_person_matches",
    "build_pgvector_schema_statements",
    "create_vector_store",
    "purge_vectors_for_vault_receipt",
]
