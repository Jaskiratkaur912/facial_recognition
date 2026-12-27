"""Optional integration bridges connecting Role 2 (Vector Storage) with Role 3 (Photo Vault) and Role 5 (Audit Log)."""

from __future__ import annotations

from typing import Any

from .base import BaseVectorStore
from .models import ActorContext, DeleteResult


def purge_vectors_for_vault_receipt(
    store: BaseVectorStore,
    receipt: Any,
    *,
    actor: ActorContext,
    audit_logger: Any | None = None,
    session_id: str = "vault-erasure",
    compact: bool = True,
) -> DeleteResult:
    """Purge vector entries matching a PhotoVault ErasureReceipt and optionally notify Role 5 AuditLogger."""
    image_uuid = getattr(receipt, "image_uuid", None)
    person_uuid = getattr(receipt, "person_uuid")
    reason = getattr(receipt, "reason", "photo_vault_erasure")
    journal_id = getattr(receipt, "journal_id", None)

    if image_uuid is not None:
        result = store.delete_by_image(
            str(image_uuid),
            actor=actor,
            reason=str(reason),
            compact=compact,
        )
        target_uuid = str(image_uuid)
        action = "VECTOR_PURGE_IMAGE"
    else:
        result = store.delete_by_person(
            str(person_uuid),
            actor=actor,
            reason=str(reason),
            compact=compact,
        )
        target_uuid = str(person_uuid)
        action = "VECTOR_PURGE_PERSON"

    if audit_logger is not None:
        audit_logger.log_event(
            actor_id=actor.user_id,
            role=actor.role.value,
            session_id=session_id,
            action=action,
            target_uuid=target_uuid,
            outcome="SUCCESS",
            metadata={
                "journal_id": journal_id,
                "deleted_vectors": result.deleted_vectors,
                "compacted": result.compacted,
                "remaining_vectors": result.remaining_vectors,
            },
        )
    return result
