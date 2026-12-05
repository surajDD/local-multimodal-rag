"""Retrieval guardrails enforcing tenant isolation, active document status, and version integrity."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from Database.models import Document
from Guardrails.safety_policy import SafetyPolicy, load_safety_policy
from Retrieval.hybrid import RetrievedChunk


@dataclass(slots=True)
class PreRetrievalCheckResult:
    allowed: bool
    authorized_document_ids: list[uuid.UUID] | None
    document_versions: dict[str, int]
    rejected_document_ids: list[uuid.UUID] = field(default_factory=list)
    reason: str | None = None


@dataclass(slots=True)
class PostRetrievalValidationResult:
    valid_chunks: list[RetrievedChunk]
    rejected_count: int = 0
    rejection_reasons: list[str] = field(default_factory=list)


class RetrievalValidator:
    """Validates document authorization before retrieval and chunk ownership/status after retrieval."""

    def __init__(self, policy: SafetyPolicy | None = None) -> None:
        self.policy = policy or load_safety_policy()

    def validate_pre_retrieval(
        self,
        db: Session,
        *,
        owner_id: uuid.UUID,
        requested_document_ids: list[uuid.UUID] | None = None,
    ) -> PreRetrievalCheckResult:
        """Ensure only completed documents owned by owner_id are eligible for retrieval."""
        stmt = select(Document.id, Document.version, Document.status).where(
            Document.owner_id == owner_id
        )
        if requested_document_ids:
            stmt = stmt.where(Document.id.in_(requested_document_ids))

        rows = db.execute(stmt).all()
        active_versions: dict[str, int] = {}
        authorized_ids: list[uuid.UUID] = []

        for doc_id, version, doc_status in rows:
            if doc_status == "completed":
                authorized_ids.append(doc_id)
                active_versions[str(doc_id)] = int(version)

        if requested_document_ids:
            req_set = set(requested_document_ids)
            auth_set = set(authorized_ids)
            rejected = list(req_set - auth_set)
            if not authorized_ids:
                return PreRetrievalCheckResult(
                    allowed=False,
                    authorized_document_ids=[],
                    document_versions={},
                    rejected_document_ids=rejected,
                    reason="Requested documents are missing, inaccessible, or not yet completed.",
                )
            return PreRetrievalCheckResult(
                allowed=True,
                authorized_document_ids=authorized_ids,
                document_versions=active_versions,
                rejected_document_ids=rejected,
            )

        if not authorized_ids:
            return PreRetrievalCheckResult(
                allowed=False,
                authorized_document_ids=[],
                document_versions={},
                reason="No completed documents exist for this user.",
            )

        return PreRetrievalCheckResult(
            allowed=True,
            authorized_document_ids=authorized_ids,
            document_versions=active_versions,
        )

    def validate_retrieved_chunks(
        self,
        db: Session,
        *,
        owner_id: uuid.UUID,
        chunks: list[RetrievedChunk],
        authorized_document_ids: list[uuid.UUID] | None = None,
    ) -> PostRetrievalValidationResult:
        """Verify every retrieved chunk belongs to owner_id and an active completed document."""
        if not chunks:
            return PostRetrievalValidationResult(valid_chunks=[])

        doc_ids = list({c.document_id for c in chunks})
        active_docs = set(
            db.scalars(
                select(Document.id).where(
                    Document.id.in_(doc_ids),
                    Document.owner_id == owner_id,
                    Document.status == "completed",
                )
            ).all()
        )
        if authorized_document_ids is not None:
            active_docs &= set(authorized_document_ids)

        valid: list[RetrievedChunk] = []
        rejected = 0
        reasons: list[str] = []

        for chunk in chunks:
            if chunk.owner_id != owner_id:
                rejected += 1
                reasons.append(f"cross_tenant_chunk_blocked:{chunk.chunk_id}")
                continue
            if chunk.document_id not in active_docs:
                rejected += 1
                reasons.append(f"inactive_or_unauthorized_doc:{chunk.document_id}")
                continue
            if chunk.page_start < 1 or chunk.page_end < chunk.page_start:
                rejected += 1
                reasons.append(f"invalid_page_range:{chunk.chunk_id}")
                continue
            if not chunk.content or not chunk.content.strip():
                rejected += 1
                reasons.append(f"empty_chunk:{chunk.chunk_id}")
                continue
            valid.append(chunk)
            if len(valid) >= self.policy.max_retrieved_chunks:
                break

        return PostRetrievalValidationResult(
            valid_chunks=valid,
            rejected_count=rejected,
            rejection_reasons=reasons,
        )
