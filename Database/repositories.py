"""Tenant-scoped PostgreSQL repositories."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from Database.models import (
    Chunk,
    Document,
    DocumentPage,
    EmbeddingRecord,
    IngestionJob,
    QueryHistory,
    RefreshToken,
    User,
)


class UserRepository:
    """Data access for users and refresh tokens."""

    @staticmethod
    def get_by_email(db: Session, email: str) -> User | None:
        stmt = select(User).where(User.email == email.strip().lower())
        return db.scalar(stmt)

    @staticmethod
    def get_by_id(db: Session, user_id: uuid.UUID) -> User | None:
        return db.get(User, user_id)

    @staticmethod
    def create_user(
        db: Session, *, email: str, password_hash: str, full_name: str | None = None
    ) -> User:
        user = User(
            email=email.strip().lower(),
            password_hash=password_hash,
            full_name=full_name.strip() if full_name else None,
        )
        db.add(user)
        db.flush()
        return user

    @staticmethod
    def store_refresh_token(
        db: Session,
        *,
        user_id: uuid.UUID,
        family_id: uuid.UUID,
        token_hash: str,
        expires_at: datetime,
        parent_id: uuid.UUID | None = None,
    ) -> RefreshToken:
        record = RefreshToken(
            user_id=user_id,
            family_id=family_id,
            token_hash=token_hash,
            parent_id=parent_id,
            expires_at=expires_at,
        )
        db.add(record)
        db.flush()
        return record

    @staticmethod
    def get_refresh_token_for_update(db: Session, token_hash: str) -> RefreshToken | None:
        stmt = (
            select(RefreshToken)
            .where(RefreshToken.token_hash == token_hash)
            .with_for_update()
        )
        return db.scalar(stmt)

    @staticmethod
    def revoke_token_family(db: Session, family_id: uuid.UUID) -> int:
        stmt = (
            update(RefreshToken)
            .where(RefreshToken.family_id == family_id, RefreshToken.revoked.is_(False))
            .values(revoked=True)
        )
        res = db.execute(stmt)
        return int(res.rowcount or 0)

    @staticmethod
    def revoke_all_user_tokens(db: Session, user_id: uuid.UUID) -> int:
        stmt = (
            update(RefreshToken)
            .where(RefreshToken.user_id == user_id, RefreshToken.revoked.is_(False))
            .values(revoked=True)
        )
        res = db.execute(stmt)
        return int(res.rowcount or 0)


class DocumentRepository:
    """Strictly tenant-isolated document and ingestion job persistence."""

    @staticmethod
    def create_document_with_job(
        db: Session,
        *,
        owner_id: uuid.UUID,
        original_filename: str,
        storage_path: str,
        mime_type: str,
        file_size_bytes: int,
        sha256_hash: str,
        document_id: uuid.UUID | None = None,
        page_count: int = 0,
    ) -> tuple[Document, IngestionJob]:
        doc_uuid = document_id or uuid.uuid4()
        doc = Document(
            id=doc_uuid,
            owner_id=owner_id,
            original_filename=original_filename,
            storage_path=storage_path,
            mime_type=mime_type,
            file_size_bytes=file_size_bytes,
            sha256_hash=sha256_hash,
            page_count=page_count,
            status="queued",
        )
        db.add(doc)
        db.flush()

        job = IngestionJob(
            document_id=doc.id,
            owner_id=owner_id,
            status="queued",
            current_stage="upload",
            progress_percent=5,
            stage_details={"upload": {"status": "completed"}},
        )
        db.add(job)
        db.flush()
        return doc, job

    @staticmethod
    def list_documents(
        db: Session, *, owner_id: uuid.UUID, limit: int = 50, offset: int = 0
    ) -> list[Document]:
        stmt = (
            select(Document)
            .where(Document.owner_id == owner_id)
            .order_by(Document.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(db.scalars(stmt).all())

    @staticmethod
    def get_document(
        db: Session, *, owner_id: uuid.UUID, document_id: uuid.UUID
    ) -> Document | None:
        stmt = select(Document).where(
            Document.id == document_id,
            Document.owner_id == owner_id,
        )
        return db.scalar(stmt)

    @staticmethod
    def get_latest_job(
        db: Session, *, owner_id: uuid.UUID, document_id: uuid.UUID
    ) -> IngestionJob | None:
        stmt = (
            select(IngestionJob)
            .where(
                IngestionJob.document_id == document_id,
                IngestionJob.owner_id == owner_id,
            )
            .order_by(IngestionJob.created_at.desc())
            .limit(1)
        )
        return db.scalar(stmt)

    @staticmethod
    def get_document_versions(
        db: Session, *, owner_id: uuid.UUID, document_ids: list[uuid.UUID] | None = None
    ) -> dict[str, int]:
        """Return mapping of document_id -> version for cache key versioning."""
        stmt = select(Document.id, Document.version).where(
            Document.owner_id == owner_id,
            Document.status == "completed",
        )
        if document_ids:
            stmt = stmt.where(Document.id.in_(document_ids))
        rows = db.execute(stmt).all()
        return {str(row[0]): int(row[1]) for row in rows}

    @staticmethod
    def delete_document(
        db: Session, *, owner_id: uuid.UUID, document_id: uuid.UUID
    ) -> Document | None:
        doc = DocumentRepository.get_document(db, owner_id=owner_id, document_id=document_id)
        if doc is None:
            return None
        # Explicit cascading cleanup inside transaction
        db.execute(
            delete(EmbeddingRecord).where(
                EmbeddingRecord.document_id == document_id,
                EmbeddingRecord.owner_id == owner_id,
            )
        )
        db.execute(
            delete(Chunk).where(
                Chunk.document_id == document_id,
                Chunk.owner_id == owner_id,
            )
        )
        db.execute(
            delete(DocumentPage).where(
                DocumentPage.document_id == document_id,
                DocumentPage.owner_id == owner_id,
            )
        )
        db.execute(
            delete(IngestionJob).where(
                IngestionJob.document_id == document_id,
                IngestionJob.owner_id == owner_id,
            )
        )
        db.delete(doc)
        db.flush()
        return doc

    @staticmethod
    def update_job_stage(
        db: Session,
        *,
        job_id: uuid.UUID,
        status: str,
        current_stage: str,
        progress_percent: int,
        detail: dict[str, Any] | None = None,
        error_message: str | None = None,
        increment_attempt: bool = False,
    ) -> None:
        job = db.get(IngestionJob, job_id)
        if job is None:
            return
        now = datetime.now(timezone.utc)
        job.status = status
        job.current_stage = current_stage
        job.progress_percent = progress_percent
        if detail is not None:
            merged = dict(job.stage_details or {})
            merged[current_stage] = detail
            job.stage_details = merged
        if error_message is not None:
            job.error_message = error_message
        if increment_attempt:
            job.attempt_count = int(job.attempt_count or 0) + 1
        if status == "running" and job.started_at is None:
            job.started_at = now
        if status in {"completed", "failed"}:
            job.completed_at = now
        job.updated_at = now
        db.flush()


class QueryHistoryRepository:
    """Tenant-scoped storage for RAG query logs."""

    @staticmethod
    def record_query(
        db: Session,
        *,
        owner_id: uuid.UUID,
        query_text: str,
        rewritten_query: str | None,
        document_ids: list[str] | None,
        answer_json: dict[str, Any],
        grounding_status: str,
        cache_hit: bool,
        retry_count: int,
        latency_ms: float,
    ) -> QueryHistory:
        row = QueryHistory(
            owner_id=owner_id,
            query_text=query_text,
            rewritten_query=rewritten_query,
            document_ids=document_ids,
            answer_json=answer_json,
            grounding_status=grounding_status,
            cache_hit=cache_hit,
            retry_count=retry_count,
            latency_ms=latency_ms,
        )
        db.add(row)
        db.flush()
        return row
