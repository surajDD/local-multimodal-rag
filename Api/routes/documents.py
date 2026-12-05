"""Tenant-isolated document management and asynchronous upload endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, UploadFile, status
from sqlalchemy.orm import Session

from Api.deps import enforce_rate_limit, get_current_user, get_redis_dep
from Api.schemas.documents import (
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentSummary,
    DocumentUploadResponse,
    IngestionProgressResponse,
)
from Cache.redis_cache import RedisCoordinator
from Core.config import Settings, get_settings
from Core.exceptions import AppError, NotFoundError, PayloadTooLargeError
from Core.logging import get_logger
from Database.models import User
from Database.repositories import DocumentRepository
from Database.session import get_db
from Guardrails.guardrail_service import GuardrailService
from Ingestion.validators import validate_document_bytes
from Storage.local import LocalTenantStorage
from Workers.tasks import process_document_task

logger = get_logger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])

_CHUNK_READ_BYTES = 1024 * 1024


def _to_progress(job) -> IngestionProgressResponse:
    return IngestionProgressResponse(
        job_id=job.id,
        document_id=job.document_id,
        status=job.status,
        current_stage=job.current_stage,
        progress_percent=job.progress_percent,
        stage_details=job.stage_details or {},
        attempt_count=job.attempt_count,
        error_message=job.error_message,
        started_at=job.started_at,
        completed_at=job.completed_at,
        updated_at=job.updated_at,
    )


def _to_summary(doc) -> DocumentSummary:
    return DocumentSummary(
        id=doc.id,
        original_filename=doc.original_filename,
        mime_type=doc.mime_type,
        file_size_bytes=doc.file_size_bytes,
        version=doc.version,
        page_count=doc.page_count,
        status=doc.status,
        document_type_summary=doc.document_type_summary or {},
        error_message=doc.error_message,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(enforce_rate_limit("upload"))],
)
async def upload_document(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DocumentUploadResponse:
    """Validate PDF upload, store per-tenant, persist DB job, and dispatch to Celery."""
    max_bytes = settings.max_upload_size_bytes
    chunks: list[bytes] = []
    total_read = 0
    while True:
        chunk = await file.read(_CHUNK_READ_BYTES)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise PayloadTooLargeError(
                f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes"
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    doc_id = uuid.uuid4()
    validated = validate_document_bytes(
        content=raw_bytes,
        filename=file.filename,
        declared_mime_type=file.content_type,
        settings=settings,
    )
    guardrails = GuardrailService(settings=settings)
    guardrails.validate_document_upload_security(
        owner_id=current_user.id,
        document_id=doc_id,
        content=raw_bytes,
        file_format=validated.file_format,
    )

    storage = LocalTenantStorage(settings=settings)
    storage_rel_path = storage.save_uploaded_document(
        owner_id=current_user.id,
        document_id=doc_id,
        content=raw_bytes,
        extension=f".{validated.file_format}",
    )

    doc, job = DocumentRepository.create_document_with_job(
        db,
        document_id=doc_id,
        owner_id=current_user.id,
        original_filename=validated.safe_filename,
        storage_path=storage_rel_path,
        mime_type=validated.mime_type,
        file_size_bytes=validated.file_size_bytes,
        sha256_hash=validated.sha256_hash,
        page_count=validated.page_count,
    )
    db.commit()

    try:
        async_result = process_document_task.delay(
            str(doc.id), str(job.id), str(current_user.id)
        )
        job.celery_task_id = str(async_result.id)
        db.commit()
    except Exception as exc:
        logger.error("celery_dispatch_failed", document_id=str(doc.id), error=str(exc))
        doc.status = "failed"
        doc.error_message = "Failed to queue background ingestion job"
        job.status = "failed"
        job.error_message = "Background queue unavailable"
        db.commit()
        raise AppError("Background ingestion queue is unavailable") from exc

    logger.info(
        "document_queued",
        document_id=str(doc.id),
        job_id=str(job.id),
        owner_id=str(current_user.id),
        pages=validated.page_count,
    )
    return DocumentUploadResponse(
        document_id=doc.id,
        job_id=job.id,
        filename=doc.original_filename,
        mime_type=doc.mime_type,
        file_size_bytes=doc.file_size_bytes,
        page_count=doc.page_count,
        status=doc.status,
        message="Document accepted and queued for background multimodal ingestion.",
    )


@router.get("", response_model=list[DocumentSummary])
def list_documents(
    limit: int = 50,
    offset: int = 0,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DocumentSummary]:
    safe_limit = min(max(1, limit), 100)
    safe_offset = max(0, offset)
    docs = DocumentRepository.list_documents(
        db, owner_id=current_user.id, limit=safe_limit, offset=safe_offset
    )
    return [_to_summary(d) for d in docs]


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentDetailResponse:
    doc = DocumentRepository.get_document(
        db, owner_id=current_user.id, document_id=document_id
    )
    if doc is None:
        raise NotFoundError("Document not found")
    job = DocumentRepository.get_latest_job(
        db, owner_id=current_user.id, document_id=document_id
    )
    return DocumentDetailResponse(
        **_to_summary(doc).model_dump(),
        sha256_hash=doc.sha256_hash,
        latest_job=_to_progress(job) if job else None,
    )


@router.get("/{document_id}/progress", response_model=IngestionProgressResponse)
def get_document_progress(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> IngestionProgressResponse:
    doc = DocumentRepository.get_document(
        db, owner_id=current_user.id, document_id=document_id
    )
    if doc is None:
        raise NotFoundError("Document not found")
    job = DocumentRepository.get_latest_job(
        db, owner_id=current_user.id, document_id=document_id
    )
    if job is None:
        raise NotFoundError("Ingestion job not found")
    return _to_progress(job)


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    redis_client=Depends(get_redis_dep),
) -> DocumentDeleteResponse:
    deleted_doc = DocumentRepository.delete_document(
        db, owner_id=current_user.id, document_id=document_id
    )
    if deleted_doc is None:
        raise NotFoundError("Document not found")
    db.commit()

    storage = LocalTenantStorage(settings=settings)
    files_removed = storage.delete_document_files(current_user.id, document_id)
    invalidated = RedisCoordinator(
        redis_client=redis_client, settings=settings
    ).invalidate_user_rag_cache(current_user.id)

    logger.info(
        "document_deleted",
        document_id=str(document_id),
        owner_id=str(current_user.id),
        files_removed=files_removed,
        cache_invalidated=invalidated,
    )
    return DocumentDeleteResponse(
        deleted=True,
        document_id=document_id,
        files_removed=files_removed,
        cache_entries_invalidated=invalidated,
    )
