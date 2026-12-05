"""Document ingestion stage orchestrator executed by Celery workers."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from Cache.redis_cache import RedisCoordinator
from Core.config import Settings, get_settings
from Core.exceptions import ValidationError
from Core.logging import get_logger
from Core.memory import release_process_memory
from Database.models import Document, IngestionJob
from Database.repositories import DocumentRepository
from Database.session import session_scope
from Ingestion.validators import validate_document_bytes
from Storage.local import LocalTenantStorage

logger = get_logger(__name__)

# Ordered canonical stages matching Section 12
INGESTION_STAGES: list[tuple[str, int]] = [
    ("upload", 5),
    ("validation", 12),
    ("pdf_extraction", 30),
    ("ocr", 48),
    ("table_chart_image_extraction", 62),
    ("chunking", 74),
    ("embedding", 88),
    ("database_storage", 95),
    ("completed", 100),
]


class IngestionOrchestrator:
    """Runs the 9-stage multimodal ingestion pipeline with persistent DB progress."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.storage = LocalTenantStorage(self.settings)

    def run(
        self,
        *,
        document_id: uuid.UUID,
        job_id: uuid.UUID,
        owner_id: uuid.UUID,
        session_factory=None,
    ) -> dict[str, Any]:
        with session_scope(session_factory) as db:
            doc = DocumentRepository.get_document(db, owner_id=owner_id, document_id=document_id)
            job = db.get(IngestionJob, job_id)
            if doc is None or job is None:
                raise ValidationError(f"Document {document_id} or job {job_id} not found")

            # Idempotency guard: never reprocess already-completed document/job
            if doc.status == "completed" and job.status == "completed":
                logger.info("ingestion_idempotent_skip", document_id=str(document_id))
                return {"status": "completed", "skipped": True, "document_id": str(document_id)}

            doc.status = "processing"
            DocumentRepository.update_job_stage(
                db,
                job_id=job_id,
                status="running",
                current_stage="validation",
                progress_percent=12,
                detail={"status": "started"},
            )
            storage_rel_path = doc.storage_path
            orig_filename = doc.original_filename
            mime_type = doc.mime_type

        doc_path: Path = self.storage.resolve_relative_path(storage_rel_path)
        doc_bytes = doc_path.read_bytes()
        validated = validate_document_bytes(
            content=doc_bytes,
            filename=orig_filename,
            declared_mime_type=mime_type,
            settings=self.settings,
        )

        # Hook into Phase 4+5 extractors/chunkers/embedders when available
        try:
            extracted = self._run_extraction_stages(
                document_id=document_id,
                job_id=job_id,
                owner_id=owner_id,
                pdf_bytes=doc_bytes,
                pdf_path=doc_path,
                original_filename=orig_filename,
                page_count=validated.page_count,
                session_factory=session_factory,
            )
        finally:
            release_process_memory()

        # Invalidate tenant caches once new document version lands
        RedisCoordinator(settings=self.settings).invalidate_user_rag_cache(owner_id)

        with session_scope(session_factory) as db:
            doc = DocumentRepository.get_document(db, owner_id=owner_id, document_id=document_id)
            if doc is not None:
                doc.page_count = validated.page_count
                doc.status = "completed"
                doc.error_message = None
                doc.document_type_summary = extracted.get("summary", {})
            DocumentRepository.update_job_stage(
                db,
                job_id=job_id,
                status="completed",
                current_stage="completed",
                progress_percent=100,
                detail=extracted.get("summary", {}),
            )

        return {"status": "completed", "document_id": str(document_id), **extracted}

    def _run_extraction_stages(
        self,
        *,
        document_id: uuid.UUID,
        job_id: uuid.UUID,
        owner_id: uuid.UUID,
        pdf_bytes: bytes,
        pdf_path: Path,
        original_filename: str,
        page_count: int,
        session_factory=None,
    ) -> dict[str, Any]:
        """Execute stages 3..8 through Docling/PyMuPDF/OCR extraction, chunking, embedding, and DB storage."""
        from Ingestion.pipeline import MultimodalPDFPipeline

        pipeline = MultimodalPDFPipeline(settings=self.settings, storage=self.storage)

        def progress_cb(stage: str, percent: int, detail: dict[str, Any]) -> None:
            self._checkpoint(
                job_id=job_id,
                stage=stage,
                percent=percent,
                detail=detail,
                session_factory=session_factory,
            )

        return pipeline.process_and_store(
            document_id=document_id,
            owner_id=owner_id,
            pdf_path=pdf_path,
            pdf_bytes=pdf_bytes,
            original_filename=original_filename,
            progress_callback=progress_cb,
            session_factory=session_factory,
        )

    @staticmethod
    def _checkpoint(
        *,
        job_id: uuid.UUID,
        stage: str,
        percent: int,
        detail: dict[str, Any],
        session_factory=None,
    ) -> None:
        with session_scope(session_factory) as db:
            DocumentRepository.update_job_stage(
                db,
                job_id=job_id,
                status="running",
                current_stage=stage,
                progress_percent=percent,
                detail=detail,
            )

    @staticmethod
    def record_attempt_started(
        *,
        job_id: uuid.UUID,
        session_factory=None,
    ) -> None:
        with session_scope(session_factory) as db:
            job = db.get(IngestionJob, job_id)
            if job is not None:
                job.attempt_count = int(job.attempt_count or 0) + 1
                db.flush()

    @staticmethod
    def mark_failed(
        *,
        document_id: uuid.UUID,
        job_id: uuid.UUID,
        owner_id: uuid.UUID,
        error_message: str,
        session_factory=None,
    ) -> None:
        with session_scope(session_factory) as db:
            doc = DocumentRepository.get_document(db, owner_id=owner_id, document_id=document_id)
            if doc is not None:
                doc.status = "failed"
                doc.error_message = error_message[:2000]
            job = db.get(IngestionJob, job_id)
            if job is not None:
                DocumentRepository.update_job_stage(
                    db,
                    job_id=job_id,
                    status="failed",
                    current_stage=job.current_stage,
                    progress_percent=job.progress_percent,
                    error_message=error_message[:2000],
                )
