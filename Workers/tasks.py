"""Celery tasks for asynchronous document ingestion with retries and idempotency."""

from __future__ import annotations

import uuid
from typing import Any

from Core.config import get_settings
from Core.exceptions import OllamaServiceError, OllamaTimeoutError, ValidationError
from Core.logging import get_logger
from Cache.redis_cache import RedisCoordinator
from Workers.celery_app import celery_app
from Workers.pipeline_runner import IngestionOrchestrator

logger = get_logger(__name__)

TRANSIENT_EXCEPTIONS = (
    OllamaServiceError,
    OllamaTimeoutError,
    ConnectionError,
    TimeoutError,
    OSError,
)


@celery_app.task(
    bind=True,
    name="workers.process_document",
    max_retries=3,
    default_retry_delay=5,
)
def process_document_task(
    self,
    document_id: str,
    job_id: str,
    owner_id: str,
) -> dict[str, Any]:
    """Process an uploaded PDF asynchronously through the 9-stage ingestion pipeline."""
    settings = get_settings()
    doc_uuid = uuid.UUID(document_id)
    job_uuid = uuid.UUID(job_id)
    owner_uuid = uuid.UUID(owner_id)

    coordinator = RedisCoordinator(settings=settings)
    with coordinator.ingestion_lock(doc_uuid, ttl_seconds=settings.celery_task_time_limit) as acquired:
        if not acquired:
            logger.info("duplicate_ingestion_task_skipped", document_id=document_id, job_id=job_id)
            return {"status": "skipped_duplicate", "document_id": document_id}

        orchestrator = IngestionOrchestrator(settings=settings)
        IngestionOrchestrator.record_attempt_started(job_id=job_uuid)
        try:
            return orchestrator.run(
                document_id=doc_uuid,
                job_id=job_uuid,
                owner_id=owner_uuid,
            )
        except ValidationError as exc:
            # Non-retryable validation failure
            logger.error(
                "ingestion_validation_failed",
                document_id=document_id,
                job_id=job_id,
                error=str(exc),
            )
            IngestionOrchestrator.mark_failed(
                document_id=doc_uuid,
                job_id=job_uuid,
                owner_id=owner_uuid,
                error_message=str(exc),
            )
            return {"status": "failed", "error": str(exc), "document_id": document_id}
        except TRANSIENT_EXCEPTIONS as exc:
            attempt = int(getattr(self.request, "retries", 0))
            if attempt < self.max_retries:
                countdown = min(60, 5 * (2**attempt))
                logger.warning(
                    "ingestion_retrying_transient_error",
                    document_id=document_id,
                    attempt=attempt + 1,
                    countdown=countdown,
                    error=str(exc),
                )
                raise self.retry(exc=exc, countdown=countdown)
            IngestionOrchestrator.mark_failed(
                document_id=doc_uuid,
                job_id=job_uuid,
                owner_id=owner_uuid,
                error_message=f"Exhausted retries after transient error: {exc}",
            )
            raise
        except Exception as exc:
            logger.exception("ingestion_unexpected_failure", document_id=document_id, job_id=job_id)
            IngestionOrchestrator.mark_failed(
                document_id=doc_uuid,
                job_id=job_uuid,
                owner_id=owner_uuid,
                error_message=str(exc),
            )
            raise
