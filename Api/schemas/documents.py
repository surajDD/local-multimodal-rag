"""Pydantic schemas for document upload, listing, progress, and deletion."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel


class DocumentUploadResponse(BaseModel):
    document_id: uuid.UUID
    job_id: uuid.UUID
    filename: str
    mime_type: str
    file_size_bytes: int
    page_count: int
    status: str
    message: str


class DocumentSummary(BaseModel):
    id: uuid.UUID
    original_filename: str
    mime_type: str
    file_size_bytes: int
    version: int
    page_count: int
    status: str
    document_type_summary: dict[str, Any]
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentDetailResponse(DocumentSummary):
    sha256_hash: str
    latest_job: IngestionProgressResponse | None = None


class IngestionProgressResponse(BaseModel):
    job_id: uuid.UUID
    document_id: uuid.UUID
    status: str
    current_stage: str
    progress_percent: int
    stage_details: dict[str, Any]
    attempt_count: int
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    updated_at: datetime


class DocumentDeleteResponse(BaseModel):
    deleted: bool
    document_id: uuid.UUID
    files_removed: bool
    cache_entries_invalidated: int
