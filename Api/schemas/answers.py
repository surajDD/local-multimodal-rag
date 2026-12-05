"""Pydantic schemas for grounded question answering endpoint."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field


class AnswerRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    document_ids: list[uuid.UUID] | None = None
    top_k: int | None = Field(default=None, ge=1, le=25)
    retrieval_top_k: int | None = Field(default=None, ge=1, le=50)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k_sampling: int | None = Field(default=None, ge=1, le=200)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.0)
    max_tokens: int | None = Field(default=None, ge=64, le=4096)
    min_relevance_score: float | None = Field(default=None, ge=0.0, le=1.0)
    expand_parents: bool = True
    rerank: bool = True
    enable_thinking: bool | None = None
    use_cache: bool = True


class CitationItem(BaseModel):
    document_id: str
    document_name: str
    page_start: int
    page_end: int
    chunk_id: str
    evidence_type: str
    extraction_method: str
    extraction_confidence: float
    is_approximate: bool
    heading_path: list[str] = Field(default_factory=list)


class AnswerResponse(BaseModel):
    answer: str
    grounding_status: str
    citations: list[CitationItem]
    supporting_evidence: list[dict[str, Any]]
    retrieval_statistics: dict[str, Any]
    reranking_information: dict[str, Any]
    cache_status: dict[str, Any]
    guardrails: dict[str, Any] = Field(default_factory=dict)
    generation_parameters: dict[str, Any] = Field(default_factory=dict)
    insufficient_reason: str | None = None
    latency_ms: float
