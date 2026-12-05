"""Chunk schemas preserving ownership, provenance, page spans, headings, and multimodal metadata."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ChunkRecord:
    """A database-ready chunk produced from an ExtractedDocument."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    owner_id: uuid.UUID
    parent_chunk_id: uuid.UUID | None
    chunk_index: int
    chunk_type: str  # parent | child | normal | table | chart | image_context
    evidence_type: str  # text | ocr | table | chart | image_context
    page_start: int
    page_end: int
    heading_path: list[str]
    content: str
    token_count: int
    extraction_method: str
    extraction_confidence: float
    is_approximate: bool = False
    bbox: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_embeddable(self) -> bool:
        """Parent chunks serve as full context containers; leaf/multimodal chunks are embedded."""
        return self.chunk_type != "parent"
