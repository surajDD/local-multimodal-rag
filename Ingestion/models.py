"""Structured schemas for multimodal PDF extraction."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ExtractedBlock:
    """A structured text block (heading, paragraph, list item, caption) in reading order."""

    page_number: int
    block_index: int
    block_type: str  # heading | paragraph | list_item | caption | ocr_text
    text: str
    heading_path: list[str] = field(default_factory=list)
    extraction_method: str = "docling"
    extraction_confidence: float = 0.95
    bbox: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExtractedTable:
    """A structured table preserving headers, rows, cells, page number, and coordinates."""

    page_number: int
    table_index: int
    headers: list[str]
    rows: list[list[str]]
    markdown: str
    heading_path: list[str] = field(default_factory=list)
    caption: str | None = None
    extraction_method: str = "docling_table"
    extraction_confidence: float = 0.92
    bbox: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExtractedVisual:
    """A detected chart, graph, diagram, or embedded image with context and OCR/VLM details."""

    page_number: int
    visual_index: int
    visual_kind: str  # chart | image | diagram
    image_path: str
    caption: str | None = None
    surrounding_text: str = ""
    heading_path: list[str] = field(default_factory=list)
    ocr_text: str = ""
    chart_title: str | None = None
    legend_items: list[str] = field(default_factory=list)
    axis_labels: dict[str, str] = field(default_factory=dict)
    units: str | None = None
    data_points: list[dict[str, Any]] = field(default_factory=list)
    summary_text: str = ""
    is_approximate: bool = False
    extraction_method: str = "pymupdf_image"
    extraction_confidence: float = 0.80
    bbox: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExtractedPage:
    """Per-page extraction summary combining Docling, PyMuPDF, OCR, and multimodal visuals."""

    page_number: int
    is_scanned: bool
    extraction_method: str
    extraction_confidence: float
    raw_text: str
    rendered_image_path: str | None = None
    blocks: list[ExtractedBlock] = field(default_factory=list)
    tables: list[ExtractedTable] = field(default_factory=list)
    visuals: list[ExtractedVisual] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ExtractedDocument:
    """Complete extracted multimodal document payload ready for chunking & DB storage."""

    document_id: uuid.UUID
    owner_id: uuid.UUID
    original_filename: str
    page_count: int
    pages: list[ExtractedPage] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
