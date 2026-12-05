"""End-to-end multimodal PDF ingestion pipeline combining Docling, PyMuPDF, Tesseract OCR, and local Vision."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from Core.config import Settings, get_settings
from Core.logging import get_logger
from Core.security import neutralize_prompt_injection
from Database.models import DocumentPage
from Database.session import session_scope
from Guardrails.guardrail_service import GuardrailService
from Ingestion.docling_extractor import DoclingExtractor
from Ingestion.models import (
    ExtractedBlock,
    ExtractedDocument,
    ExtractedPage,
    ExtractedVisual,
)
from Ingestion.multimodal import MultimodalVisualAnalyzer
from Ingestion.ocr import TesseractOCRService
from Ingestion.office_extractors import DocxExtractor, ExcelExtractor
from Ingestion.pymupdf_extractor import PyMuPDFExtractor
from Storage.local import LocalTenantStorage

logger = get_logger(__name__)

ProgressCallback = Callable[[str, int, dict[str, Any]], None]


class MultimodalPDFPipeline:
    """Coordinates Docling structure extraction, PyMuPDF rendering, OCR, and chart/image analysis."""

    def __init__(
        self,
        settings: Settings | None = None,
        storage: LocalTenantStorage | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.storage = storage or LocalTenantStorage(self.settings)
        self.docling = DoclingExtractor(self.settings)
        self.pymupdf = PyMuPDFExtractor(self.settings)
        self.ocr = TesseractOCRService(self.settings)
        self.vision = MultimodalVisualAnalyzer(self.settings)
        self.docx_extractor = DocxExtractor(
            self.settings, self.storage, self.ocr, self.vision
        )
        self.excel_extractor = ExcelExtractor(
            self.settings, self.storage, self.ocr, self.vision
        )

    def extract_document(
        self,
        *,
        document_id: uuid.UUID,
        owner_id: uuid.UUID,
        pdf_path: Path,
        original_filename: str,
        progress_callback: ProgressCallback | None = None,
    ) -> ExtractedDocument:
        def report(stage: str, pct: int, detail: dict[str, Any]) -> None:
            if progress_callback is not None:
                progress_callback(stage, pct, detail)

        fmt_ext = pdf_path.suffix.lower() or Path(original_filename).suffix.lower()
        if fmt_ext in {".docx", ".xlsx", ".xls"}:
            if fmt_ext == ".docx":
                extracted = self.docx_extractor.extract(
                    document_id=document_id,
                    owner_id=owner_id,
                    file_path=pdf_path,
                    original_filename=original_filename,
                )
            else:
                extracted = self.excel_extractor.extract(
                    document_id=document_id,
                    owner_id=owner_id,
                    file_path=pdf_path,
                    original_filename=original_filename,
                    file_format=fmt_ext.lstrip("."),
                )
            report(
                "pdf_extraction",
                30,
                {
                    "file_format": fmt_ext.lstrip("."),
                    "page_count": extracted.page_count,
                    "docling_succeeded": False,
                    "docling_tables": extracted.summary.get("table_count", 0),
                },
            )
            report("ocr", 48, {"scanned_pages": 0, "ocr_pages": 0})
            report(
                "table_chart_image_extraction",
                62,
                {
                    "tables": extracted.summary.get("table_count", 0),
                    "charts": extracted.summary.get("chart_count", 0),
                    "images": extracted.summary.get("image_count", 0),
                    "vision_calls": extracted.summary.get("vision_calls", 0),
                },
            )
            GuardrailService(self.settings).inspect_and_sanitize_document(extracted)
            return extracted

        # Stage 3: Docling structured extraction + PyMuPDF rendering/region discovery
        if (
            self.settings.effective_memory_profile == "low_8gb"
            and self.settings.docling_enabled
            and self.settings.ollama_sequential_model_loading
            and self.settings.ollama_unload_on_switch
        ):
            self.vision.ollama.unload_other_models("")

        docling_res = self.docling.extract(pdf_path)

        table_bboxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
        for page_no, tables in docling_res.tables_by_page.items():
            for tbl in tables:
                if tbl.bbox:
                    table_bboxes_by_page.setdefault(page_no, []).append(
                        (
                            float(tbl.bbox["l"]),
                            float(tbl.bbox["t"]),
                            float(tbl.bbox["r"]),
                            float(tbl.bbox["b"]),
                        )
                    )

        pymupdf_pages = self.pymupdf.extract(
            pdf_path,
            table_bboxes_by_page=table_bboxes_by_page,
            docling_picture_bboxes_by_page=docling_res.picture_bboxes_by_page,
        )
        report(
            "pdf_extraction",
            30,
            {
                "page_count": len(pymupdf_pages),
                "docling_succeeded": docling_res.succeeded,
                "docling_tables": sum(len(v) for v in docling_res.tables_by_page.values()),
            },
        )

        # Stage 4: OCR on scanned/low-text pages & persist page PNGs
        pages: list[ExtractedPage] = []
        scanned_pages = 0
        ocr_pages = 0

        for pm_page in pymupdf_pages:
            pno = pm_page.page_number
            page_rel_img = self.storage.save_page_image(
                owner_id=owner_id,
                document_id=document_id,
                page_number=pno,
                png_bytes=pm_page.rendered_png_bytes,
            )

            docling_blocks = list(docling_res.blocks_by_page.get(pno, []))
            docling_text = "\n".join(b.text for b in docling_blocks).strip()
            combined_text_len = max(len(docling_text), pm_page.char_count)
            is_scanned = combined_text_len < self.settings.ocr_min_text_chars_per_page

            warnings: list[str] = list(docling_res.warnings) if pno == 1 else []
            blocks: list[ExtractedBlock] = []

            if is_scanned:
                scanned_pages += 1
                ocr_pages += 1
                ocr_res = self.ocr.recognize_image_bytes(pm_page.rendered_png_bytes)
                safe_ocr, inj = neutralize_prompt_injection(ocr_res.text)
                if inj:
                    warnings.append(f"Sanitized {len(inj)} prompt-injection pattern(s) on page {pno}")

                if docling_blocks:
                    # Hybrid: keep any partial text blocks + append OCR text
                    for blk in docling_blocks:
                        blk.text, b_inj = neutralize_prompt_injection(blk.text)
                        blocks.append(blk)
                    if safe_ocr:
                        blocks.append(
                            ExtractedBlock(
                                page_number=pno,
                                block_index=len(blocks),
                                block_type="ocr_text",
                                text=safe_ocr,
                                heading_path=docling_res.heading_by_page.get(pno, []),
                                extraction_method="tesseract_ocr",
                                extraction_confidence=max(0.3, ocr_res.confidence),
                            )
                        )
                    method = "hybrid_ocr_docling"
                    conf = round((0.9 + max(0.3, ocr_res.confidence)) / 2.0, 3)
                else:
                    if safe_ocr:
                        blocks.append(
                            ExtractedBlock(
                                page_number=pno,
                                block_index=0,
                                block_type="ocr_text",
                                text=safe_ocr,
                                heading_path=docling_res.heading_by_page.get(pno, []),
                                extraction_method="tesseract_ocr",
                                extraction_confidence=max(0.3, ocr_res.confidence),
                            )
                        )
                    method = "tesseract_ocr"
                    conf = max(0.3, ocr_res.confidence) if safe_ocr else 0.2
            else:
                if docling_blocks:
                    for blk in docling_blocks:
                        blk.text, b_inj = neutralize_prompt_injection(blk.text)
                        if b_inj:
                            warnings.append(
                                f"Sanitized {len(b_inj)} prompt-injection pattern(s) on page {pno}"
                            )
                        blocks.append(blk)
                    method = "docling_text"
                    conf = 0.95
                else:
                    safe_pm, p_inj = neutralize_prompt_injection(pm_page.text)
                    if p_inj:
                        warnings.append(
                            f"Sanitized {len(p_inj)} prompt-injection pattern(s) on page {pno}"
                        )
                    if safe_pm:
                        blocks.append(
                            ExtractedBlock(
                                page_number=pno,
                                block_index=0,
                                block_type="paragraph",
                                text=safe_pm,
                                heading_path=docling_res.heading_by_page.get(pno, []),
                                extraction_method="pymupdf_text",
                                extraction_confidence=0.90,
                            )
                        )
                    method = "pymupdf_text"
                    conf = 0.90

            raw_page_text = "\n".join(b.text for b in blocks).strip()
            pages.append(
                ExtractedPage(
                    page_number=pno,
                    is_scanned=is_scanned,
                    extraction_method=method,
                    extraction_confidence=conf,
                    raw_text=raw_page_text,
                    rendered_image_path=page_rel_img,
                    blocks=blocks,
                    tables=list(docling_res.tables_by_page.get(pno, [])),
                    visuals=[],
                    warnings=warnings,
                )
            )

        report(
            "ocr",
            48,
            {"scanned_pages": scanned_pages, "ocr_pages": ocr_pages},
        )

        # Stage 5: Table, Chart, and Embedded Image extraction (OCR + selective Vision LLM)
        vision_calls = 0
        total_tables = 0
        total_charts = 0
        total_images = 0

        for page_obj, pm_page in zip(pages, pymupdf_pages):
            pno = page_obj.page_number
            total_tables += len(page_obj.tables)
            captions = docling_res.picture_captions_by_page.get(pno, [])
            heading_path = docling_res.heading_by_page.get(pno, [])

            for reg in pm_page.image_regions:
                fig_ocr = self.ocr.recognize_image_bytes(reg.png_bytes)

                # If whole page is a scanned full-page raster AND OCR already captured dense prose
                # (>= 60 words with normal sentence lines), avoid redundant vision call on text pages.
                # Always analyze sparse-text / chart / diagram / slide full-page images.
                if page_obj.is_scanned and reg.kind == "embedded_image":
                    bbox_w = reg.bbox.get("x1", 0) - reg.bbox.get("x0", 0)
                    bbox_h = reg.bbox.get("y1", 0) - reg.bbox.get("y0", 0)
                    pw = reg.bbox.get("page_width", 1)
                    ph = reg.bbox.get("page_height", 1)
                    ocr_lines = [ln for ln in fig_ocr.text.splitlines() if ln.strip()]
                    avg_words_per_line = (
                        fig_ocr.word_count / max(1, len(ocr_lines)) if ocr_lines else 0.0
                    )
                    if (
                        bbox_w >= pw * 0.85
                        and bbox_h >= ph * 0.85
                        and fig_ocr.word_count >= 60
                        and avg_words_per_line >= 5.0
                    ):
                        continue

                fig_rel_path = self.storage.save_figure_image(
                    owner_id=owner_id,
                    document_id=document_id,
                    page_number=pno,
                    figure_index=reg.region_index,
                    png_bytes=reg.png_bytes,
                )
                cap = (
                    captions[reg.region_index]
                    if reg.kind == "docling_picture" and reg.region_index < len(captions)
                    else None
                )

                use_vision = (
                    self.settings.enable_vision_chart_extraction
                    and vision_calls < self.settings.max_vision_figures_per_doc
                )
                if use_vision:
                    vision_calls += 1
                    vis_info = self.vision.analyze_image(
                        png_bytes=reg.png_bytes,
                        ocr_text=fig_ocr.text,
                        surrounding_text=reg.surrounding_text,
                        caption=cap,
                        heuristic_kind=reg.kind,
                    )
                else:
                    vis_info = self.vision._ocr_only_result(
                        heuristic_kind=reg.kind,
                        ocr_text=fig_ocr.text,
                        surrounding_text=reg.surrounding_text,
                        caption=cap,
                    )

                v_kind = vis_info["visual_kind"]
                if v_kind == "chart":
                    total_charts += 1
                else:
                    total_images += 1

                visual = ExtractedVisual(
                    page_number=pno,
                    visual_index=reg.region_index,
                    visual_kind=v_kind,
                    image_path=fig_rel_path,
                    caption=cap,
                    surrounding_text=reg.surrounding_text,
                    heading_path=list(heading_path),
                    ocr_text=fig_ocr.text,
                    chart_title=vis_info.get("chart_title"),
                    legend_items=vis_info.get("legend_items", []),
                    axis_labels=vis_info.get("axis_labels", {}),
                    units=vis_info.get("units"),
                    data_points=vis_info.get("data_points", []),
                    summary_text=vis_info.get("summary_text", ""),
                    is_approximate=bool(vis_info.get("is_approximate", False)),
                    extraction_method=str(vis_info.get("extraction_method", "pymupdf_image")),
                    extraction_confidence=float(vis_info.get("extraction_confidence", 0.75)),
                    bbox=reg.bbox,
                )
                page_obj.visuals.append(visual)

            # On pure chart/diagram scanned pages where vision succeeded and no prose blocks exist,
            # lower noisy tick-OCR block confidence so structured chart extraction wins retrieval.
            if (
                page_obj.is_scanned
                and page_obj.blocks
                and all(b.block_type == "ocr_text" for b in page_obj.blocks)
                and any(
                    v.visual_kind in {"chart", "diagram"}
                    and v.extraction_method.startswith("vision_")
                    and (v.data_points or len(v.summary_text) >= 40)
                    for v in page_obj.visuals
                )
            ):
                for blk in page_obj.blocks:
                    blk.extraction_confidence = min(blk.extraction_confidence, 0.45)

            # Ensure raw_text on DocumentPage is non-empty if a pure-image/chart page had 0 OCR text
            if not page_obj.raw_text.strip() and page_obj.visuals:
                vis_texts = [v.summary_text for v in page_obj.visuals if v.summary_text]
                if vis_texts:
                    page_obj.raw_text = "\n".join(vis_texts).strip()

        report(
            "table_chart_image_extraction",
            62,
            {
                "tables": total_tables,
                "charts": total_charts,
                "images": total_images,
                "vision_calls": vision_calls,
            },
        )

        summary = {
            "page_count": len(pages),
            "scanned_pages": scanned_pages,
            "has_text": any(not p.is_scanned and len(p.raw_text) > 0 for p in pages),
            "has_scanned_pages": scanned_pages > 0,
            "table_count": total_tables,
            "chart_count": total_charts,
            "image_count": total_images,
            "vision_calls": vision_calls,
        }

        extracted = ExtractedDocument(
            document_id=document_id,
            owner_id=owner_id,
            original_filename=original_filename,
            page_count=len(pages),
            pages=pages,
            summary=summary,
        )
        GuardrailService(self.settings).inspect_and_sanitize_document(extracted)
        return extracted

    def process_and_store(
        self,
        *,
        document_id: uuid.UUID,
        owner_id: uuid.UUID,
        pdf_path: Path,
        pdf_bytes: bytes,
        original_filename: str,
        progress_callback: ProgressCallback | None = None,
        session_factory=None,
    ) -> dict[str, Any]:
        """Extract document, chunk, embed, and store pages/chunks/embeddings in PostgreSQL."""
        extracted = self.extract_document(
            document_id=document_id,
            owner_id=owner_id,
            pdf_path=pdf_path,
            original_filename=original_filename,
            progress_callback=progress_callback,
        )

        # Phase 5 hooks: Chunking & Embedding (if available, else store pages only)
        chunk_records = []
        embedded_vectors: list[list[float]] = []
        embedding_dim = self.settings.embedding_expected_dimension
        embedding_model = self.settings.ollama_embedding_model

        try:
            from Chunking.strategies import MultimodalChunker
            from Embedding.service import EmbeddingService
        except ImportError:
            MultimodalChunker = None  # type: ignore[assignment]
            EmbeddingService = None  # type: ignore[assignment]

        if MultimodalChunker is not None and EmbeddingService is not None:
            chunker = MultimodalChunker(self.settings)
            chunk_records = chunker.chunk_document(extracted)
            if progress_callback:
                progress_callback(
                    "chunking",
                    74,
                    {"total_chunks": len(chunk_records), "strategy": self.settings.chunking_strategy},
                )

            embedder = EmbeddingService(self.settings)
            embeddable_chunks = [c for c in chunk_records if c.is_embeddable]
            if embeddable_chunks:
                texts_to_embed = [c.content for c in embeddable_chunks]
                embedded_vectors, embedding_dim = embedder.embed_texts(texts_to_embed)
            if progress_callback:
                progress_callback(
                    "embedding",
                    88,
                    {
                        "embedded_chunks": len(embedded_vectors),
                        "total_chunks": len(chunk_records),
                        "dimension": embedding_dim,
                    },
                )
        else:
            embeddable_chunks = []
            if progress_callback:
                progress_callback("chunking", 74, {"status": "skipped_pending_phase5"})
                progress_callback("embedding", 88, {"status": "skipped_pending_phase5"})

        # Stage 8: Database storage (transactional replacement for idempotency)
        self._persist_extracted_to_db(
            extracted=extracted,
            chunk_records=chunk_records,
            embeddable_chunks=embeddable_chunks,
            embedded_vectors=embedded_vectors,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            session_factory=session_factory,
        )
        if progress_callback:
            progress_callback(
                "database_storage",
                95,
                {"pages_stored": len(extracted.pages), "chunks_stored": len(chunk_records)},
            )

        return {"summary": extracted.summary, "chunk_count": len(chunk_records)}

    def _persist_extracted_to_db(
        self,
        *,
        extracted: ExtractedDocument,
        chunk_records: list[Any],
        embeddable_chunks: list[Any],
        embedded_vectors: list[list[float]],
        embedding_model: str,
        embedding_dim: int,
        session_factory=None,
    ) -> None:
        from sqlalchemy import delete
        from Database.models import Chunk, EmbeddingRecord

        with session_scope(session_factory) as db:
            # Clear prior pages/chunks cleanly if reprocessing idempotently
            db.execute(
                delete(EmbeddingRecord).where(
                    EmbeddingRecord.document_id == extracted.document_id,
                    EmbeddingRecord.owner_id == extracted.owner_id,
                )
            )
            db.execute(
                delete(Chunk).where(
                    Chunk.document_id == extracted.document_id,
                    Chunk.owner_id == extracted.owner_id,
                )
            )
            db.execute(
                delete(DocumentPage).where(
                    DocumentPage.document_id == extracted.document_id,
                    DocumentPage.owner_id == extracted.owner_id,
                )
            )
            db.flush()

            for page in extracted.pages:
                db.add(
                    DocumentPage(
                        document_id=extracted.document_id,
                        owner_id=extracted.owner_id,
                        page_number=page.page_number,
                        extraction_method=page.extraction_method,
                        extraction_confidence=page.extraction_confidence,
                        is_scanned=page.is_scanned,
                        text_char_count=len(page.raw_text),
                        raw_text=page.raw_text,
                        image_path=page.rendered_image_path,
                        metadata_json={
                            "tables_count": len(page.tables),
                            "visuals_count": len(page.visuals),
                            "warnings": page.warnings,
                        },
                    )
                )

            for idx, chunk in enumerate(chunk_records):
                db.add(
                    Chunk(
                        id=chunk.chunk_id,
                        document_id=extracted.document_id,
                        owner_id=extracted.owner_id,
                        parent_chunk_id=chunk.parent_chunk_id,
                        chunk_index=chunk.chunk_index,
                        chunk_type=chunk.chunk_type,
                        evidence_type=chunk.evidence_type,
                        page_start=chunk.page_start,
                        page_end=chunk.page_end,
                        heading_path=chunk.heading_path,
                        content=chunk.content,
                        token_count=chunk.token_count,
                        extraction_method=chunk.extraction_method,
                        extraction_confidence=chunk.extraction_confidence,
                        is_approximate=chunk.is_approximate,
                        bbox_json=chunk.bbox,
                        metadata_json=chunk.metadata,
                    )
                )
            db.flush()

            if embeddable_chunks and embedded_vectors:
                for chunk, vec in zip(embeddable_chunks, embedded_vectors):
                    db.add(
                        EmbeddingRecord(
                            chunk_id=chunk.chunk_id,
                            document_id=extracted.document_id,
                            owner_id=extracted.owner_id,
                            model_name=embedding_model,
                            dimension=embedding_dim,
                            embedding=vec,
                        )
                    )


MultimodalDocumentPipeline = MultimodalPDFPipeline
