"""Docling-based structured PDF extractor preserving headings, reading order, tables, and figure coordinates."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from Core.config import Settings, get_settings
from Core.logging import get_logger
from Core.memory import apply_low_memory_torch_limits, release_process_memory
from Ingestion.models import ExtractedBlock, ExtractedTable

logger = get_logger(__name__)


@dataclass(slots=True)
class DoclingExtractionResult:
    blocks_by_page: dict[int, list[ExtractedBlock]] = field(default_factory=dict)
    tables_by_page: dict[int, list[ExtractedTable]] = field(default_factory=dict)
    picture_bboxes_by_page: dict[int, list[tuple[float, float, float, float]]] = field(
        default_factory=dict
    )
    picture_captions_by_page: dict[int, list[str | None]] = field(default_factory=dict)
    heading_by_page: dict[int, list[str]] = field(default_factory=dict)
    succeeded: bool = True
    warnings: list[str] = field(default_factory=list)


class DoclingExtractor:
    """Extracts document layout, heading hierarchy, reading order, tables, and picture boxes."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def extract(self, pdf_path: Path) -> DoclingExtractionResult:
        result = DoclingExtractionResult()
        if not self.settings.docling_enabled:
            result.succeeded = False
            result.warnings.append(
                "Docling disabled (DOCLING_ENABLED=false); using PyMuPDF/OCR extraction."
            )
            return result

        apply_low_memory_torch_limits(self.settings.effective_memory_profile)
        converter = None
        conv_res = None
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling_core.types.doc import PictureItem, SectionHeaderItem, TableItem, TextItem

            pipeline_opts = PdfPipelineOptions()
            pipeline_opts.do_ocr = False
            pipeline_opts.do_table_structure = True
            if self.settings.effective_memory_profile == "low_8gb":
                pipeline_opts.layout_batch_size = 1
                pipeline_opts.table_batch_size = 1
                if getattr(pipeline_opts, "accelerator_options", None) is not None:
                    pipeline_opts.accelerator_options.num_threads = 2

            converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)
                }
            )
            conv_res = converter.convert(str(pdf_path))
            doc = conv_res.document

            heading_stack: list[tuple[int, str]] = []
            block_counter_by_page: dict[int, int] = {}
            table_counter_by_page: dict[int, int] = {}

            for item, tree_level in doc.iterate_items():
                page_no, bbox_dict, raw_tuple = self._extract_prov(item)
                if page_no is None:
                    page_no = 1

                if isinstance(item, SectionHeaderItem):
                    level = getattr(item, "level", None) or max(1, int(tree_level or 1))
                    heading_text = " ".join(str(item.text or "").split())
                    if heading_text:
                        while heading_stack and heading_stack[-1][0] >= level:
                            heading_stack.pop()
                        heading_stack.append((level, heading_text))
                        current_path = [h[1] for h in heading_stack]
                        result.heading_by_page[page_no] = current_path
                        idx = block_counter_by_page.get(page_no, 0)
                        block_counter_by_page[page_no] = idx + 1
                        result.blocks_by_page.setdefault(page_no, []).append(
                            ExtractedBlock(
                                page_number=page_no,
                                block_index=idx,
                                block_type="heading",
                                text=heading_text,
                                heading_path=list(current_path),
                                extraction_method="docling_structure",
                                extraction_confidence=0.96,
                                bbox=bbox_dict,
                            )
                        )
                    continue

                current_path = [h[1] for h in heading_stack]
                if current_path and page_no not in result.heading_by_page:
                    result.heading_by_page[page_no] = list(current_path)

                if isinstance(item, TableItem):
                    t_idx = table_counter_by_page.get(page_no, 0)
                    table_counter_by_page[page_no] = t_idx + 1
                    extracted_table = self._parse_table_item(
                        item=item,
                        doc=doc,
                        page_no=page_no,
                        table_index=t_idx,
                        heading_path=list(current_path),
                        bbox_dict=bbox_dict,
                    )
                    if extracted_table is not None:
                        result.tables_by_page.setdefault(page_no, []).append(extracted_table)
                    continue

                if isinstance(item, PictureItem):
                    if raw_tuple is not None:
                        result.picture_bboxes_by_page.setdefault(page_no, []).append(raw_tuple)
                        caption = self._safe_caption(item, doc)
                        result.picture_captions_by_page.setdefault(page_no, []).append(caption)
                    continue

                if isinstance(item, TextItem):
                    text_val = " ".join(str(getattr(item, "text", "") or "").split())
                    if not text_val:
                        continue
                    label_str = str(getattr(item, "label", "text")).lower()
                    b_type = "list_item" if "list" in label_str else (
                        "caption" if "caption" in label_str else "paragraph"
                    )
                    # Note: some PDF headings like "1. Overview" may be classified as list_item by layout
                    idx = block_counter_by_page.get(page_no, 0)
                    block_counter_by_page[page_no] = idx + 1
                    result.blocks_by_page.setdefault(page_no, []).append(
                        ExtractedBlock(
                            page_number=page_no,
                            block_index=idx,
                            block_type=b_type,
                            text=text_val,
                            heading_path=list(current_path),
                            extraction_method="docling_structure",
                            extraction_confidence=0.95,
                            bbox=bbox_dict,
                        )
                    )

        except Exception as exc:
            logger.warning("docling_extraction_fallback", pdf=str(pdf_path), error=str(exc))
            result.succeeded = False
            result.warnings.append(f"Docling failed ({exc}); using PyMuPDF/OCR fallback.")
        finally:
            del conv_res
            del converter
            release_process_memory()

        return result

    @staticmethod
    def _extract_prov(item: Any) -> tuple[int | None, dict[str, Any] | None, tuple[float, float, float, float] | None]:
        prov_list = getattr(item, "prov", None) or []
        if not prov_list:
            return None, None, None
        first = prov_list[0]
        page_no = int(getattr(first, "page_no", 1) or 1)
        bbox = getattr(first, "bbox", None)
        if bbox is None:
            return page_no, None, None
        l = float(getattr(bbox, "l", 0.0))
        t = float(getattr(bbox, "t", 0.0))
        r = float(getattr(bbox, "r", 0.0))
        b = float(getattr(bbox, "b", 0.0))
        origin = str(getattr(bbox, "coord_origin", "BOTTOMLEFT"))
        return (
            page_no,
            {"l": round(l, 2), "t": round(t, 2), "r": round(r, 2), "b": round(b, 2), "coord_origin": origin},
            (l, t, r, b),
        )

    @staticmethod
    def _safe_caption(item: Any, doc: Any) -> str | None:
        try:
            cap = item.caption_text(doc=doc)
            cleaned = " ".join(str(cap or "").split())
            return cleaned or None
        except Exception:
            return None

    def _parse_table_item(
        self,
        *,
        item: Any,
        doc: Any,
        page_no: int,
        table_index: int,
        heading_path: list[str],
        bbox_dict: dict[str, Any] | None,
    ) -> ExtractedTable | None:
        caption = self._safe_caption(item, doc)
        headers: list[str] = []
        rows: list[list[str]] = []
        markdown = ""

        try:
            df = item.export_to_dataframe(doc=doc)
            headers = [str(c) for c in df.columns.tolist()]
            rows = [[str(cell) for cell in row] for row in df.values.tolist()]
            markdown = self._to_markdown(headers, rows)
        except Exception:
            try:
                markdown = str(item.export_to_markdown(doc=doc) or "").strip()
            except Exception:
                markdown = ""

        if not headers and not rows and not markdown:
            return None

        return ExtractedTable(
            page_number=page_no,
            table_index=table_index,
            headers=headers,
            rows=rows,
            markdown=markdown,
            heading_path=heading_path,
            caption=caption,
            extraction_method="docling_table",
            extraction_confidence=0.92,
            bbox=bbox_dict,
        )

    @staticmethod
    def _to_markdown(headers: list[str], rows: list[list[str]]) -> str:
        if not headers and not rows:
            return ""
        clean_headers = [h.replace("|", "\\|").strip() or f"col_{i}" for i, h in enumerate(headers)]
        lines = [
            "| " + " | ".join(clean_headers) + " |",
            "| " + " | ".join(["---"] * len(clean_headers)) + " |",
        ]
        for row in rows:
            padded = list(row) + [""] * max(0, len(clean_headers) - len(row))
            cells = [str(c).replace("\n", " ").replace("|", "\\|").strip() for c in padded[: len(clean_headers)]]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)
