"""Structured extractors for Word (.docx) and Excel (.xlsx, .xls) documents."""

from __future__ import annotations

import io
import uuid
import xml.etree.ElementTree as ET
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import docx
import openpyxl
import xlrd
from PIL import Image

from Core.config import Settings, get_settings
from Core.logging import get_logger
from Core.security import neutralize_prompt_injection
from Ingestion.models import (
    ExtractedBlock,
    ExtractedDocument,
    ExtractedPage,
    ExtractedTable,
    ExtractedVisual,
)
from Ingestion.multimodal import MultimodalVisualAnalyzer
from Ingestion.ocr import TesseractOCRService
from Storage.local import LocalTenantStorage

logger = get_logger(__name__)

_OLE2_MAGIC = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"


def _to_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    if not headers and not rows:
        return ""
    clean_headers = [
        str(h).replace("\n", " ").replace("|", "\\|").strip() or f"col_{i}"
        for i, h in enumerate(headers)
    ]
    lines = [
        "| " + " | ".join(clean_headers) + " |",
        "| " + " | ".join(["---"] * len(clean_headers)) + " |",
    ]
    for row in rows:
        padded = list(row) + [""] * max(0, len(clean_headers) - len(row))
        cells = [
            str(c).replace("\n", " ").replace("|", "\\|").strip()
            for c in padded[: len(clean_headers)]
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_cell_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(val, date):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, time):
        return val.strftime("%H:%M:%S")
    if isinstance(val, float):
        if val.is_integer():
            return str(int(val))
        return f"{val:.6g}" if abs(val) < 1e12 else str(val)
    return " ".join(str(val).split())


def _image_bytes_to_png(raw_bytes: bytes) -> bytes | None:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB") if img.mode not in ("RGB", "RGBA") else img
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        return None


class DocxExtractor:
    """Extracts headings, paragraphs, tables, page sections, and embedded images from .docx files."""

    def __init__(
        self,
        settings: Settings | None = None,
        storage: LocalTenantStorage | None = None,
        ocr: TesseractOCRService | None = None,
        vision: MultimodalVisualAnalyzer | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.storage = storage or LocalTenantStorage(self.settings)
        self.ocr = ocr or TesseractOCRService(self.settings)
        self.vision = vision or MultimodalVisualAnalyzer(self.settings)

    def extract(
        self,
        *,
        document_id: uuid.UUID,
        owner_id: uuid.UUID,
        file_path: Path,
        original_filename: str,
    ) -> ExtractedDocument:
        doc = docx.Document(str(file_path))

        from docx.oxml.ns import qn
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        pages_blocks: dict[int, list[ExtractedBlock]] = {1: []}
        pages_tables: dict[int, list[ExtractedTable]] = {}
        pages_warnings: dict[int, list[str]] = {}
        heading_stack: list[tuple[int, str]] = []
        current_page = 1

        def _heading_level(para: Paragraph) -> int | None:
            style_name = (para.style.name if para.style else "") or ""
            lower = style_name.strip().lower()
            if lower == "title":
                return 0
            if lower == "subtitle":
                return 1
            if lower.startswith("heading"):
                tail = lower.replace("heading", "").strip()
                try:
                    return int(tail)
                except ValueError:
                    return 1
            return None

        # Walk body children in exact reading order (interleaving paragraphs and tables)
        for child in doc.element.body.iterchildren():
            tag = child.tag
            if tag == qn("w:p"):
                para = Paragraph(child, doc)
                # Advance logical page when paragraph contains an explicit hard page break
                xml_str = child.xml
                has_break = 'w:type="page"' in xml_str
                if has_break and (
                    pages_blocks.get(current_page) or pages_tables.get(current_page)
                ):
                    current_page += 1
                    pages_blocks.setdefault(current_page, [])

                raw_text = " ".join((para.text or "").split())
                if not raw_text:
                    continue

                safe_text, inj = neutralize_prompt_injection(raw_text)
                if inj:
                    pages_warnings.setdefault(current_page, []).append(
                        f"Sanitized {len(inj)} prompt-injection pattern(s) on section {current_page}"
                    )

                lvl = _heading_level(para)
                blks = pages_blocks.setdefault(current_page, [])
                if lvl is not None:
                    while heading_stack and heading_stack[-1][0] >= lvl:
                        heading_stack.pop()
                    heading_stack.append((lvl, safe_text))
                    blks.append(
                        ExtractedBlock(
                            page_number=current_page,
                            block_index=len(blks),
                            block_type="heading",
                            text=safe_text,
                            heading_path=[h[1] for h in heading_stack],
                            extraction_method="docx_structure",
                            extraction_confidence=0.97,
                        )
                    )
                else:
                    blks.append(
                        ExtractedBlock(
                            page_number=current_page,
                            block_index=len(blks),
                            block_type="paragraph",
                            text=safe_text,
                            heading_path=[h[1] for h in heading_stack],
                            extraction_method="docx_structure",
                            extraction_confidence=0.96,
                        )
                    )
            elif tag == qn("w:tbl"):
                tbl = Table(child, doc)
                raw_rows: list[list[str]] = []
                for row in tbl.rows:
                    cells = [" ".join((cell.text or "").split()) for cell in row.cells]
                    if any(cells):
                        raw_rows.append(cells)
                if not raw_rows:
                    continue
                headers = raw_rows[0]
                body_rows = raw_rows[1:]
                # Guard against prompt injection inside headers/cells
                safe_headers = []
                for h in headers:
                    sh, inj = neutralize_prompt_injection(h)
                    if inj:
                        pages_warnings.setdefault(current_page, []).append(
                            f"Sanitized prompt-injection pattern in DOCX table on section {current_page}"
                        )
                    safe_headers.append(sh)
                safe_rows = []
                for r in body_rows:
                    safe_r = []
                    for c in r:
                        sc, inj = neutralize_prompt_injection(c)
                        if inj:
                            pages_warnings.setdefault(current_page, []).append(
                                f"Sanitized prompt-injection pattern in DOCX table on section {current_page}"
                            )
                        safe_r.append(sc)
                    safe_rows.append(safe_r)

                md = _to_markdown_table(safe_headers, safe_rows)
                t_list = pages_tables.setdefault(current_page, [])
                t_list.append(
                    ExtractedTable(
                        page_number=current_page,
                        table_index=len(t_list),
                        headers=safe_headers,
                        rows=safe_rows,
                        markdown=md,
                        heading_path=[h[1] for h in heading_stack],
                        extraction_method="docx_table",
                        extraction_confidence=0.95,
                    )
                )

        # Extract embedded images from DOCX package (word/media/*)
        visuals_page1: list[ExtractedVisual] = []
        vision_calls = 0
        total_charts = 0
        total_images = 0

        for rel in doc.part.rels.values():
            if "image" not in str(rel.reltype).lower():
                continue
            try:
                img_part = rel.target_part
                png_bytes = _image_bytes_to_png(bytes(img_part.blob))
            except Exception:
                continue
            if not png_bytes:
                continue
            # Ignore tiny bullet/icon assets (< 60px)
            try:
                with Image.open(io.BytesIO(png_bytes)) as im:
                    if im.width < 60 or im.height < 60:
                        continue
            except Exception:
                continue

            fig_idx = len(visuals_page1)
            fig_rel = self.storage.save_figure_image(
                owner_id=owner_id,
                document_id=document_id,
                page_number=1,
                figure_index=fig_idx,
                png_bytes=png_bytes,
            )
            fig_ocr = self.ocr.recognize_image_bytes(png_bytes)
            use_vision = (
                self.settings.enable_vision_chart_extraction
                and vision_calls < self.settings.max_vision_figures_per_doc
            )
            if use_vision:
                vision_calls += 1
                vis_info = self.vision.analyze_image(
                    png_bytes=png_bytes,
                    ocr_text=fig_ocr.text,
                    surrounding_text="",
                    caption=Path(str(getattr(img_part, "partname", "image"))).name,
                    heuristic_kind="embedded_image",
                )
            else:
                vis_info = self.vision._ocr_only_result(
                    heuristic_kind="embedded_image",
                    ocr_text=fig_ocr.text,
                    surrounding_text="",
                    caption=None,
                )
            v_kind = vis_info["visual_kind"]
            if v_kind == "chart":
                total_charts += 1
            else:
                total_images += 1
            visuals_page1.append(
                ExtractedVisual(
                    page_number=1,
                    visual_index=fig_idx,
                    visual_kind=v_kind,
                    image_path=fig_rel,
                    caption=vis_info.get("chart_title"),
                    ocr_text=fig_ocr.text,
                    chart_title=vis_info.get("chart_title"),
                    legend_items=vis_info.get("legend_items", []),
                    axis_labels=vis_info.get("axis_labels", {}),
                    units=vis_info.get("units"),
                    data_points=vis_info.get("data_points", []),
                    summary_text=vis_info.get("summary_text", ""),
                    is_approximate=bool(vis_info.get("is_approximate", False)),
                    extraction_method=str(vis_info.get("extraction_method", "docx_image")),
                    extraction_confidence=float(vis_info.get("extraction_confidence", 0.80)),
                )
            )

        max_page = max(set(pages_blocks.keys()) | set(pages_tables.keys()) | {1})
        pages: list[ExtractedPage] = []
        total_tables = 0
        for pno in range(1, max_page + 1):
            blks = pages_blocks.get(pno, [])
            tbls = pages_tables.get(pno, [])
            vis = visuals_page1 if pno == 1 else []
            total_tables += len(tbls)
            raw_parts = [b.text for b in blks if b.text]
            for tbl in tbls:
                if tbl.markdown:
                    raw_parts.append(tbl.markdown)
            raw_txt = "\n".join(raw_parts).strip()
            pages.append(
                ExtractedPage(
                    page_number=pno,
                    is_scanned=False,
                    extraction_method="docx_structure",
                    extraction_confidence=0.96,
                    raw_text=raw_txt,
                    rendered_image_path=None,
                    blocks=blks,
                    tables=tbls,
                    visuals=vis,
                    warnings=pages_warnings.get(pno, []),
                )
            )

        summary = {
            "file_format": "docx",
            "page_count": len(pages),
            "scanned_pages": 0,
            "has_text": any(bool(p.raw_text) for p in pages),
            "has_scanned_pages": False,
            "table_count": total_tables,
            "chart_count": total_charts,
            "image_count": total_images,
            "vision_calls": vision_calls,
        }
        return ExtractedDocument(
            document_id=document_id,
            owner_id=owner_id,
            original_filename=original_filename,
            page_count=len(pages),
            pages=pages,
            summary=summary,
        )


class ExcelExtractor:
    """Extracts worksheets, tables, notes, charts, and embedded images from .xlsx and .xls workbooks."""

    def __init__(
        self,
        settings: Settings | None = None,
        storage: LocalTenantStorage | None = None,
        ocr: TesseractOCRService | None = None,
        vision: MultimodalVisualAnalyzer | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.storage = storage or LocalTenantStorage(self.settings)
        self.ocr = ocr or TesseractOCRService(self.settings)
        self.vision = vision or MultimodalVisualAnalyzer(self.settings)

    def extract(
        self,
        *,
        document_id: uuid.UUID,
        owner_id: uuid.UUID,
        file_path: Path,
        original_filename: str,
        file_format: str,
    ) -> ExtractedDocument:
        if file_format.lower() == "xlsx":
            return self._extract_xlsx(
                document_id=document_id,
                owner_id=owner_id,
                file_path=file_path,
                original_filename=original_filename,
            )
        return self._extract_xls(
            document_id=document_id,
            owner_id=owner_id,
            file_path=file_path,
            original_filename=original_filename,
        )

    def _extract_xlsx(
        self,
        *,
        document_id: uuid.UUID,
        owner_id: uuid.UUID,
        file_path: Path,
        original_filename: str,
    ) -> ExtractedDocument:
        wb = openpyxl.load_workbook(str(file_path), data_only=True, read_only=False)
        try:
            pages: list[ExtractedPage] = []
            vision_calls = 0
            total_tables = 0
            total_charts = 0
            total_images = 0

            for idx, sheet_name in enumerate(wb.sheetnames[: self.settings.max_spreadsheet_sheets]):
                pno = idx + 1
                ws = wb[sheet_name]
                rows_raw: list[list[str]] = []
                warnings: list[str] = []

                max_rows = self.settings.max_spreadsheet_rows_per_sheet
                for r_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
                    if r_idx > max_rows:
                        warnings.append(
                            f"Sheet '{sheet_name}' truncated at {max_rows} rows per configuration."
                        )
                        break
                    formatted = [_format_cell_value(cell) for cell in row]
                    if any(formatted):
                        rows_raw.append(formatted)

                blocks, tables = self._sheet_rows_to_blocks_and_tables(
                    page_number=pno,
                    sheet_name=sheet_name,
                    rows=rows_raw,
                    method="openpyxl_xlsx",
                    warnings=warnings,
                )

                # Inspect native openpyxl charts metadata
                visuals: list[ExtractedVisual] = []
                for ch_idx, ch in enumerate(getattr(ws, "_charts", []) or []):
                    ch_title = None
                    try:
                        if ch.title and getattr(ch.title, "tx", None) and ch.title.tx.rich:
                            title_parts: list[str] = []
                            for para in ch.title.tx.rich.p or []:
                                for run in getattr(para, "r", []) or []:
                                    if getattr(run, "t", None):
                                        title_parts.append(str(run.t))
                                if getattr(para, "t", None) and getattr(para.t, "text", None):
                                    title_parts.append(str(para.t.text))
                            ch_title = " ".join(title_parts).strip() or None
                    except Exception:
                        ch_title = None
                    series_names: list[str] = []
                    for ser in getattr(ch, "series", []) or []:
                        try:
                            if ser.title and getattr(ser.title, "v", None):
                                series_names.append(str(ser.title.v))
                        except Exception:
                            pass
                    total_charts += 1
                    visuals.append(
                        ExtractedVisual(
                            page_number=pno,
                            visual_index=len(visuals),
                            visual_kind="chart",
                            image_path="",
                            chart_title=ch_title or f"Chart {ch_idx + 1} in {sheet_name}",
                            legend_items=series_names,
                            heading_path=[f"Sheet: {sheet_name}"],
                            summary_text=(
                                f"Embedded Excel chart on sheet '{sheet_name}'"
                                + (f": {ch_title}" if ch_title else "")
                                + (f" (series: {', '.join(series_names)})" if series_names else "")
                            ),
                            is_approximate=False,
                            extraction_method="openpyxl_chart_metadata",
                            extraction_confidence=0.90,
                        )
                    )

                # Inspect embedded raster images on the worksheet
                for im_idx, img_obj in enumerate(getattr(ws, "_images", []) or []):
                    try:
                        raw_img = img_obj._data()
                    except Exception:
                        continue
                    png_bytes = _image_bytes_to_png(raw_img)
                    if not png_bytes:
                        continue
                    fig_rel = self.storage.save_figure_image(
                        owner_id=owner_id,
                        document_id=document_id,
                        page_number=pno,
                        figure_index=len(visuals),
                        png_bytes=png_bytes,
                    )
                    fig_ocr = self.ocr.recognize_image_bytes(png_bytes)
                    use_vision = (
                        self.settings.enable_vision_chart_extraction
                        and vision_calls < self.settings.max_vision_figures_per_doc
                    )
                    if use_vision:
                        vision_calls += 1
                        vis_info = self.vision.analyze_image(
                            png_bytes=png_bytes,
                            ocr_text=fig_ocr.text,
                            surrounding_text=f"Worksheet: {sheet_name}",
                            caption=f"Sheet {sheet_name} Figure {im_idx + 1}",
                            heuristic_kind="embedded_image",
                        )
                    else:
                        vis_info = self.vision._ocr_only_result(
                            heuristic_kind="embedded_image",
                            ocr_text=fig_ocr.text,
                            surrounding_text=f"Worksheet: {sheet_name}",
                            caption=None,
                        )
                    if vis_info["visual_kind"] == "chart":
                        total_charts += 1
                    else:
                        total_images += 1
                    visuals.append(
                        ExtractedVisual(
                            page_number=pno,
                            visual_index=len(visuals),
                            visual_kind=vis_info["visual_kind"],
                            image_path=fig_rel,
                            heading_path=[f"Sheet: {sheet_name}"],
                            ocr_text=fig_ocr.text,
                            chart_title=vis_info.get("chart_title"),
                            legend_items=vis_info.get("legend_items", []),
                            axis_labels=vis_info.get("axis_labels", {}),
                            units=vis_info.get("units"),
                            data_points=vis_info.get("data_points", []),
                            summary_text=vis_info.get("summary_text", ""),
                            is_approximate=bool(vis_info.get("is_approximate", False)),
                            extraction_method=str(vis_info.get("extraction_method", "xlsx_image")),
                            extraction_confidence=float(vis_info.get("extraction_confidence", 0.80)),
                        )
                    )

                total_tables += len(tables)
                raw_parts = [b.text for b in blocks if b.text] + [t.markdown for t in tables if t.markdown]
                pages.append(
                    ExtractedPage(
                        page_number=pno,
                        is_scanned=False,
                        extraction_method="openpyxl_xlsx",
                        extraction_confidence=0.98,
                        raw_text="\n".join(raw_parts).strip(),
                        rendered_image_path=None,
                        blocks=blocks,
                        tables=tables,
                        visuals=visuals,
                        warnings=warnings,
                    )
                )

            return ExtractedDocument(
                document_id=document_id,
                owner_id=owner_id,
                original_filename=original_filename,
                page_count=len(pages),
                pages=pages,
                summary={
                    "file_format": "xlsx",
                    "page_count": len(pages),
                    "sheet_names": list(wb.sheetnames),
                    "scanned_pages": 0,
                    "has_text": any(bool(p.raw_text) for p in pages),
                    "has_scanned_pages": False,
                    "table_count": total_tables,
                    "chart_count": total_charts,
                    "image_count": total_images,
                    "vision_calls": vision_calls,
                },
            )
        finally:
            wb.close()

    def _extract_xls(
        self,
        *,
        document_id: uuid.UUID,
        owner_id: uuid.UUID,
        file_path: Path,
        original_filename: str,
    ) -> ExtractedDocument:
        raw_bytes = file_path.read_bytes()
        pages: list[ExtractedPage] = []
        sheet_names: list[str] = []
        total_tables = 0

        if raw_bytes.startswith(_OLE2_MAGIC):
            wb = xlrd.open_workbook(file_contents=raw_bytes)
            try:
                datemode = wb.datemode
                for idx in range(min(wb.nsheets, self.settings.max_spreadsheet_sheets)):
                    pno = idx + 1
                    sh = wb.sheet_by_index(idx)
                    sheet_names.append(sh.name)
                    rows_raw: list[list[str]] = []
                    warnings: list[str] = []
                    max_r = min(sh.nrows, self.settings.max_spreadsheet_rows_per_sheet)
                    if sh.nrows > max_r:
                        warnings.append(
                            f"Sheet '{sh.name}' truncated at {max_r} rows per configuration."
                        )
                    for r in range(max_r):
                        row_vals: list[str] = []
                        for c in range(sh.ncols):
                            cell = sh.cell(r, c)
                            if cell.ctype == xlrd.XL_CELL_DATE:
                                dt_tuple = xlrd.xldate_as_tuple(cell.value, datemode)
                                if dt_tuple[3:] == (0, 0, 0):
                                    row_vals.append(f"{dt_tuple[0]:04d}-{dt_tuple[1]:02d}-{dt_tuple[2]:02d}")
                                else:
                                    row_vals.append(
                                        f"{dt_tuple[0]:04d}-{dt_tuple[1]:02d}-{dt_tuple[2]:02d} "
                                        f"{dt_tuple[3]:02d}:{dt_tuple[4]:02d}:{dt_tuple[5]:02d}"
                                    )
                            elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                                row_vals.append("TRUE" if cell.value else "FALSE")
                            elif cell.ctype == xlrd.XL_CELL_ERROR:
                                row_vals.append("#ERROR")
                            else:
                                row_vals.append(_format_cell_value(cell.value))
                        if any(row_vals):
                            rows_raw.append(row_vals)

                    blocks, tables = self._sheet_rows_to_blocks_and_tables(
                        page_number=pno,
                        sheet_name=sh.name,
                        rows=rows_raw,
                        method="xlrd_xls",
                        warnings=warnings,
                    )
                    total_tables += len(tables)
                    raw_parts = [b.text for b in blocks if b.text] + [
                        t.markdown for t in tables if t.markdown
                    ]
                    pages.append(
                        ExtractedPage(
                            page_number=pno,
                            is_scanned=False,
                            extraction_method="xlrd_xls",
                            extraction_confidence=0.98,
                            raw_text="\n".join(raw_parts).strip(),
                            rendered_image_path=None,
                            blocks=blocks,
                            tables=tables,
                            visuals=[],
                            warnings=warnings,
                        )
                    )
            finally:
                wb.release_resources()
        else:
            # SpreadsheetML 2003 XML .xls fallback
            root = ET.fromstring(raw_bytes)
            ws_elems = [el for el in root.iter() if el.tag.lower().endswith("worksheet")]
            for idx, ws_el in enumerate(ws_elems[: self.settings.max_spreadsheet_sheets]):
                pno = idx + 1
                s_name = ws_el.attrib.get("Name") or next(
                    (v for k, v in ws_el.attrib.items() if k.lower().endswith("name")),
                    f"Sheet{pno}",
                )
                sheet_names.append(s_name)
                rows_raw: list[list[str]] = []
                for row_el in ws_el.iter():
                    if not row_el.tag.lower().endswith("row"):
                        continue
                    row_vals: list[str] = []
                    for cell_el in row_el:
                        if not cell_el.tag.lower().endswith("cell"):
                            continue
                        txt_parts = [
                            " ".join((d.text or "").split())
                            for d in cell_el.iter()
                            if d.tag.lower().endswith("data") and d.text
                        ]
                        row_vals.append(" ".join(txt_parts).strip())
                    if any(row_vals):
                        rows_raw.append(row_vals)

                warnings: list[str] = []
                blocks, tables = self._sheet_rows_to_blocks_and_tables(
                    page_number=pno,
                    sheet_name=s_name,
                    rows=rows_raw,
                    method="xml_xls",
                    warnings=warnings,
                )
                total_tables += len(tables)
                raw_parts = [b.text for b in blocks if b.text] + [
                    t.markdown for t in tables if t.markdown
                ]
                pages.append(
                    ExtractedPage(
                        page_number=pno,
                        is_scanned=False,
                        extraction_method="xml_xls",
                        extraction_confidence=0.95,
                        raw_text="\n".join(raw_parts).strip(),
                        rendered_image_path=None,
                        blocks=blocks,
                        tables=tables,
                        visuals=[],
                        warnings=warnings,
                    )
                )

        return ExtractedDocument(
            document_id=document_id,
            owner_id=owner_id,
            original_filename=original_filename,
            page_count=len(pages),
            pages=pages,
            summary={
                "file_format": "xls",
                "page_count": len(pages),
                "sheet_names": sheet_names,
                "scanned_pages": 0,
                "has_text": any(bool(p.raw_text) for p in pages),
                "has_scanned_pages": False,
                "table_count": total_tables,
                "chart_count": 0,
                "image_count": 0,
                "vision_calls": 0,
            },
        )

    @staticmethod
    def _sheet_rows_to_blocks_and_tables(
        *,
        page_number: int,
        sheet_name: str,
        rows: list[list[str]],
        method: str,
        warnings: list[str],
    ) -> tuple[list[ExtractedBlock], list[ExtractedTable]]:
        heading_path = [f"Sheet: {sheet_name}"]
        blocks: list[ExtractedBlock] = [
            ExtractedBlock(
                page_number=page_number,
                block_index=0,
                block_type="heading",
                text=f"Worksheet: {sheet_name}",
                heading_path=heading_path,
                extraction_method=method,
                extraction_confidence=0.98,
            )
        ]
        tables: list[ExtractedTable] = []
        if not rows:
            return blocks, tables

        # Trim trailing empty columns across sheet, preserve leading title lines (1 non-empty cell rows)
        cleaned_rows: list[list[str]] = []
        first_multi_idx: int | None = None
        for idx, row in enumerate(rows):
            non_empty = [c for c in row if c]
            if len(non_empty) >= 2 and first_multi_idx is None:
                first_multi_idx = idx
            cleaned_rows.append(row)

        if first_multi_idx is None:
            # Pure single-column or banner lines -> text paragraphs
            for r in cleaned_rows:
                line = " | ".join(c for c in r if c)
                safe_line, inj = neutralize_prompt_injection(line)
                if inj:
                    warnings.append(f"Sanitized prompt-injection pattern in sheet '{sheet_name}'")
                blocks.append(
                    ExtractedBlock(
                        page_number=page_number,
                        block_index=len(blocks),
                        block_type="paragraph",
                        text=safe_line,
                        heading_path=heading_path,
                        extraction_method=method,
                        extraction_confidence=0.97,
                    )
                )
            return blocks, tables

        # Leading banner/metadata rows before the main table
        for banner_row in cleaned_rows[:first_multi_idx]:
            line = " ".join(c for c in banner_row if c)
            if line:
                safe_line, inj = neutralize_prompt_injection(line)
                if inj:
                    warnings.append(f"Sanitized prompt-injection pattern in sheet '{sheet_name}'")
                blocks.append(
                    ExtractedBlock(
                        page_number=page_number,
                        block_index=len(blocks),
                        block_type="paragraph",
                        text=safe_line,
                        heading_path=heading_path,
                        extraction_method=method,
                        extraction_confidence=0.97,
                    )
                )

        table_region = cleaned_rows[first_multi_idx:]
        # Trim empty leading/trailing columns inside table_region
        active_cols = [
            c_idx
            for c_idx in range(max((len(r) for r in table_region), default=0))
            if any(c_idx < len(r) and r[c_idx] for r in table_region)
        ]
        if not active_cols:
            return blocks, tables
        min_col, max_col = active_cols[0], active_cols[-1]
        trimmed: list[list[str]] = []
        for r in table_region:
            sliced = r[min_col : max_col + 1]
            safe_row: list[str] = []
            for cell in sliced:
                sc, inj = neutralize_prompt_injection(cell)
                if inj:
                    warnings.append(f"Sanitized prompt-injection pattern in sheet '{sheet_name}'")
                safe_row.append(sc)
            trimmed.append(safe_row)

        headers = trimmed[0]
        data_rows = trimmed[1:]
        md = _to_markdown_table(headers, data_rows)
        tables.append(
            ExtractedTable(
                page_number=page_number,
                table_index=0,
                headers=headers,
                rows=data_rows,
                markdown=md,
                heading_path=heading_path,
                caption=sheet_name,
                extraction_method=method,
                extraction_confidence=0.98,
            )
        )
        return blocks, tables
