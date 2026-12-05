"""PyMuPDF extractor for page rendering, text density, embedded images, and vector chart regions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from Core.config import Settings, get_settings


@dataclass(slots=True)
class PyMuPDFImageRegion:
    page_number: int
    region_index: int
    kind: str  # embedded_image | vector_chart_region | docling_picture
    png_bytes: bytes
    bbox: dict[str, float]
    surrounding_text: str


@dataclass(slots=True)
class PyMuPDFPageData:
    page_number: int
    text: str
    char_count: int
    rendered_png_bytes: bytes
    image_regions: list[PyMuPDFImageRegion] = field(default_factory=list)


class PyMuPDFExtractor:
    """Extracts raw text, rendered page PNGs, embedded images, and vector drawing regions."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def extract(
        self,
        pdf_path: Path,
        *,
        table_bboxes_by_page: dict[int, list[tuple[float, float, float, float]]] | None = None,
        docling_picture_bboxes_by_page: dict[int, list[tuple[float, float, float, float]]] | None = None,
    ) -> list[PyMuPDFPageData]:
        pages: list[PyMuPDFPageData] = []
        table_boxes = table_bboxes_by_page or {}
        pic_boxes = docling_picture_bboxes_by_page or {}

        doc = pymupdf.open(str(pdf_path))
        try:
            scale = self.settings.pdf_render_dpi / 72.0
            mat = pymupdf.Matrix(scale, scale)
            crop_scale = max(self.settings.pdf_render_dpi, 220) / 72.0
            crop_mat = pymupdf.Matrix(crop_scale, crop_scale)

            for idx, page in enumerate(doc):
                page_no = idx + 1
                raw_text = (page.get_text("text") or "").strip()
                pix = page.get_pixmap(matrix=mat, alpha=False)
                rendered_png = pix.tobytes("png")

                text_blocks = page.get_text("blocks") or []
                regions: list[PyMuPDFImageRegion] = []
                seen_rects: list[pymupdf.Rect] = []
                region_counter = 0

                # 1. Docling-identified Picture bboxes (cropped cleanly from rendered page)
                for l, t, r, b in pic_boxes.get(page_no, []):
                    rect = self._normalize_docling_rect(page.rect, (l, t, r, b))
                    if rect.width >= 40 and rect.height >= 40:
                        crop_png = self._crop_rect_png(page, rect, crop_mat)
                        if crop_png:
                            regions.append(
                                PyMuPDFImageRegion(
                                    page_number=page_no,
                                    region_index=region_counter,
                                    kind="docling_picture",
                                    png_bytes=crop_png,
                                    bbox=self._rect_dict(rect, page.rect),
                                    surrounding_text=self._nearby_text(text_blocks, rect),
                                )
                            )
                            seen_rects.append(rect)
                            region_counter += 1

                # 2. Embedded raster images via PyMuPDF
                for img_info in page.get_images(full=True):
                    xref = img_info[0]
                    rects = page.get_image_rects(xref) or [page.rect]
                    for rect in rects:
                        if rect.width < 40 or rect.height < 40:
                            continue
                        if self._overlaps_any(rect, seen_rects, threshold=0.6):
                            continue
                        crop_png = self._extract_xref_or_crop(doc, page, xref, rect, crop_mat)
                        if crop_png:
                            regions.append(
                                PyMuPDFImageRegion(
                                    page_number=page_no,
                                    region_index=region_counter,
                                    kind="embedded_image",
                                    png_bytes=crop_png,
                                    bbox=self._rect_dict(rect, page.rect),
                                    surrounding_text=self._nearby_text(text_blocks, rect),
                                )
                            )
                            seen_rects.append(rect)
                            region_counter += 1

                # 3. Vector chart/graph clusters (excluding table regions and already-captured visuals)
                t_rects = [
                    self._normalize_docling_rect(page.rect, tb)
                    for tb in table_boxes.get(page_no, [])
                ]
                try:
                    clusters = page.cluster_drawings(x_tolerance=12, y_tolerance=12)
                except Exception:
                    clusters = []

                for cluster_rect in clusters:
                    rect = pymupdf.Rect(cluster_rect)
                    if rect.width < 90 or rect.height < 70:
                        continue
                    # Ignore full-page decorative border rects
                    if rect.width > page.rect.width * 0.95 and rect.height > page.rect.height * 0.95:
                        continue
                    if self._overlaps_any(rect, t_rects, threshold=0.4):
                        continue
                    if self._overlaps_any(rect, seen_rects, threshold=0.5):
                        continue
                    # Pad slightly to capture axis labels / chart titles around drawing
                    padded = pymupdf.Rect(
                        max(0, rect.x0 - 24),
                        max(0, rect.y0 - 28),
                        min(page.rect.width, rect.x1 + 24),
                        min(page.rect.height, rect.y1 + 28),
                    )
                    crop_png = self._crop_rect_png(page, padded, crop_mat)
                    if crop_png:
                        regions.append(
                            PyMuPDFImageRegion(
                                page_number=page_no,
                                region_index=region_counter,
                                kind="vector_chart_region",
                                png_bytes=crop_png,
                                bbox=self._rect_dict(padded, page.rect),
                                surrounding_text=self._nearby_text(text_blocks, padded),
                            )
                        )
                        seen_rects.append(padded)
                        region_counter += 1

                pages.append(
                    PyMuPDFPageData(
                        page_number=page_no,
                        text=raw_text,
                        char_count=len(raw_text),
                        rendered_png_bytes=rendered_png,
                        image_regions=regions,
                    )
                )
        finally:
            doc.close()

        return pages

    @staticmethod
    def _extract_xref_or_crop(
        doc: pymupdf.Document,
        page: pymupdf.Page,
        xref: int,
        rect: pymupdf.Rect,
        mat: pymupdf.Matrix,
    ) -> bytes | None:
        try:
            extracted = doc.extract_image(xref)
            if extracted and extracted.get("image"):
                ext = str(extracted.get("ext", "")).lower()
                if ext == "png":
                    return bytes(extracted["image"])
        except Exception:
            pass
        return PyMuPDFExtractor._crop_rect_png(page, rect, mat)

    @staticmethod
    def _crop_rect_png(
        page: pymupdf.Page, rect: pymupdf.Rect, mat: pymupdf.Matrix
    ) -> bytes | None:
        clipped = rect & page.rect
        if clipped.is_empty or clipped.width < 10 or clipped.height < 10:
            return None
        eff_mat = mat
        est_w = clipped.width * mat.a
        est_h = clipped.height * mat.d
        max_dim = max(est_w, est_h)
        if max_dim > 2600:
            shrink = 2600.0 / max_dim
            eff_mat = pymupdf.Matrix(mat.a * shrink, mat.d * shrink)
        pix = page.get_pixmap(matrix=eff_mat, clip=clipped, alpha=False)
        return pix.tobytes("png")

    @staticmethod
    def _normalize_docling_rect(
        page_rect: pymupdf.Rect, bbox: tuple[float, float, float, float]
    ) -> pymupdf.Rect:
        l, t, r, b = bbox
        # Docling default TOPLEFT or BOTTOMLEFT check: ensure top <= bottom
        y0, y1 = (t, b) if t <= b else (page_rect.height - t, page_rect.height - b)
        x0, x1 = min(l, r), max(l, r)
        return pymupdf.Rect(x0, min(y0, y1), x1, max(y0, y1))

    @staticmethod
    def _overlaps_any(
        rect: pymupdf.Rect, others: list[pymupdf.Rect], *, threshold: float = 0.5
    ) -> bool:
        area = max(1.0, rect.get_area())
        for other in others:
            inter = rect & other
            if not inter.is_empty:
                inter_area = inter.get_area()
                other_area = max(1.0, other.get_area())
                if (inter_area / area) >= threshold or (inter_area / other_area) >= threshold:
                    return True
        return False

    @staticmethod
    def _rect_dict(rect: pymupdf.Rect, page_rect: pymupdf.Rect) -> dict[str, Any]:
        return {
            "x0": round(rect.x0, 2),
            "y0": round(rect.y0, 2),
            "x1": round(rect.x1, 2),
            "y1": round(rect.y1, 2),
            "page_width": round(page_rect.width, 2),
            "page_height": round(page_rect.height, 2),
            "coord_origin": "TOPLEFT",
        }

    @staticmethod
    def _nearby_text(text_blocks: list[Any], rect: pymupdf.Rect, margin: float = 70.0) -> str:
        expanded = pymupdf.Rect(
            rect.x0 - margin,
            rect.y0 - margin,
            rect.x1 + margin,
            rect.y1 + margin,
        )
        snippets: list[str] = []
        for blk in text_blocks:
            if len(blk) < 5:
                continue
            bx0, by0, bx1, by1, text = blk[0], blk[1], blk[2], blk[3], blk[4]
            b_rect = pymupdf.Rect(bx0, by0, bx1, by1)
            if not (b_rect & expanded).is_empty:
                cleaned = " ".join(str(text).split())
                if cleaned:
                    snippets.append(cleaned)
        return " | ".join(snippets)[:800]
