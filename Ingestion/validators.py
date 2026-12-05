"""Multi-format upload and binary document validation (PDF, DOCX, XLSX, XLS)."""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import docx
import openpyxl
import pymupdf
import xlrd

from Core.config import Settings, get_settings
from Core.exceptions import PayloadTooLargeError, ValidationError
from Core.security import sanitize_filename

_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"
_ZIP_EMPTY_MAGIC = b"PK\x05\x06"
_OLE2_MAGIC = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"

_CANONICAL_MIMES: dict[str, str] = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "xls": "application/vnd.ms-excel",
}

_DECLARED_MIME_HINTS: dict[str, str] = {
    "application/pdf": "pdf",
    "application/x-pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "application/vnd.ms-excel": "xls",
    "application/msexcel": "xls",
    "application/x-msexcel": "xls",
    "application/x-excel": "xls",
}

_EXT_HINTS: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".xlsx": "xlsx",
    ".xls": "xls",
}


@dataclass(slots=True)
class ValidatedDocument:
    safe_filename: str
    file_format: str  # pdf | docx | xlsx | xls
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    page_count: int


ValidatedPDF = ValidatedDocument


def _detect_format(
    *,
    content: bytes,
    filename: str | None,
    declared_mime_type: str | None,
) -> str:
    ext = Path((filename or "").replace("\\", "/")).suffix.lower()
    ext_fmt = _EXT_HINTS.get(ext)
    mime = (declared_mime_type or "").split(";")[0].strip().lower()
    mime_fmt = _DECLARED_MIME_HINTS.get(mime)

    if mime and mime != "application/octet-stream" and mime_fmt is None:
        raise ValidationError(
            f"Unsupported MIME type '{mime}'; supported types are PDF, DOCX, XLSX, and XLS"
        )
    if ext and ext_fmt is None:
        raise ValidationError(
            f"Unsupported file extension '{ext}'; supported formats are .pdf, .docx, .xlsx, .xls"
        )

    # Sniff binary magic signature
    if _PDF_MAGIC in content[:1024]:
        detected = "pdf"
    elif content.startswith((_ZIP_MAGIC, _ZIP_EMPTY_MAGIC)):
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                names = set(zf.namelist())
        except Exception as exc:
            raise ValidationError("Corrupted or unreadable OOXML archive") from exc
        if "word/document.xml" in names:
            detected = "docx"
        elif "xl/workbook.xml" in names:
            detected = "xlsx"
        else:
            raise ValidationError(
                "Invalid OOXML archive; expected DOCX (word/document.xml) or XLSX (xl/workbook.xml)"
            )
    elif content.startswith(_OLE2_MAGIC):
        if ext_fmt in {"docx", "xlsx"}:
            raise ValidationError("Password-protected or encrypted Office documents are not supported")
        detected = "xls"
    else:
        # Legacy .xls can occasionally be saved as SpreadsheetML 2003 XML
        head_lower = content[:1024].lstrip().lower()
        if (ext_fmt == "xls" or mime_fmt == "xls") and (
            b"<workbook" in head_lower or b"schemas-microsoft-com:office:spreadsheet" in head_lower
        ):
            detected = "xls"
        else:
            raise ValidationError(
                "Invalid file signature; file must be a valid PDF, DOCX, XLSX, or XLS document"
            )

    if ext_fmt is not None and ext_fmt != detected:
        raise ValidationError(
            f"File extension '{ext}' does not match detected content format '{detected}'"
        )
    if mime_fmt is not None and mime_fmt != detected:
        # Note: some HTTP clients label .xlsx uploads as application/vnd.ms-excel or vice versa
        if not ({mime_fmt, detected} <= {"xls", "xlsx"}):
            raise ValidationError(
                f"Declared MIME type '{mime}' does not match detected format '{detected}'"
            )

    return detected


def validate_document_bytes(
    *,
    content: bytes,
    filename: str | None,
    declared_mime_type: str | None,
    settings: Settings | None = None,
    allowed_formats: Iterable[str] = ("pdf", "docx", "xlsx", "xls"),
) -> ValidatedDocument:
    """Validate uploaded PDF, DOCX, XLSX, or XLS bytes via size, signature, MIME, and parser."""
    cfg = settings or get_settings()

    if not content:
        raise ValidationError("Uploaded file is empty")

    size = len(content)
    if size > cfg.max_upload_size_bytes:
        raise PayloadTooLargeError(
            f"File exceeds maximum allowed size of {cfg.max_upload_size_bytes} bytes"
        )

    fmt = _detect_format(
        content=content,
        filename=filename,
        declared_mime_type=declared_mime_type,
    )
    allowed_set = {f.lower() for f in allowed_formats}
    if fmt not in allowed_set:
        raise ValidationError(f"Unsupported document format '{fmt}'")

    if fmt == "pdf":
        page_count = _validate_pdf_structure(content, cfg)
    elif fmt == "docx":
        page_count = _validate_docx_structure(content, cfg)
    elif fmt == "xlsx":
        page_count = _validate_xlsx_structure(content, cfg)
    else:
        page_count = _validate_xls_structure(content, cfg)

    digest = hashlib.sha256(content).hexdigest()
    ext = f".{fmt}"
    safe_name = sanitize_filename(
        filename or f"document{ext}",
        default_extension=ext,
    )

    return ValidatedDocument(
        safe_filename=safe_name,
        file_format=fmt,
        mime_type=_CANONICAL_MIMES[fmt],
        file_size_bytes=size,
        sha256_hash=digest,
        page_count=page_count,
    )


def validate_pdf_bytes(
    *,
    content: bytes,
    filename: str | None,
    declared_mime_type: str | None,
    settings: Settings | None = None,
) -> ValidatedDocument:
    """Validate PDF bytes strictly via size limit, magic bytes, MIME, and PyMuPDF parsing."""
    return validate_document_bytes(
        content=content,
        filename=filename,
        declared_mime_type=declared_mime_type,
        settings=settings,
        allowed_formats=("pdf",),
    )


def _validate_pdf_structure(content: bytes, cfg: Settings) -> int:
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise ValidationError("Corrupted or unreadable PDF file") from exc
    try:
        if doc.needs_pass:
            raise ValidationError("Password-protected PDFs are not supported")
        page_count = int(doc.page_count)
        if page_count <= 0:
            raise ValidationError("PDF contains zero pages")
        if page_count > cfg.max_pdf_pages:
            raise ValidationError(
                f"PDF has {page_count} pages, exceeding limit of {cfg.max_pdf_pages}"
            )
        return page_count
    finally:
        doc.close()


def _validate_docx_structure(content: bytes, cfg: Settings) -> int:
    try:
        doc = docx.Document(io.BytesIO(content))
    except Exception as exc:
        raise ValidationError("Corrupted, encrypted, or unreadable DOCX file") from exc

    # Estimate logical page count from explicit breaks or approximate content volume
    xml_bytes = doc.element.xml
    page_breaks = xml_bytes.count('w:type="page"') if isinstance(xml_bytes, str) else 0
    estimated = max(1, page_breaks + 1)
    if estimated > cfg.max_pdf_pages:
        raise ValidationError(
            f"DOCX has {estimated} page sections, exceeding limit of {cfg.max_pdf_pages}"
        )
    return estimated


def _validate_xlsx_structure(content: bytes, cfg: Settings) -> int:
    wb = None
    try:
        wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        sheet_count = len(wb.sheetnames)
        if sheet_count <= 0:
            raise ValidationError("XLSX workbook contains zero worksheets")
        if sheet_count > cfg.max_spreadsheet_sheets:
            raise ValidationError(
                f"XLSX workbook has {sheet_count} sheets, exceeding limit of {cfg.max_spreadsheet_sheets}"
            )
        return sheet_count
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError("Corrupted, encrypted, or unreadable XLSX file") from exc
    finally:
        if wb is not None:
            wb.close()


def _validate_xls_structure(content: bytes, cfg: Settings) -> int:
    if content.startswith(_OLE2_MAGIC):
        try:
            wb = xlrd.open_workbook(file_contents=content, on_demand=True)
            sheet_count = int(wb.nsheets)
            wb.release_resources()
        except Exception as exc:
            msg = str(exc).lower()
            if "encrypt" in msg or "password" in msg:
                raise ValidationError("Password-protected XLS files are not supported") from exc
            raise ValidationError("Corrupted or unreadable XLS file") from exc
        if sheet_count <= 0:
            raise ValidationError("XLS workbook contains zero worksheets")
        if sheet_count > cfg.max_spreadsheet_sheets:
            raise ValidationError(
                f"XLS workbook has {sheet_count} sheets, exceeding limit of {cfg.max_spreadsheet_sheets}"
            )
        return sheet_count

    # SpreadsheetML 2003 XML fallback
    try:
        import xml.etree.ElementTree as ET

        root = ET.fromstring(content)
        ws_count = sum(1 for elem in root.iter() if elem.tag.lower().endswith("worksheet"))
        if ws_count <= 0:
            raise ValidationError("XLS XML file contains zero worksheets")
        return ws_count
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError("Corrupted or unreadable XLS file") from exc
