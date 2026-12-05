"""Tenant-isolated local file storage with path-traversal protection."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from Core.config import Settings, get_settings
from Core.exceptions import ValidationError


class LocalTenantStorage:
    """Stores document PDFs, rendered page PNGs, and figure crops safely per tenant."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.root = self.settings.storage_root_resolved
        self.root.mkdir(parents=True, exist_ok=True)

    def _safe_join(self, *parts: str) -> Path:
        candidate = (self.root.joinpath(*parts)).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValidationError("Invalid storage path traversal attempt blocked")
        return candidate

    def document_dir(self, owner_id: uuid.UUID | str, document_id: uuid.UUID | str) -> Path:
        path = self._safe_join("tenants", str(owner_id), "documents", str(document_id))
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_uploaded_document(
        self,
        *,
        owner_id: uuid.UUID | str,
        document_id: uuid.UUID | str,
        content: bytes,
        extension: str = ".pdf",
    ) -> str:
        """Persist raw document bytes under tenant/doc directory and return relative storage path."""
        ext = extension.lower().strip()
        if not ext.startswith("."):
            ext = f".{ext}"
        if ext not in {".pdf", ".docx", ".xlsx", ".xls"}:
            raise ValidationError(f"Unsupported stored document extension '{ext}'")
        doc_dir = self.document_dir(owner_id, document_id)
        target = self._safe_join(
            "tenants", str(owner_id), "documents", str(document_id), f"original{ext}"
        )
        doc_dir.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target.relative_to(self.root).as_posix()

    def save_uploaded_pdf(
        self,
        *,
        owner_id: uuid.UUID | str,
        document_id: uuid.UUID | str,
        content: bytes,
    ) -> str:
        """Persist raw PDF bytes under tenant/doc directory and return relative storage path."""
        return self.save_uploaded_document(
            owner_id=owner_id,
            document_id=document_id,
            content=content,
            extension=".pdf",
        )

    def save_page_image(
        self,
        *,
        owner_id: uuid.UUID | str,
        document_id: uuid.UUID | str,
        page_number: int,
        png_bytes: bytes,
    ) -> str:
        pages_dir = self._safe_join(
            "tenants", str(owner_id), "documents", str(document_id), "pages"
        )
        pages_dir.mkdir(parents=True, exist_ok=True)
        target = self._safe_join(
            "tenants",
            str(owner_id),
            "documents",
            str(document_id),
            "pages",
            f"page_{page_number:04d}.png",
        )
        target.write_bytes(png_bytes)
        return target.relative_to(self.root).as_posix()

    def save_figure_image(
        self,
        *,
        owner_id: uuid.UUID | str,
        document_id: uuid.UUID | str,
        page_number: int,
        figure_index: int,
        png_bytes: bytes,
    ) -> str:
        fig_dir = self._safe_join(
            "tenants", str(owner_id), "documents", str(document_id), "figures"
        )
        fig_dir.mkdir(parents=True, exist_ok=True)
        target = self._safe_join(
            "tenants",
            str(owner_id),
            "documents",
            str(document_id),
            "figures",
            f"p{page_number:04d}_fig{figure_index:03d}.png",
        )
        target.write_bytes(png_bytes)
        return target.relative_to(self.root).as_posix()

    def resolve_relative_path(self, relative_path: str) -> Path:
        normalized = relative_path.replace("\\", "/")
        return self._safe_join(*Path(normalized).parts)

    def delete_document_files(
        self, owner_id: uuid.UUID | str, document_id: uuid.UUID | str
    ) -> bool:
        doc_dir = self._safe_join("tenants", str(owner_id), "documents", str(document_id))
        if doc_dir.exists() and doc_dir.is_dir():
            shutil.rmtree(doc_dir)
            return True
        return False
