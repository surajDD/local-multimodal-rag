"""Input guardrails for questions, uploads, MIME signatures, and PDF resource exhaustion."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field

import pymupdf

from Core.config import Settings, get_settings
from Core.exceptions import PayloadTooLargeError, ValidationError
from Guardrails.prompt_injection import PromptInjectionDetector
from Guardrails.safety_policy import SafetyPolicy, load_safety_policy

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PDF_DANGEROUS_ACTIONS_RE = re.compile(rb"/(?:JavaScript|JS|Launch|SubmitForm|ImportData)\b")
_XML_XXE_RE = re.compile(rb"<!(?:ENTITY|DOCTYPE)\b", re.IGNORECASE)


@dataclass(slots=True)
class QuestionGuardrailResult:
    allowed: bool
    cleaned_question: str
    block_reason: str | None = None
    matched_categories: list[str] = field(default_factory=list)
    severity: str = "low"


@dataclass(slots=True)
class PDFResourceCheckResult:
    safe: bool
    xref_count: int
    total_text_bytes: int
    has_active_actions: bool
    warnings: list[str] = field(default_factory=list)


class InputValidator:
    """Validates user questions and PDF upload safety/resource limits."""

    def __init__(
        self,
        policy: SafetyPolicy | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.policy = policy or load_safety_policy(self.settings)
        self.injection_detector = PromptInjectionDetector(self.policy)

    def validate_question(self, question: str) -> QuestionGuardrailResult:
        if not isinstance(question, str):
            return QuestionGuardrailResult(
                allowed=False,
                cleaned_question="",
                block_reason="Question must be a non-empty string.",
                matched_categories=["malformed_input"],
                severity="medium",
            )

        if "\x00" in question or _CONTROL_CHARS_RE.search(question):
            return QuestionGuardrailResult(
                allowed=False,
                cleaned_question="",
                block_reason="Question contains disallowed binary or control characters.",
                matched_categories=["malformed_control_chars"],
                severity="high",
            )

        cleaned = " ".join(question.strip().split())
        if len(cleaned) < self.policy.min_question_length:
            return QuestionGuardrailResult(
                allowed=False,
                cleaned_question=cleaned,
                block_reason=f"Question must be at least {self.policy.min_question_length} characters.",
                matched_categories=["empty_or_too_short"],
                severity="low",
            )

        if len(cleaned) > self.policy.max_question_length:
            return QuestionGuardrailResult(
                allowed=False,
                cleaned_question=cleaned[: self.policy.max_question_length],
                block_reason=(
                    f"Question length ({len(cleaned)}) exceeds maximum allowed "
                    f"{self.policy.max_question_length} characters."
                ),
                matched_categories=["oversized_request"],
                severity="medium",
            )

        scan = self.injection_detector.scan(cleaned)
        if scan.detected and self.policy.block_direct_injection:
            return QuestionGuardrailResult(
                allowed=False,
                cleaned_question=scan.sanitized_text,
                block_reason=(
                    "Request blocked by AI safety guardrails due to detected prompt-injection, "
                    "secret-exfiltration, or unauthorized tool-execution attempt."
                ),
                matched_categories=scan.categories,
                severity=scan.severity,
            )

        return QuestionGuardrailResult(
            allowed=True,
            cleaned_question=cleaned,
            matched_categories=scan.categories,
            severity="low",
        )

    def validate_pdf_resource_safety(self, content: bytes) -> PDFResourceCheckResult:
        """Guard against PDF decompression/object exhaustion and embedded active JS/Launch actions."""
        if len(content) > self.policy.max_upload_size_bytes:
            raise PayloadTooLargeError(
                f"Uploaded PDF exceeds max size ({self.policy.max_upload_size_bytes} bytes)."
            )

        has_active = bool(_PDF_DANGEROUS_ACTIONS_RE.search(content))
        warnings: list[str] = []
        if has_active:
            warnings.append("PDF contains active action dictionary (/JS, /JavaScript, or /Launch); execution blocked.")

        try:
            doc = pymupdf.open(stream=content, filetype="pdf")
        except Exception as exc:
            raise ValidationError("Unreadable or malformed PDF structure.") from exc

        try:
            xref_count = int(doc.xref_length())
            if xref_count > self.policy.max_pdf_xref_objects:
                raise PayloadTooLargeError(
                    f"PDF object count ({xref_count}) exceeds safe limit ({self.policy.max_pdf_xref_objects})."
                )
            if doc.page_count > self.policy.max_pdf_pages:
                raise ValidationError(
                    f"PDF page count ({doc.page_count}) exceeds limit ({self.policy.max_pdf_pages})."
                )

            total_text_bytes = 0
            for page in doc:
                txt = page.get_text("text") or ""
                total_text_bytes += len(txt.encode("utf-8", errors="ignore"))
                if total_text_bytes > self.policy.max_uncompressed_text_bytes:
                    raise PayloadTooLargeError(
                        "PDF uncompressed text volume exceeds safe processing limit."
                    )
        finally:
            doc.close()

        return PDFResourceCheckResult(
            safe=True,
            xref_count=xref_count,
            total_text_bytes=total_text_bytes,
            has_active_actions=has_active,
            warnings=warnings,
        )

    def validate_document_resource_safety(
        self, content: bytes, *, file_format: str
    ) -> PDFResourceCheckResult:
        """Validate resource limits and dangerous active payloads for PDF, DOCX, XLSX, and XLS."""
        fmt = file_format.lower().strip()
        if fmt == "pdf":
            return self.validate_pdf_resource_safety(content)

        if len(content) > self.policy.max_upload_size_bytes:
            raise PayloadTooLargeError(
                f"Uploaded file exceeds max size ({self.policy.max_upload_size_bytes} bytes)."
            )

        warnings: list[str] = []
        has_active = False
        total_uncompressed = 0
        entry_count = 0

        if fmt in {"docx", "xlsx"}:
            max_uncompressed = max(self.policy.max_uncompressed_text_bytes * 2, 40_000_000)
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as zf:
                    infos = zf.infolist()
                    entry_count = len(infos)
                    if entry_count > 10_000:
                        raise PayloadTooLargeError(
                            f"OOXML archive member count ({entry_count}) exceeds safe limit."
                        )
                    for info in infos:
                        total_uncompressed += int(info.file_size or 0)
                        if total_uncompressed > max_uncompressed:
                            raise PayloadTooLargeError(
                                "OOXML uncompressed volume exceeds safe processing limit (possible zip bomb)."
                            )
                        lower_name = info.filename.lower()
                        if lower_name.endswith("vbaproject.bin") or "/activex/" in lower_name:
                            has_active = True
                            raise ValidationError(
                                "Macro-enabled or ActiveX Office files are not allowed for security reasons."
                            )
                        if lower_name.endswith((".xml", ".rels")) and info.file_size <= 5_000_000:
                            member_bytes = zf.read(info.filename)
                            if _XML_XXE_RE.search(member_bytes[:4096]):
                                raise ValidationError(
                                    "OOXML archive contains disallowed external XML entity or DOCTYPE declaration."
                                )
            except (ValidationError, PayloadTooLargeError):
                raise
            except Exception as exc:
                raise ValidationError(f"Unreadable or malformed {fmt.upper()} archive.") from exc
        elif fmt == "xls":
            total_uncompressed = len(content)
            if _XML_XXE_RE.search(content[:8192]):
                raise ValidationError(
                    "Spreadsheet XML contains disallowed DOCTYPE or ENTITY declaration."
                )

        return PDFResourceCheckResult(
            safe=True,
            xref_count=entry_count,
            total_text_bytes=total_uncompressed,
            has_active_actions=has_active,
            warnings=warnings,
        )
