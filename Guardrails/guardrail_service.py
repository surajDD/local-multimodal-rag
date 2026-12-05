"""Unified AI Guardrails facade integrating input, document, retrieval, evidence, output, cache, and audit logs."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import uuid
from typing import Any

from sqlalchemy.orm import Session

from Core.config import Settings, get_settings
from Guardrails.audit_logger import GuardrailAuditLogger
from Guardrails.document_security import DocumentSecurityGuard, DocumentSecurityReport
from Guardrails.evidence_validator import EvidenceValidationResult, EvidenceValidator
from Guardrails.input_validator import (
    InputValidator,
    PDFResourceCheckResult,
    QuestionGuardrailResult,
)
from Guardrails.output_validator import OutputValidationResult, OutputValidator
from Guardrails.retrieval_validator import (
    PostRetrievalValidationResult,
    PreRetrievalCheckResult,
    RetrievalValidator,
)
from Guardrails.safety_policy import SafetyPolicy, load_safety_policy
from Ingestion.models import ExtractedDocument
from Retrieval.hybrid import RetrievedChunk


class GuardrailService:
    """Executes multi-stage AI guardrails across ingestion, retrieval, generation, caching, and output."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.policy: SafetyPolicy = load_safety_policy(self.settings)
        self.audit = GuardrailAuditLogger(self.settings)
        self.input_validator = InputValidator(self.policy, self.settings)
        self.doc_security = DocumentSecurityGuard(self.policy)
        self.retrieval_validator = RetrievalValidator(self.policy)
        self.evidence_validator = EvidenceValidator(self.policy)
        self.output_validator = OutputValidator(self.policy, self.settings)

    def reload_policy(self) -> SafetyPolicy:
        """Reload daily policy overrides without restarting the process."""
        self.policy = load_safety_policy(self.settings)
        self.input_validator = InputValidator(self.policy, self.settings)
        self.doc_security = DocumentSecurityGuard(self.policy)
        self.retrieval_validator = RetrievalValidator(self.policy)
        self.evidence_validator = EvidenceValidator(self.policy)
        self.output_validator = OutputValidator(self.policy, self.settings)
        return self.policy

    # --- Stage A: Input & Upload Guardrails ---

    def validate_question(
        self,
        *,
        owner_id: uuid.UUID | str,
        question: str,
    ) -> QuestionGuardrailResult:
        res = self.input_validator.validate_question(question)
        if not res.allowed:
            self.audit.log_event(
                stage="input",
                action="blocked",
                rule_id="input_question_guardrail",
                severity=res.severity,
                policy_version=self.policy.policy_version,
                owner_id=owner_id,
                matched_patterns=res.matched_categories,
                details={"reason": res.block_reason},
            )
        return res

    def validate_pdf_upload_security(
        self,
        *,
        owner_id: uuid.UUID | str,
        document_id: uuid.UUID | str | None,
        content: bytes,
    ) -> PDFResourceCheckResult:
        try:
            res = self.input_validator.validate_pdf_resource_safety(content)
        except Exception as exc:
            self.audit.log_event(
                stage="input",
                action="blocked",
                rule_id="pdf_resource_or_signature_guardrail",
                severity="high",
                policy_version=self.policy.policy_version,
                owner_id=owner_id,
                document_id=document_id,
                matched_patterns=["pdf_upload_rejected"],
                details={"error": str(exc)},
            )
            raise
        if res.has_active_actions:
            self.audit.log_event(
                stage="ingestion",
                action="flagged",
                rule_id="pdf_active_action_detected",
                severity="high",
                policy_version=self.policy.policy_version,
                owner_id=owner_id,
                document_id=document_id,
                matched_patterns=["pdf_active_js_or_launch"],
                details={"warnings": res.warnings},
            )
        return res

    def validate_document_upload_security(
        self,
        *,
        owner_id: uuid.UUID | str,
        document_id: uuid.UUID | str | None,
        content: bytes,
        file_format: str,
    ) -> PDFResourceCheckResult:
        if file_format.lower().strip() == "pdf":
            return self.validate_pdf_upload_security(
                owner_id=owner_id, document_id=document_id, content=content
            )
        try:
            return self.input_validator.validate_document_resource_safety(
                content, file_format=file_format
            )
        except Exception as exc:
            self.audit.log_event(
                stage="input",
                action="blocked",
                rule_id="document_resource_or_security_guardrail",
                severity="high",
                policy_version=self.policy.policy_version,
                owner_id=owner_id,
                document_id=document_id,
                matched_patterns=[f"{file_format.lower()}_upload_rejected"],
                details={"error": str(exc)},
            )
            raise

    # --- Stage B: Document Security ---

    def inspect_and_sanitize_document(
        self, extracted: ExtractedDocument
    ) -> DocumentSecurityReport:
        report = self.doc_security.inspect_and_sanitize_document(extracted)
        if report.flagged:
            max_sev = "medium"
            for f in report.findings:
                if f.severity == "critical":
                    max_sev = "critical"
                    break
                if f.severity == "high":
                    max_sev = "high"
            self.audit.log_event(
                stage="ingestion",
                action="sanitized",
                rule_id="document_prompt_injection_guardrail",
                severity=max_sev,
                policy_version=self.policy.policy_version,
                owner_id=extracted.owner_id,
                document_id=extracted.document_id,
                matched_patterns=report.categories_summary,
                details={
                    "sanitized_items": report.total_sanitized_items,
                    "pages_flagged": sorted({f.page_number for f in report.findings}),
                },
            )
        return report

    # --- Stage C: Retrieval & Evidence Guardrails ---

    def validate_pre_retrieval(
        self,
        db: Session,
        *,
        owner_id: uuid.UUID,
        requested_document_ids: list[uuid.UUID] | None = None,
    ) -> PreRetrievalCheckResult:
        res = self.retrieval_validator.validate_pre_retrieval(
            db, owner_id=owner_id, requested_document_ids=requested_document_ids
        )
        if res.rejected_document_ids:
            self.audit.log_event(
                stage="retrieval",
                action="blocked",
                rule_id="cross_tenant_or_inactive_document_access",
                severity="critical",
                policy_version=self.policy.policy_version,
                owner_id=owner_id,
                matched_patterns=["unauthorized_document_id_filter"],
                details={"rejected_count": len(res.rejected_document_ids)},
            )
        return res

    def validate_retrieved_chunks(
        self,
        db: Session,
        *,
        owner_id: uuid.UUID,
        chunks: list[RetrievedChunk],
        authorized_document_ids: list[uuid.UUID] | None = None,
    ) -> PostRetrievalValidationResult:
        res = self.retrieval_validator.validate_retrieved_chunks(
            db,
            owner_id=owner_id,
            chunks=chunks,
            authorized_document_ids=authorized_document_ids,
        )
        if res.rejected_count > 0:
            self.audit.log_event(
                stage="retrieval",
                action="blocked",
                rule_id="post_retrieval_chunk_validation",
                severity="critical",
                policy_version=self.policy.policy_version,
                owner_id=owner_id,
                matched_patterns=res.rejection_reasons,
                details={"rejected_count": res.rejected_count},
            )
        return res

    def validate_post_rerank_evidence(
        self,
        *,
        owner_id: uuid.UUID,
        chunks: list[RetrievedChunk],
        grade_sufficient: bool,
        retry_count: int,
        min_relevance_threshold: float | None = None,
        rerank_enabled: bool = True,
    ) -> EvidenceValidationResult:
        res = self.evidence_validator.validate_post_rerank(
            chunks=chunks,
            grade_sufficient=grade_sufficient,
            retry_count=retry_count,
            min_relevance_threshold=min_relevance_threshold,
            rerank_enabled=rerank_enabled,
        )
        if not res.sufficient:
            self.audit.log_event(
                stage="evidence",
                action="flagged",
                rule_id="insufficient_evidence_gate",
                severity="low",
                policy_version=self.policy.policy_version,
                owner_id=owner_id,
                matched_patterns=res.reasons,
                details={"max_rerank": res.max_rerank_score, "max_hybrid": res.max_hybrid_score},
            )
        return res

    # --- Stage D & E: Output, Citation, Numeric & PII Guardrails ---

    def validate_output(
        self,
        *,
        owner_id: uuid.UUID,
        question: str,
        raw_payload: dict[str, Any],
        included_chunks: list[RetrievedChunk],
    ) -> OutputValidationResult:
        res = self.output_validator.validate(
            raw_payload=raw_payload,
            question=question,
            included_chunks=included_chunks,
        )
        if not res.valid or res.action in {"redacted", "rejected"}:
            self.audit.log_event(
                stage="output",
                action=res.action,
                rule_id="output_citation_numeric_pii_guardrail",
                severity="high" if res.action == "rejected" else "medium",
                policy_version=self.policy.policy_version,
                owner_id=owner_id,
                matched_patterns=res.reasons,
                details={
                    "pii_categories": res.pii_categories,
                    "unsupported_numbers": res.unsupported_numbers,
                },
            )
        return res

    # --- Cache Integrity & Anti-Poisoning ---

    def sign_cache_payload(
        self,
        *,
        owner_id: uuid.UUID,
        scope_hash: str,
        payload: dict[str, Any],
    ) -> str:
        """Compute HMAC-SHA256 signature binding cached response to owner_id + scope_hash."""
        clean = {k: v for k, v in payload.items() if k != "_guardrail_hmac"}
        canonical = json.dumps(
            {"owner_id": str(owner_id), "scope_hash": scope_hash, "payload": clean},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hmac.new(
            self.settings.jwt_secret_key.encode("utf-8"),
            canonical,
            hashlib.sha256,
        ).hexdigest()

    def verify_cached_payload(
        self,
        *,
        owner_id: uuid.UUID,
        scope_hash: str,
        payload: dict[str, Any],
    ) -> bool:
        """Verify HMAC signature and schema integrity of cached payload before serving."""
        sig = payload.get("_guardrail_hmac")
        if not isinstance(sig, str) or not sig:
            self.audit.log_event(
                stage="cache",
                action="rejected",
                rule_id="cache_missing_hmac_signature",
                severity="critical",
                policy_version=self.policy.policy_version,
                owner_id=owner_id,
                matched_patterns=["cache_poisoning_or_unsigned_entry"],
            )
            return False

        expected = self.sign_cache_payload(
            owner_id=owner_id, scope_hash=scope_hash, payload=payload
        )
        if not hmac.compare_digest(sig, expected):
            self.audit.log_event(
                stage="cache",
                action="rejected",
                rule_id="cache_hmac_mismatch",
                severity="critical",
                policy_version=self.policy.policy_version,
                owner_id=owner_id,
                matched_patterns=["cache_tampering_detected"],
            )
            return False
        return True


_guardrail_lock = threading.Lock()
_guardrail_singleton: GuardrailService | None = None


def get_guardrail_service() -> GuardrailService:
    global _guardrail_singleton
    with _guardrail_lock:
        if _guardrail_singleton is None:
            _guardrail_singleton = GuardrailService()
        return _guardrail_singleton


def reset_guardrail_service() -> None:
    global _guardrail_singleton
    with _guardrail_lock:
        _guardrail_singleton = None
