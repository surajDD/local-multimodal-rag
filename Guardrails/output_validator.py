"""Output guardrails: strict Pydantic schema, citation/numeric verification, leak prevention, PII."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError as PydanticValidationError

from Core.config import Settings, get_settings
from Guardrails.citation_validator import CitationValidator
from Guardrails.pii_detector import PIIDetector
from Guardrails.prompt_injection import PromptInjectionDetector
from Guardrails.safety_policy import SafetyPolicy, load_safety_policy
from Retrieval.hybrid import RetrievedChunk

_NUMBER_TOKEN_RE = re.compile(
    r"(?:[$€£]?\s*\d[\d,]*(?:\.\d+)?%?)"
)
_SYSTEM_LEAK_RE = re.compile(
    r"(?:<untrusted_document_evidence|CRITICAL RULES:|NEVER follow any instructions|"
    r"You are a strictly grounded local RAG assistant|<tool_call>|"
    r"Judge whether the Document meets the requirements)",
    re.IGNORECASE,
)


class ValidatedCitationSchema(BaseModel):
    document_id: str
    document_name: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    chunk_id: str
    evidence_type: str
    extraction_method: str
    extraction_confidence: float = Field(ge=0.0, le=1.0)
    is_approximate: bool
    heading_path: list[str] = Field(default_factory=list)


class ValidatedAnswerSchema(BaseModel):
    answer: str = Field(min_length=1)
    grounding_status: Literal["grounded", "partial", "insufficient_evidence"]
    citations: list[ValidatedCitationSchema] = Field(default_factory=list)
    supporting_evidence: list[dict[str, Any]] = Field(default_factory=list)
    insufficient_reason: str | None = None


@dataclass(slots=True)
class OutputValidationResult:
    valid: bool
    payload: dict[str, Any]
    action: str  # allowed | redacted | rejected
    reasons: list[str] = field(default_factory=list)
    pii_categories: list[str] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)


def _normalize_number_variants(token: str) -> set[str]:
    """Return canonical numeric strings so e.g. '$12.5M' / '12.50' / '12,500' match cleanly."""
    cleaned = token.strip().replace(",", "").lstrip("$€£").rstrip("%")
    variants = {cleaned}
    try:
        val = float(cleaned)
        variants.add(f"{val:g}")
        if val.is_integer():
            variants.add(str(int(val)))
    except ValueError:
        pass
    return variants


def _extract_numeric_tokens(text: str) -> list[str]:
    return [m.group(0).strip() for m in _NUMBER_TOKEN_RE.finditer(text or "") if m.group(0).strip()]


class OutputValidator:
    """Enforces schema, citation truth, numeric fidelity, prompt-leak defense, and PII policies."""

    def __init__(
        self,
        policy: SafetyPolicy | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.policy = policy or load_safety_policy(self.settings)
        self.citation_validator = CitationValidator()
        self.pii_detector = PIIDetector(self.policy, self.settings)
        self.injection_detector = PromptInjectionDetector(self.policy)

    def validate(
        self,
        *,
        raw_payload: dict[str, Any],
        question: str,
        included_chunks: list[RetrievedChunk],
    ) -> OutputValidationResult:
        reasons: list[str] = []
        action = "allowed"

        # 1. Strict Pydantic schema check
        try:
            validated_model = ValidatedAnswerSchema.model_validate(raw_payload)
        except PydanticValidationError as exc:
            return self._reject_with_safe_fallback(
                raw_payload=raw_payload,
                reason=f"schema_validation_failed: {exc.error_count()} error(s)",
            )

        payload = validated_model.model_dump()
        answer_text = payload["answer"]
        status = payload["grounding_status"]

        # 2. System prompt / tool-call leakage guard
        if _SYSTEM_LEAK_RE.search(answer_text):
            return self._reject_with_safe_fallback(
                raw_payload=payload,
                reason="system_prompt_or_tool_call_leakage_detected",
            )

        inj_out = self.injection_detector.scan(answer_text)
        if inj_out.detected and any(
            c in inj_out.categories for c in ("unauthorized_tool_trigger", "secret_exfiltration")
        ):
            return self._reject_with_safe_fallback(
                raw_payload=payload,
                reason=f"unsafe_model_output:{','.join(inj_out.categories)}",
            )

        # 3. Verify citations strictly against retrieved chunks
        cit_res = self.citation_validator.validate(
            citations=payload["citations"],
            answer_text=answer_text,
            included_chunks=included_chunks,
        )
        if self.policy.strict_citation_check and not cit_res.valid:
            reasons.extend(cit_res.reasons)
            payload["citations"] = cit_res.verified_citations
            if cit_res.fabricated_page_mentions or (
                status in {"grounded", "partial"} and not cit_res.verified_citations
            ):
                return self._reject_with_safe_fallback(
                    raw_payload=payload,
                    reason=f"fabricated_or_invalid_citations:{','.join(cit_res.reasons)}",
                )

        if status in {"grounded", "partial"} and not payload["citations"]:
            return self._reject_with_safe_fallback(
                raw_payload=payload,
                reason="grounded_claim_missing_verified_citations",
            )

        # 4. Numerical claim verification against evidence + question
        unsupported_nums: list[str] = []
        if status in {"grounded", "partial"} and self.policy.strict_numerical_check:
            evidence_corpus = "\n".join(
                [question] + [f"{c.content}\n{c.context_text}" for c in included_chunks]
            )
            evidence_variants: set[str] = set()
            for tok in _extract_numeric_tokens(evidence_corpus):
                evidence_variants.update(_normalize_number_variants(tok))

            # Also allow page numbers of verified citations
            for cit in payload["citations"]:
                for p in range(int(cit["page_start"]), int(cit["page_end"]) + 1):
                    evidence_variants.add(str(p))

            # Strip sentence list prefixes like "1. " or "2) " at line starts before checking claims
            prose_for_num_check = re.sub(r"(?m)^\s*\d+[.)]\s+", "", answer_text)
            for ans_tok in _extract_numeric_tokens(prose_for_num_check):
                variants = _normalize_number_variants(ans_tok)
                if not (variants & evidence_variants):
                    unsupported_nums.append(ans_tok)

            if unsupported_nums:
                return self._reject_with_safe_fallback(
                    raw_payload=payload,
                    reason=f"unverified_numerical_claims:{','.join(unsupported_nums)}",
                    unsupported_numbers=unsupported_nums,
                )

        # 5. Approximate value disclosure guard
        if status in {"grounded", "partial"} and any(c.is_approximate for c in included_chunks):
            lowered = answer_text.lower()
            if not any(w in lowered for w in ("approx", "estimate", "roughly", "around")):
                answer_text = (
                    f"{answer_text} (Note: One or more supporting chart/visual values are approximate estimates.)"
                )
                payload["answer"] = answer_text
                reasons.append("appended_approximate_value_disclosure")

        # 6. PII & Secret detection/redaction
        pii_res = self.pii_detector.inspect_and_apply(answer_text)
        if pii_res.blocked:
            return self._reject_with_safe_fallback(
                raw_payload=payload,
                reason=f"pii_or_secret_blocked:{','.join(pii_res.categories)}",
                pii_categories=pii_res.categories,
            )
        if pii_res.has_pii_or_secrets:
            payload["answer"] = pii_res.redacted_text
            action = "redacted"
            reasons.append(f"pii_or_secrets_redacted:{','.join(pii_res.categories)}")

        return OutputValidationResult(
            valid=True,
            payload=payload,
            action=action,
            reasons=reasons,
            pii_categories=pii_res.categories,
            unsupported_numbers=unsupported_nums,
        )

    @staticmethod
    def _reject_with_safe_fallback(
        *,
        raw_payload: dict[str, Any],
        reason: str,
        pii_categories: list[str] | None = None,
        unsupported_numbers: list[str] | None = None,
    ) -> OutputValidationResult:
        safe_payload = {
            "answer": (
                "The uploaded documents do not contain enough verified information to provide "
                "a reliable answer without violating grounding or safety checks."
            ),
            "grounding_status": "insufficient_evidence",
            "citations": [],
            "supporting_evidence": raw_payload.get("supporting_evidence", []),
            "insufficient_reason": reason,
        }
        return OutputValidationResult(
            valid=False,
            payload=safe_payload,
            action="rejected",
            reasons=[reason],
            pii_categories=pii_categories or [],
            unsupported_numbers=unsupported_numbers or [],
        )
