"""Configurable AI guardrail safety policy with daily hot-reloadable overrides."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from Core.config import Settings, get_settings
from Core.logging import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class SafetyPolicy:
    """Centralized safety thresholds, resource bounds, and daily policy rules."""

    policy_version: str = "2026-12-01.1"
    enabled: bool = True
    max_question_length: int = 2000
    min_question_length: int = 2
    max_retrieved_chunks: int = 12
    max_context_tokens: int = 3000
    max_response_tokens: int = 1024
    min_relevance_threshold: float = 0.25
    min_extraction_confidence: float = 0.20
    max_corrective_retries: int = 1
    max_upload_size_bytes: int = 52_428_800
    max_pdf_pages: int = 200
    max_pdf_xref_objects: int = 50_000
    max_uncompressed_text_bytes: int = 20_000_000
    block_direct_injection: bool = True
    pii_enabled: bool = True
    pii_policy: str = "redact"  # redact | flag | block
    strict_citation_check: bool = True
    strict_numerical_check: bool = True
    extra_blocked_query_phrases: list[str] = field(default_factory=list)
    extra_injection_regexes: list[str] = field(default_factory=list)
    extra_tool_hijack_regexes: list[str] = field(default_factory=list)
    extra_secret_leak_terms: list[str] = field(default_factory=list)


def load_safety_policy(settings: Settings | None = None) -> SafetyPolicy:
    """Build SafetyPolicy from Settings merged with daily JSON policy overrides."""
    cfg = settings or get_settings()
    policy = SafetyPolicy(
        enabled=cfg.guardrail_enabled,
        max_question_length=cfg.guardrail_max_question_length,
        min_question_length=cfg.guardrail_min_question_length,
        max_retrieved_chunks=cfg.retrieval_top_k,
        max_context_tokens=cfg.context_max_tokens,
        max_response_tokens=cfg.ollama_max_tokens,
        min_relevance_threshold=cfg.min_evidence_score,
        max_corrective_retries=min(1, max(0, cfg.corrective_max_retries)),
        max_upload_size_bytes=cfg.max_upload_size_bytes,
        max_pdf_pages=cfg.max_pdf_pages,
        max_pdf_xref_objects=cfg.guardrail_max_pdf_xref_objects,
        max_uncompressed_text_bytes=cfg.guardrail_max_uncompressed_text_bytes,
        block_direct_injection=cfg.guardrail_block_direct_injection,
        pii_enabled=cfg.guardrail_pii_enabled,
        pii_policy=cfg.guardrail_pii_policy.strip().lower(),
        strict_citation_check=cfg.guardrail_strict_citation_check,
        strict_numerical_check=cfg.guardrail_strict_numerical_check,
    )

    override_path = Path(cfg.guardrail_policy_file)
    if override_path.exists() and override_path.is_file():
        try:
            raw = json.loads(override_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if raw.get("policy_version"):
                    policy.policy_version = str(raw["policy_version"])
                policy.extra_blocked_query_phrases = [
                    str(x) for x in raw.get("extra_blocked_query_phrases", []) if str(x).strip()
                ]
                policy.extra_injection_regexes = [
                    str(x) for x in raw.get("extra_injection_regexes", []) if str(x).strip()
                ]
                policy.extra_tool_hijack_regexes = [
                    str(x) for x in raw.get("extra_tool_hijack_regexes", []) if str(x).strip()
                ]
                policy.extra_secret_leak_terms = [
                    str(x) for x in raw.get("extra_secret_leak_terms", []) if str(x).strip()
                ]
        except Exception as exc:
            logger.warning("guardrail_policy_override_load_failed", path=str(override_path), error=str(exc))

    return policy
