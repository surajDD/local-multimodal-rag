"""Citation guardrails verifying every citation and page reference against retrieved chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from Retrieval.hybrid import RetrievedChunk

_INLINE_PAGE_RE = re.compile(r"\b(?:page|pages|pg\.?|p\.)\s*(\d{1,4})\b", re.IGNORECASE)


@dataclass(slots=True)
class CitationValidationResult:
    valid: bool
    verified_citations: list[dict[str, Any]]
    rejected_citations: list[dict[str, Any]] = field(default_factory=list)
    fabricated_page_mentions: list[int] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


class CitationValidator:
    """Rejects fabricated chunk IDs, wrong documents, and non-existent page citations."""

    def validate(
        self,
        *,
        citations: list[dict[str, Any]],
        answer_text: str,
        included_chunks: list[RetrievedChunk],
    ) -> CitationValidationResult:
        chunk_map = {str(c.chunk_id): c for c in included_chunks}
        covered_pages: set[int] = set()
        for c in included_chunks:
            for p in range(c.page_start, c.page_end + 1):
                covered_pages.add(p)

        verified: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        reasons: list[str] = []

        for cit in citations:
            cid = str(cit.get("chunk_id", "")).strip()
            chunk = chunk_map.get(cid)
            if chunk is None:
                rejected.append(cit)
                reasons.append(f"fabricated_or_unretrieved_chunk_id:{cid}")
                continue

            doc_id = str(cit.get("document_id", "")).strip()
            doc_name = str(cit.get("document_name", "")).strip()
            if doc_id and doc_id != str(chunk.document_id):
                rejected.append(cit)
                reasons.append(f"mismatched_document_id:{doc_id}")
                continue
            if doc_name and doc_name != chunk.document_name:
                rejected.append(cit)
                reasons.append(f"mismatched_document_name:{doc_name}")
                continue

            try:
                p_start = int(cit.get("page_start", 0))
                p_end = int(cit.get("page_end", p_start))
            except (TypeError, ValueError):
                rejected.append(cit)
                reasons.append(f"invalid_page_numbers:{cid}")
                continue

            if p_start < chunk.page_start or p_end > chunk.page_end or p_start > p_end:
                rejected.append(cit)
                reasons.append(
                    f"fabricated_page_range:{p_start}-{p_end} not in {chunk.page_start}-{chunk.page_end}"
                )
                continue

            verified.append(
                {
                    "document_id": str(chunk.document_id),
                    "document_name": chunk.document_name,
                    "page_start": p_start,
                    "page_end": p_end,
                    "chunk_id": str(chunk.chunk_id),
                    "evidence_type": chunk.evidence_type,
                    "extraction_method": chunk.extraction_method,
                    "extraction_confidence": chunk.extraction_confidence,
                    "is_approximate": chunk.is_approximate,
                    "heading_path": chunk.heading_path,
                }
            )

        # Check inline page citations inside prose (e.g., "on page 99")
        fabricated_pages: list[int] = []
        for match in _INLINE_PAGE_RE.finditer(answer_text or ""):
            try:
                p_num = int(match.group(1))
            except ValueError:
                continue
            if covered_pages and p_num not in covered_pages:
                fabricated_pages.append(p_num)
                reasons.append(f"fabricated_inline_page_reference:{p_num}")

        is_valid = (len(rejected) == 0) and (len(fabricated_pages) == 0)
        return CitationValidationResult(
            valid=is_valid,
            verified_citations=verified,
            rejected_citations=rejected,
            fabricated_page_mentions=sorted(set(fabricated_pages)),
            reasons=reasons,
        )
