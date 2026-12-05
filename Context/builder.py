"""Grounded context builder respecting token budgets, parent deduplication, and prompt-injection fences."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from Chunking.token_counter import count_tokens
from Core.config import Settings, get_settings
from Core.security import neutralize_prompt_injection
from Retrieval.hybrid import RetrievedChunk


@dataclass(slots=True)
class ContextBuildResult:
    """Assembled prompt context and traceable evidence records."""

    formatted_context: str
    included_chunks: list[RetrievedChunk] = field(default_factory=list)
    total_tokens: int = 0
    truncated_count: int = 0


class GroundedContextBuilder:
    """Builds token-budgeted LLM context preserving citations, numeric precision notes, and isolation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def build(
        self,
        chunks: list[RetrievedChunk],
        *,
        max_tokens: int | None = None,
    ) -> ContextBuildResult:
        budget = max_tokens or self.settings.context_max_tokens
        sections: list[str] = []
        included: list[RetrievedChunk] = []
        seen_parent_contexts: set[str] = set()
        used_tokens = 0
        truncated = 0

        for idx, chunk in enumerate(chunks, start=1):
            # Deduplicate identical parent-expanded content blocks across multiple child hits
            dedup_key = (
                f"parent:{chunk.parent_chunk_id}"
                if chunk.parent_chunk_id is not None
                else f"chunk:{chunk.chunk_id}"
            )
            body_text = chunk.context_text if dedup_key not in seen_parent_contexts else chunk.content
            if chunk.parent_chunk_id is not None and dedup_key in seen_parent_contexts:
                # If the full parent text was already included, skip repeating identical child subset
                # unless this child carries distinct content not yet seen.
                continue

            seen_parent_contexts.add(dedup_key)
            safe_body, _ = neutralize_prompt_injection(body_text)

            page_label = (
                f"{chunk.page_start}"
                if chunk.page_start == chunk.page_end
                else f"{chunk.page_start}-{chunk.page_end}"
            )
            heading_str = " > ".join(chunk.heading_path) if chunk.heading_path else "Root"
            approx_tag = "APPROXIMATE_ESTIMATE" if chunk.is_approximate else "EXACT_OR_EXTRACTED"
            score_val = (
                chunk.rerank_score if chunk.rerank_score is not None else chunk.hybrid_score
            )

            block = (
                f"<untrusted_document_evidence index=\"{idx}\" "
                f"chunk_id=\"{chunk.chunk_id}\" "
                f"document=\"{chunk.document_name}\" "
                f"pages=\"{page_label}\" "
                f"section=\"{heading_str}\" "
                f"evidence_type=\"{chunk.evidence_type}\" "
                f"method=\"{chunk.extraction_method}\" "
                f"confidence=\"{chunk.extraction_confidence:.2f}\" "
                f"precision=\"{approx_tag}\" "
                f"relevance=\"{score_val:.3f}\">\n"
                f"{safe_body}\n"
                f"</untrusted_document_evidence>"
            )
            blk_tokens = count_tokens(block)
            if used_tokens + blk_tokens > budget and included:
                truncated += 1
                continue

            sections.append(block)
            included.append(chunk)
            used_tokens += blk_tokens

        return ContextBuildResult(
            formatted_context="\n\n".join(sections),
            included_chunks=included,
            total_tokens=used_tokens,
            truncated_count=truncated,
        )
