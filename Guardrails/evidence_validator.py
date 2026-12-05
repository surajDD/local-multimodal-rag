"""Evidence guardrails enforcing relevance thresholds, confidence gating, and retry caps."""

from __future__ import annotations

from dataclasses import dataclass, field

from Guardrails.safety_policy import SafetyPolicy, load_safety_policy
from Retrieval.hybrid import RetrievedChunk


@dataclass(slots=True)
class EvidenceValidationResult:
    sufficient: bool
    filtered_chunks: list[RetrievedChunk]
    max_rerank_score: float
    max_hybrid_score: float
    has_approximate_sources: bool
    has_low_confidence_sources: bool
    reasons: list[str] = field(default_factory=list)


class EvidenceValidator:
    """Prevents low-confidence or off-topic chunks from being presented as verified facts."""

    def __init__(self, policy: SafetyPolicy | None = None) -> None:
        self.policy = policy or load_safety_policy()

    def validate_post_rerank(
        self,
        *,
        chunks: list[RetrievedChunk],
        grade_sufficient: bool,
        retry_count: int,
        min_relevance_threshold: float | None = None,
        rerank_enabled: bool = True,
    ) -> EvidenceValidationResult:
        if not chunks:
            return EvidenceValidationResult(
                sufficient=False,
                filtered_chunks=[],
                max_rerank_score=0.0,
                max_hybrid_score=0.0,
                has_approximate_sources=False,
                has_low_confidence_sources=False,
                reasons=["no_chunks_retrieved"],
            )

        reasons: list[str] = []
        eligible = [
            c
            for c in chunks
            if c.extraction_confidence >= self.policy.min_extraction_confidence
        ]
        if len(eligible) < len(chunks):
            reasons.append("filtered_ultra_low_extraction_confidence_chunks")

        if not eligible:
            eligible = list(chunks)

        max_rerank = max((c.rerank_score if c.rerank_score is not None else 0.0) for c in eligible)
        max_hybrid = max((c.hybrid_score for c in eligible), default=0.0)
        has_approx = any(c.is_approximate for c in eligible)
        has_low_conf = any(c.extraction_confidence < 0.55 for c in eligible)

        threshold = (
            self.policy.min_relevance_threshold
            if min_relevance_threshold is None
            else float(min_relevance_threshold)
        )
        effective_score = max_rerank if rerank_enabled else max_hybrid

        # Enforce relevance floor:
        # 1) If grader said insufficient AND relevance score < threshold -> insufficient
        # 2) When reranking is active, strongly rejected passages (< 0.05 & low hybrid < 0.25) -> insufficient
        sufficient = True
        if not grade_sufficient and effective_score < threshold:
            sufficient = False
            score_name = "rerank" if rerank_enabled else "hybrid"
            reasons.append(
                f"grade_insufficient_and_{score_name}_below_threshold ({effective_score:.3f} < {threshold:.3f})"
            )
        elif rerank_enabled and max_rerank < 0.05 and max_hybrid < 0.25:
            sufficient = False
            reasons.append(f"reranker_rejected_all_candidates (max_rerank={max_rerank:.3f})")

        if retry_count > self.policy.max_corrective_retries:
            reasons.append(f"retry_count_exceeded_cap:{retry_count}")

        return EvidenceValidationResult(
            sufficient=sufficient,
            filtered_chunks=eligible,
            max_rerank_score=round(max_rerank, 4),
            max_hybrid_score=round(max_hybrid, 4),
            has_approximate_sources=has_approx,
            has_low_confidence_sources=has_low_conf,
            reasons=reasons,
        )
