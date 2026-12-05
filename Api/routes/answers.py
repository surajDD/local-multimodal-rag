"""Grounded question answering endpoint executing LangGraph Corrective RAG + Caching."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from Api.deps import enforce_rate_limit, get_current_user, get_redis_dep
from Api.schemas.answers import AnswerRequest, AnswerResponse
from Core.config import Settings, get_settings
from Core.exceptions import ValidationError
from Core.logging import get_logger
from Database.models import User
from Database.repositories import DocumentRepository, QueryHistoryRepository
from Database.session import get_db
from Guardrails.guardrail_service import GuardrailService
from Retrieval.Corrective.graph import CorrectiveRAGWorkflow

logger = get_logger(__name__)

router = APIRouter(tags=["Answers"])


@router.post(
    "/answers",
    response_model=AnswerResponse,
    dependencies=[Depends(enforce_rate_limit("answers"))],
)
def generate_answer(
    body: AnswerRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    redis_client=Depends(get_redis_dep),
) -> AnswerResponse:
    """Answer user question strictly from authenticated tenant's uploaded documents."""
    started = time.perf_counter()
    guardrails = GuardrailService(settings=settings)

    # Stage A: Validate question BEFORE touching cache or models
    q_guard = guardrails.validate_question(owner_id=current_user.id, question=body.question)
    if not q_guard.allowed:
        if any(
            c in q_guard.matched_categories
            for c in ("malformed_control_chars", "empty_or_too_short", "oversized_request", "malformed_input")
        ):
            raise ValidationError(q_guard.block_reason or "Invalid question request")
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        blocked_resp = {
            "answer": q_guard.block_reason or "Request blocked by AI safety guardrails.",
            "grounding_status": "blocked_by_guardrail",
            "citations": [],
            "supporting_evidence": [],
            "retrieval_statistics": {"retry_count": 0},
            "reranking_information": {},
            "cache_status": {"hit": False, "type": "bypassed_guardrail"},
            "guardrails": {
                "blocked": True,
                "action": "blocked",
                "categories": q_guard.matched_categories,
                "policy_version": guardrails.policy.policy_version,
            },
            "insufficient_reason": q_guard.block_reason,
            "latency_ms": latency_ms,
        }
        QueryHistoryRepository.record_query(
            db,
            owner_id=current_user.id,
            query_text="[BLOCKED_INPUT]",
            rewritten_query=None,
            document_ids=[str(d) for d in body.document_ids] if body.document_ids else None,
            answer_json=blocked_resp,
            grounding_status="blocked_by_guardrail",
            cache_hit=False,
            retry_count=0,
            latency_ms=latency_ms,
        )
        db.commit()
        return AnswerResponse(**blocked_resp)

    # Validate requested document_ids belong to authenticated user (or scope to all completed user docs)
    doc_versions = DocumentRepository.get_document_versions(
        db, owner_id=current_user.id, document_ids=body.document_ids
    )

    # Phase 8 hook: check RetrievalCacheService if present
    cache_svc = None
    try:
        from Retrieval.Cache.rag_cache import RetrievalCacheService

        cache_svc = RetrievalCacheService(redis_client=redis_client, settings=settings)
    except ImportError:
        cache_svc = None

    effective_top_k = body.top_k or settings.retrieval_top_k
    cache_scope_params = {
        "retrieval_top_k": body.retrieval_top_k,
        "temperature": (
            settings.ollama_temperature if body.temperature is None else body.temperature
        ),
        "top_p": settings.ollama_top_p if body.top_p is None else body.top_p,
        "top_k_sampling": (
            settings.ollama_top_k if body.top_k_sampling is None else body.top_k_sampling
        ),
        "repeat_penalty": (
            settings.ollama_repeat_penalty
            if body.repeat_penalty is None
            else body.repeat_penalty
        ),
        "max_tokens": (
            settings.ollama_max_tokens if body.max_tokens is None else body.max_tokens
        ),
        "min_relevance_score": (
            settings.min_evidence_score
            if body.min_relevance_score is None
            else body.min_relevance_score
        ),
        "expand_parents": body.expand_parents,
        "rerank": body.rerank,
        "enable_thinking": (
            settings.ollama_enable_thinking
            if body.enable_thinking is None
            else body.enable_thinking
        ),
    }

    query_embedding: list[float] | None = None
    if cache_svc is not None and body.use_cache:
        hit_payload, query_embedding = cache_svc.lookup(
            owner_id=current_user.id,
            query=body.question,
            document_versions=doc_versions,
            top_k=effective_top_k,
            extra_scope=cache_scope_params,
        )
        if hit_payload is not None:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            hit_payload["latency_ms"] = latency_ms
            QueryHistoryRepository.record_query(
                db,
                owner_id=current_user.id,
                query_text=body.question,
                rewritten_query=hit_payload.get("retrieval_statistics", {}).get("rewritten_query"),
                document_ids=[str(d) for d in body.document_ids] if body.document_ids else None,
                answer_json=hit_payload,
                grounding_status=hit_payload.get("grounding_status", "grounded"),
                cache_hit=True,
                retry_count=int(hit_payload.get("retrieval_statistics", {}).get("retry_count", 0)),
                latency_ms=latency_ms,
            )
            db.commit()
            return AnswerResponse(**hit_payload)

    workflow = CorrectiveRAGWorkflow(db=db, settings=settings)
    result = workflow.run(
        owner_id=current_user.id,
        question=body.question,
        document_ids=body.document_ids,
        top_k=body.top_k,
        retrieval_top_k=body.retrieval_top_k,
        expand_parents=body.expand_parents,
        rerank=body.rerank,
        min_relevance_score=body.min_relevance_score,
        temperature=body.temperature,
        top_p=body.top_p,
        top_k_sampling=body.top_k_sampling,
        repeat_penalty=body.repeat_penalty,
        max_tokens=body.max_tokens,
        enable_thinking=body.enable_thinking,
    )

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    cache_status = {
        "hit": False,
        "type": "miss" if body.use_cache else "bypassed",
        "semantic_enabled": settings.cache_semantic_enabled,
        "document_versions_count": len(doc_versions),
    }

    response_dict = {
        "answer": result["answer"],
        "grounding_status": result["grounding_status"],
        "citations": result["citations"],
        "supporting_evidence": result["supporting_evidence"],
        "retrieval_statistics": result["retrieval_statistics"],
        "reranking_information": result["reranking_information"],
        "cache_status": cache_status,
        "guardrails": result.get("guardrails", {}),
        "generation_parameters": result.get("generation_parameters", {}),
        "insufficient_reason": result.get("insufficient_reason"),
        "latency_ms": latency_ms,
    }

    if cache_svc is not None and body.use_cache and doc_versions:
        cache_svc.store(
            owner_id=current_user.id,
            query=body.question,
            document_versions=doc_versions,
            top_k=effective_top_k,
            payload=response_dict,
            query_embedding=query_embedding,
            extra_scope=cache_scope_params,
        )

    QueryHistoryRepository.record_query(
        db,
        owner_id=current_user.id,
        query_text=body.question,
        rewritten_query=result["retrieval_statistics"].get("rewritten_query"),
        document_ids=[str(d) for d in body.document_ids] if body.document_ids else None,
        answer_json=response_dict,
        grounding_status=result["grounding_status"],
        cache_hit=False,
        retry_count=int(result["retrieval_statistics"].get("retry_count", 0)),
        latency_ms=latency_ms,
    )
    db.commit()

    return AnswerResponse(**response_dict)
