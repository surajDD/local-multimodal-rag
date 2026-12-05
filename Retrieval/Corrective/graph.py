"""LangGraph corrective RAG workflow with integrated multi-stage AI guardrails."""

from __future__ import annotations

import inspect
import uuid
from typing import Any, TypedDict

import psutil
from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from Context.builder import ContextBuildResult, GroundedContextBuilder
from Core.config import Settings, get_settings
from Core.logging import get_logger
from Guardrails.guardrail_service import GuardrailService
from Reranking.reranker import RerankOutput, VerifiedRerankerService, get_reranker_service
from Retrieval.hybrid import HybridRetriever, RetrievalResult, RetrievedChunk
from llms.generator import GroundedAnswerGenerator

logger = get_logger(__name__)


class CorrectiveRAGState(TypedDict, total=False):
    owner_id: uuid.UUID
    question: str
    active_query: str
    rewritten_query: str | None
    document_ids: list[uuid.UUID] | None
    authorized_document_ids: list[uuid.UUID] | None
    top_k: int
    explicit_top_k: bool
    retrieval_top_k: int
    expand_parents: bool
    rerank: bool
    min_relevance_score: float | None
    temperature: float | None
    top_p: float | None
    top_k_sampling: int | None
    repeat_penalty: float | None
    max_tokens: int | None
    enable_thinking: bool | None
    max_retries: int
    retry_count: int
    input_blocked: bool
    input_block_reason: str | None
    input_categories: list[str]
    retrieved_items: list[RetrievedChunk]
    retrieval_stats: dict[str, Any]
    retrieval_rejected_count: int
    grade_sufficient: bool
    grade_reason: str
    suggested_query: str
    reranked_items: list[RetrievedChunk]
    rerank_info: dict[str, Any]
    evidence_sufficient: bool
    evidence_reasons: list[str]
    context_result: ContextBuildResult
    raw_answer_payload: dict[str, Any]
    answer_payload: dict[str, Any]
    guardrail_summary: dict[str, Any]


class CorrectiveRAGWorkflow:
    """Executes the LangGraph corrective RAG pipeline with integrated input, retrieval, evidence, and output guardrails."""

    def __init__(
        self,
        *,
        db: Session,
        settings: Settings | None = None,
        retriever: HybridRetriever | None = None,
        reranker: VerifiedRerankerService | None = None,
        context_builder: GroundedContextBuilder | None = None,
        generator: GroundedAnswerGenerator | None = None,
        guardrails: GuardrailService | None = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.retriever = retriever or HybridRetriever(self.settings)
        self.reranker = reranker or get_reranker_service()
        self.context_builder = context_builder or GroundedContextBuilder(self.settings)
        self.generator = generator or GroundedAnswerGenerator(self.settings)
        self.guardrails = guardrails or GuardrailService(self.settings)
        self._graph = self._compile_graph()

    def _has_real_db_session(self) -> bool:
        return hasattr(self.db, "scalars") and hasattr(self.db, "execute")

    def _compile_graph(self):
        builder = StateGraph(CorrectiveRAGState)
        builder.add_node("guardrail_input", self._node_guardrail_input)
        builder.add_node("guardrail_blocked", self._node_guardrail_blocked)
        builder.add_node("retrieve", self._node_retrieve)
        builder.add_node("guardrail_retrieval", self._node_guardrail_retrieval)
        builder.add_node("grade_evidence", self._node_grade_evidence)
        builder.add_node("rewrite_query", self._node_rewrite_query)
        builder.add_node("rerank", self._node_rerank)
        builder.add_node("guardrail_evidence", self._node_guardrail_evidence)
        builder.add_node("build_context", self._node_build_context)
        builder.add_node("generate_answer", self._node_generate_answer)
        builder.add_node("guardrail_output", self._node_guardrail_output)

        builder.add_edge(START, "guardrail_input")
        builder.add_conditional_edges(
            "guardrail_input",
            self._route_after_input_guardrail,
            {
                "blocked": "guardrail_blocked",
                "proceed": "retrieve",
            },
        )
        builder.add_edge("guardrail_blocked", END)
        builder.add_edge("retrieve", "guardrail_retrieval")
        builder.add_edge("guardrail_retrieval", "grade_evidence")
        builder.add_conditional_edges(
            "grade_evidence",
            self._route_after_grade,
            {
                "rewrite": "rewrite_query",
                "rerank": "rerank",
            },
        )
        builder.add_edge("rewrite_query", "retrieve")
        builder.add_edge("rerank", "guardrail_evidence")
        builder.add_edge("guardrail_evidence", "build_context")
        builder.add_edge("build_context", "generate_answer")
        builder.add_edge("generate_answer", "guardrail_output")
        builder.add_edge("guardrail_output", END)
        return builder.compile()

    def run(
        self,
        *,
        owner_id: uuid.UUID,
        question: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        retrieval_top_k: int | None = None,
        expand_parents: bool = True,
        rerank: bool = True,
        min_relevance_score: float | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k_sampling: int | None = None,
        repeat_penalty: float | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        # Hard cap at 1 retry regardless of config to enforce Section 8 & 20C
        bounded_retries = min(1, max(0, int(self.settings.corrective_max_retries)))
        explicit_top_k = top_k is not None
        effective_top_k = top_k if top_k is not None else self.settings.retrieval_top_k
        # Ensure pre-rerank candidate pool is always wide enough even when caller sets top_k=1
        candidate_pool_k = min(
            50,
            max(
                effective_top_k,
                retrieval_top_k
                if retrieval_top_k is not None
                else max(effective_top_k * 4, self.settings.retrieval_top_k, 12),
            ),
        )
        initial_state: CorrectiveRAGState = {
            "owner_id": owner_id,
            "question": question,
            "active_query": question,
            "rewritten_query": None,
            "document_ids": document_ids,
            "authorized_document_ids": document_ids,
            "top_k": effective_top_k,
            "explicit_top_k": explicit_top_k,
            "retrieval_top_k": candidate_pool_k,
            "expand_parents": expand_parents,
            "rerank": rerank,
            "min_relevance_score": min_relevance_score,
            "temperature": temperature,
            "top_p": top_p,
            "top_k_sampling": top_k_sampling,
            "repeat_penalty": repeat_penalty,
            "max_tokens": max_tokens,
            "enable_thinking": enable_thinking,
            "max_retries": bounded_retries,
            "retry_count": 0,
            "input_blocked": False,
            "input_block_reason": None,
            "input_categories": [],
            "retrieved_items": [],
            "retrieval_stats": {},
            "retrieval_rejected_count": 0,
            "grade_sufficient": False,
            "grade_reason": "",
            "suggested_query": "",
            "reranked_items": [],
            "rerank_info": {},
            "evidence_sufficient": False,
            "evidence_reasons": [],
            "guardrail_summary": {},
        }
        final_state = self._graph.invoke(initial_state)
        payload = dict(final_state["answer_payload"])
        payload["retrieval_statistics"] = {
            **final_state.get("retrieval_stats", {}),
            "retry_count": int(final_state.get("retry_count", 0)),
            "rewritten_query": final_state.get("rewritten_query"),
            "grade_sufficient": bool(final_state.get("grade_sufficient", False)),
            "grade_reason": final_state.get("grade_reason", ""),
            "retrieval_rejected_count": int(final_state.get("retrieval_rejected_count", 0)),
            "candidate_pool_k": candidate_pool_k,
            "final_top_k": effective_top_k,
        }
        payload["reranking_information"] = final_state.get("rerank_info", {})
        payload["guardrails"] = final_state.get("guardrail_summary", {})
        payload["generation_parameters"] = {
            "top_k": effective_top_k,
            "retrieval_top_k": candidate_pool_k,
            "expand_parents": expand_parents,
            "rerank": rerank,
            "min_relevance_score": (
                self.settings.min_evidence_score
                if min_relevance_score is None
                else min_relevance_score
            ),
            "temperature": (
                self.settings.ollama_temperature if temperature is None else temperature
            ),
            "top_p": self.settings.ollama_top_p if top_p is None else top_p,
            "top_k_sampling": (
                self.settings.ollama_top_k if top_k_sampling is None else top_k_sampling
            ),
            "repeat_penalty": (
                self.settings.ollama_repeat_penalty
                if repeat_penalty is None
                else repeat_penalty
            ),
            "max_tokens": (
                self.settings.ollama_max_tokens if max_tokens is None else max_tokens
            ),
            "enable_thinking": (
                self.settings.ollama_enable_thinking
                if enable_thinking is None
                else enable_thinking
            ),
        }
        return payload

    def _node_guardrail_input(self, state: CorrectiveRAGState) -> dict[str, Any]:
        q_res = self.guardrails.validate_question(
            owner_id=state["owner_id"],
            question=state["question"],
        )
        if not q_res.allowed:
            return {
                "input_blocked": True,
                "input_block_reason": q_res.block_reason,
                "input_categories": q_res.matched_categories,
            }

        auth_doc_ids = state.get("document_ids")
        if self._has_real_db_session():
            pre = self.guardrails.validate_pre_retrieval(
                self.db,
                owner_id=state["owner_id"],
                requested_document_ids=state.get("document_ids"),
            )
            if not pre.allowed:
                return {
                    "input_blocked": True,
                    "input_block_reason": pre.reason or "No authorized documents available.",
                    "input_categories": ["unauthorized_or_missing_documents"],
                    "authorized_document_ids": [],
                }
            auth_doc_ids = pre.authorized_document_ids

        return {
            "input_blocked": False,
            "question": q_res.cleaned_question,
            "active_query": q_res.cleaned_question,
            "authorized_document_ids": auth_doc_ids,
        }

    @staticmethod
    def _route_after_input_guardrail(state: CorrectiveRAGState) -> str:
        return "blocked" if state.get("input_blocked", False) else "proceed"

    def _node_guardrail_blocked(self, state: CorrectiveRAGState) -> dict[str, Any]:
        cats = state.get("input_categories", [])
        is_no_docs = cats == ["unauthorized_or_missing_documents"]
        status = "insufficient_evidence" if is_no_docs else "blocked_by_guardrail"
        msg = (
            "The uploaded documents do not contain enough information to answer this question."
            if is_no_docs
            else (
                state.get("input_block_reason")
                or "Request blocked by AI safety guardrails."
            )
        )
        return {
            "answer_payload": {
                "answer": msg,
                "grounding_status": status,
                "citations": [],
                "supporting_evidence": [],
                "insufficient_reason": state.get("input_block_reason"),
            },
            "guardrail_summary": {
                "blocked": not is_no_docs,
                "action": "insufficient_no_docs" if is_no_docs else "blocked",
                "categories": cats,
                "policy_version": self.guardrails.policy.policy_version,
            },
        }

    def _node_retrieve(self, state: CorrectiveRAGState) -> dict[str, Any]:
        pool_k = int(state.get("retrieval_top_k", self.settings.retrieval_top_k))
        res: RetrievalResult = self.retriever.retrieve(
            self.db,
            owner_id=state["owner_id"],
            query=state["active_query"],
            document_ids=state.get("authorized_document_ids"),
            top_k=pool_k,
            expand_parents=bool(state.get("expand_parents", True)),
        )
        # Merge on retry without duplicating chunk_ids; preserve full pool for reranker
        existing = {c.chunk_id: c for c in state.get("retrieved_items", [])}
        for item in res.items:
            prev = existing.get(item.chunk_id)
            if prev is None or item.hybrid_score > prev.hybrid_score:
                existing[item.chunk_id] = item
        merged = sorted(existing.values(), key=lambda x: x.hybrid_score, reverse=True)
        return {
            "retrieved_items": merged[: max(pool_k, self.settings.retrieval_top_k)],
            "retrieval_stats": res.stats,
        }

    def _node_guardrail_retrieval(self, state: CorrectiveRAGState) -> dict[str, Any]:
        items = state.get("retrieved_items", [])
        pool_limit = max(
            self.guardrails.policy.max_retrieved_chunks,
            int(state.get("retrieval_top_k", self.settings.retrieval_top_k)),
        )
        if self._has_real_db_session():
            res = self.guardrails.validate_retrieved_chunks(
                self.db,
                owner_id=state["owner_id"],
                chunks=items,
                authorized_document_ids=state.get("authorized_document_ids"),
            )
            return {
                "retrieved_items": res.valid_chunks[:pool_limit],
                "retrieval_rejected_count": int(state.get("retrieval_rejected_count", 0))
                + res.rejected_count,
            }
        # Stub-DB unit test path: still enforce tenant owner_id & non-empty content
        valid = [c for c in items if c.owner_id == state["owner_id"] and c.content.strip()]
        return {
            "retrieved_items": valid[:pool_limit],
            "retrieval_rejected_count": int(state.get("retrieval_rejected_count", 0))
            + (len(items) - len(valid)),
        }

    def _node_grade_evidence(self, state: CorrectiveRAGState) -> dict[str, Any]:
        items = state.get("retrieved_items", [])
        sufficient, reason, suggested = self.generator.grade_evidence(
            question=state["question"], chunks=items
        )
        return {
            "grade_sufficient": sufficient,
            "grade_reason": reason,
            "suggested_query": suggested,
        }

    @staticmethod
    def _route_after_grade(state: CorrectiveRAGState) -> str:
        if (
            not state.get("grade_sufficient", False)
            and int(state.get("retry_count", 0)) < int(state.get("max_retries", 1))
        ):
            return "rewrite"
        return "rerank"

    def _node_rewrite_query(self, state: CorrectiveRAGState) -> dict[str, Any]:
        rewritten = self.generator.rewrite_query(
            question=state["question"],
            reason=state.get("grade_reason", ""),
            suggested=state.get("suggested_query", ""),
        )
        return {
            "active_query": rewritten,
            "rewritten_query": rewritten,
            "retry_count": int(state.get("retry_count", 0)) + 1,
        }

    def _node_rerank(self, state: CorrectiveRAGState) -> dict[str, Any]:
        items = state.get("retrieved_items", [])
        requested_k = int(state.get("top_k", self.settings.retrieval_top_k))
        if state.get("explicit_top_k", False):
            final_limit = max(1, requested_k)
        else:
            final_limit = min(self.settings.reranker_top_k, requested_k)

        if not state.get("rerank", True):
            sorted_items = sorted(items, key=lambda x: x.hybrid_score, reverse=True)[:final_limit]
            rss_mb = round(psutil.Process().memory_info().rss / (1024**2), 2)
            return {
                "reranked_items": sorted_items,
                "rerank_info": {
                    "backend": "disabled",
                    "model": "none",
                    "device": "none",
                    "latency_ms": 0.0,
                    "rss_mb": rss_mb,
                    "fallback_reason": "disabled_by_request",
                    "top_rerank_score": sorted_items[0].hybrid_score if sorted_items else 0.0,
                },
            }

        out: RerankOutput = self.reranker.rerank(
            state["question"],
            items,
            top_k=final_limit,
        )
        return {
            "reranked_items": out.items,
            "rerank_info": {
                "backend": out.backend_used,
                "model": out.model_name,
                "device": out.device,
                "latency_ms": out.latency_ms,
                "rss_mb": out.rss_mb,
                "fallback_reason": out.fallback_reason,
                "top_rerank_score": (
                    out.items[0].rerank_score
                    if out.items and out.items[0].rerank_score is not None
                    else 0.0
                ),
            },
        }

    def _node_guardrail_evidence(self, state: CorrectiveRAGState) -> dict[str, Any]:
        ev_res = self.guardrails.validate_post_rerank_evidence(
            owner_id=state["owner_id"],
            chunks=state.get("reranked_items", []),
            grade_sufficient=bool(state.get("grade_sufficient", False)),
            retry_count=int(state.get("retry_count", 0)),
            min_relevance_threshold=state.get("min_relevance_score"),
            rerank_enabled=bool(state.get("rerank", True)),
        )
        return {
            "reranked_items": ev_res.filtered_chunks,
            "evidence_sufficient": ev_res.sufficient,
            "evidence_reasons": ev_res.reasons,
        }

    def _node_build_context(self, state: CorrectiveRAGState) -> dict[str, Any]:
        ctx = self.context_builder.build(state.get("reranked_items", []))
        return {"context_result": ctx}

    def _node_generate_answer(self, state: CorrectiveRAGState) -> dict[str, Any]:
        ctx = state["context_result"]
        force_insufficient = not state.get("evidence_sufficient", False)
        optional_kwargs = {
            "temperature": state.get("temperature"),
            "top_p": state.get("top_p"),
            "top_k_sampling": state.get("top_k_sampling"),
            "repeat_penalty": state.get("repeat_penalty"),
            "max_tokens": state.get("max_tokens"),
            "enable_thinking": state.get("enable_thinking"),
        }
        sig = inspect.signature(self.generator.generate)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        filtered_kwargs = {
            k: v
            for k, v in optional_kwargs.items()
            if v is not None and (accepts_var_kw or k in sig.parameters)
        }
        payload = self.generator.generate(
            question=state["question"],
            context_result=ctx,
            force_insufficient=force_insufficient,
            **filtered_kwargs,
        )
        return {"raw_answer_payload": payload}

    def _node_guardrail_output(self, state: CorrectiveRAGState) -> dict[str, Any]:
        ctx: ContextBuildResult = state["context_result"]
        raw_payload = state["raw_answer_payload"]
        out_res = self.guardrails.validate_output(
            owner_id=state["owner_id"],
            question=state["question"],
            raw_payload=raw_payload,
            included_chunks=ctx.included_chunks,
        )
        return {
            "answer_payload": out_res.payload,
            "guardrail_summary": {
                "blocked": out_res.action == "rejected",
                "action": out_res.action,
                "valid": out_res.valid,
                "reasons": out_res.reasons,
                "pii_categories": out_res.pii_categories,
                "unsupported_numbers": out_res.unsupported_numbers,
                "evidence_reasons": state.get("evidence_reasons", []),
                "policy_version": self.guardrails.policy.policy_version,
            },
        }
