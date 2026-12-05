"""Tenant-scoped exact and semantic Redis RAG query cache with version-aware invalidation."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from typing import Any

import redis

from Core.config import Settings, get_settings
from Core.logging import get_logger
from Embedding.service import EmbeddingService
from Guardrails.guardrail_service import GuardrailService

logger = get_logger(__name__)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class RetrievalCacheService:
    """Provides tenant-isolated exact & semantic RAG caching with automatic version scoping."""

    def __init__(
        self,
        *,
        redis_client: redis.Redis,
        settings: Settings | None = None,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.redis = redis_client
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service or EmbeddingService(self.settings)
        self.guardrails = GuardrailService(self.settings)

    @staticmethod
    def normalize_query(query: str) -> str:
        return " ".join(query.strip().lower().split())

    def _scope_hash(
        self,
        *,
        owner_id: uuid.UUID,
        document_versions: dict[str, int],
        top_k: int,
        extra_scope: dict[str, Any] | None = None,
    ) -> str:
        scope_obj: dict[str, Any] = {
            "owner_id": str(owner_id),
            "docs": sorted(document_versions.items()),
            "llm": self.settings.ollama_llm_model,
            "emb": self.settings.ollama_embedding_model,
            "rerank_backend": self.settings.reranker_backend,
            "rerank_hf": self.settings.reranker_hf_model,
            "prompt": self.settings.prompt_version,
            "top_k": top_k,
        }
        if extra_scope:
            scope_obj["params"] = extra_scope
        encoded = json.dumps(scope_obj, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:24]

    @staticmethod
    def _query_hash(normalized_query: str) -> str:
        return hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()[:24]

    def exact_key(
        self,
        *,
        owner_id: uuid.UUID,
        scope_hash: str,
        query_hash: str,
    ) -> str:
        return f"rag:exact:{owner_id}:{scope_hash}:{query_hash}"

    def semantic_key(
        self,
        *,
        owner_id: uuid.UUID,
        scope_hash: str,
        query_hash: str,
    ) -> str:
        return f"rag:semantic:{owner_id}:{scope_hash}:{query_hash}"

    def lookup(
        self,
        *,
        owner_id: uuid.UUID,
        query: str,
        document_versions: dict[str, int],
        top_k: int,
        extra_scope: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, list[float] | None]:
        """Look up exact cache first, then optional semantic cache. Returns (payload, query_vec)."""
        if not document_versions:
            return None, None

        norm_q = self.normalize_query(query)
        q_hash = self._query_hash(norm_q)
        s_hash = self._scope_hash(
            owner_id=owner_id,
            document_versions=document_versions,
            top_k=top_k,
            extra_scope=extra_scope,
        )

        # 1. Exact cache lookup (zero model calls) with anti-poisoning HMAC verification
        ex_key = self.exact_key(owner_id=owner_id, scope_hash=s_hash, query_hash=q_hash)
        try:
            raw = self.redis.get(ex_key)
            if raw:
                payload = json.loads(raw)
                if not isinstance(payload, dict) or not self.guardrails.verify_cached_payload(
                    owner_id=owner_id, scope_hash=s_hash, payload=payload
                ):
                    self.redis.delete(ex_key)
                else:
                    payload.pop("_guardrail_hmac", None)
                    payload["cache_status"] = {
                        "hit": True,
                        "type": "exact",
                        "scope_hash": s_hash,
                    }
                    return payload, None
        except (redis.RedisError, ValueError) as exc:
            logger.warning("redis_exact_cache_lookup_error", error=str(exc))

        # 2. Optional semantic cache lookup (strictly within same owner_id + scope_hash)
        if not self.settings.cache_semantic_enabled or self.settings.cache_semantic_ttl_seconds <= 0:
            return None, None

        try:
            q_vec, _ = self.embedding_service.embed_query(query)
        except Exception as exc:
            logger.warning("semantic_cache_embed_skipped", error=str(exc))
            return None, None

        sem_pattern = f"rag:semantic:{owner_id}:{s_hash}:*"
        best_sim = -1.0
        best_payload: dict[str, Any] | None = None
        try:
            scanned = 0
            for key in self.redis.scan_iter(match=sem_pattern, count=50):
                raw_entry = self.redis.get(key)
                if not raw_entry:
                    continue
                entry = json.loads(raw_entry)
                cand_payload = entry.get("response") if isinstance(entry, dict) else None
                if not isinstance(cand_payload, dict) or not self.guardrails.verify_cached_payload(
                    owner_id=owner_id, scope_hash=s_hash, payload=cand_payload
                ):
                    self.redis.delete(key)
                    continue
                sim = _cosine_sim(q_vec, entry.get("embedding", []))
                if sim > best_sim:
                    best_sim = sim
                    best_payload = cand_payload
                scanned += 1
                if scanned >= 30:
                    break
        except (redis.RedisError, ValueError) as exc:
            logger.warning("redis_semantic_cache_lookup_error", error=str(exc))
            return None, q_vec

        if best_payload is not None and best_sim >= self.settings.cache_semantic_threshold:
            payload = dict(best_payload)
            payload.pop("_guardrail_hmac", None)
            payload["cache_status"] = {
                "hit": True,
                "type": "semantic",
                "similarity": round(best_sim, 4),
                "scope_hash": s_hash,
            }
            return payload, q_vec

        return None, q_vec

    def store(
        self,
        *,
        owner_id: uuid.UUID,
        query: str,
        document_versions: dict[str, int],
        top_k: int,
        payload: dict[str, Any],
        query_embedding: list[float] | None = None,
        extra_scope: dict[str, Any] | None = None,
    ) -> None:
        """Persist exact and optional semantic cache entries scoped to owner_id + doc versions."""
        if not document_versions:
            return
        # Never cache blocked or guardrail-rejected responses
        if payload.get("grounding_status") == "blocked_by_guardrail":
            return
        if payload.get("guardrails", {}).get("action") == "rejected":
            return

        norm_q = self.normalize_query(query)
        q_hash = self._query_hash(norm_q)
        s_hash = self._scope_hash(
            owner_id=owner_id,
            document_versions=document_versions,
            top_k=top_k,
            extra_scope=extra_scope,
        )

        signed_payload = dict(payload)
        signed_payload["_guardrail_hmac"] = self.guardrails.sign_cache_payload(
            owner_id=owner_id,
            scope_hash=s_hash,
            payload=signed_payload,
        )

        if self.settings.cache_exact_ttl_seconds > 0:
            ex_key = self.exact_key(owner_id=owner_id, scope_hash=s_hash, query_hash=q_hash)
            try:
                self.redis.setex(
                    ex_key,
                    self.settings.cache_exact_ttl_seconds,
                    json.dumps(signed_payload),
                )
            except redis.RedisError as exc:
                logger.warning("redis_exact_cache_store_error", error=str(exc))

        if self.settings.cache_semantic_enabled and self.settings.cache_semantic_ttl_seconds > 0:
            vec = query_embedding
            if vec is None:
                try:
                    vec, _ = self.embedding_service.embed_query(query)
                except Exception:
                    vec = None
            if vec is not None:
                sem_key = self.semantic_key(owner_id=owner_id, scope_hash=s_hash, query_hash=q_hash)
                try:
                    self.redis.setex(
                        sem_key,
                        self.settings.cache_semantic_ttl_seconds,
                        json.dumps(
                            {
                                "normalized_query": norm_q,
                                "embedding": vec,
                                "response": signed_payload,
                            }
                        ),
                    )
                except redis.RedisError as exc:
                    logger.warning("redis_semantic_cache_store_error", error=str(exc))
