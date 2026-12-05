"""Hybrid retrieval combining pgvector cosine similarity, PostgreSQL FTS, and parent-child expansion."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from Core.config import Settings, get_settings
from Core.logging import get_logger
from Database.models import Chunk
from Embedding.service import EmbeddingService

logger = get_logger(__name__)

_FTS_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "what", "when", "where", "which", "who", "why", "how",
})


@dataclass(slots=True)
class RetrievedChunk:
    """Retrieved evidence chunk with hybrid, vector, FTS, and optional rerank scores."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    owner_id: uuid.UUID
    parent_chunk_id: uuid.UUID | None
    chunk_type: str
    evidence_type: str
    page_start: int
    page_end: int
    heading_path: list[str]
    content: str
    context_text: str  # parent-expanded text if child, else content
    extraction_method: str
    extraction_confidence: float
    is_approximate: bool
    bbox: dict[str, Any] | None
    metadata: dict[str, Any]
    vector_score: float = 0.0
    fts_score: float = 0.0
    hybrid_score: float = 0.0
    rerank_score: float | None = None


@dataclass(slots=True)
class RetrievalResult:
    """Output of HybridRetriever including timing and diagnostic stats."""

    query: str
    items: list[RetrievedChunk] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def build_or_tsquery_string(query: str) -> str:
    """Build a safe PostgreSQL OR tsquery string from alphanumeric tokens."""
    tokens = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9]{2,}", query)
        if tok.lower() not in _FTS_STOPWORDS
    ]
    if not tokens:
        tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9]+", query)]
    # Deduplicate preserving order, max 16 terms
    deduped = list(dict.fromkeys(tokens))[:16]
    return " | ".join(deduped)


class HybridRetriever:
    """Performs strictly tenant-filtered dense + FTS retrieval with RRF and parent-child expansion."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service or EmbeddingService(self.settings)

    def retrieve(
        self,
        db: Session,
        *,
        owner_id: uuid.UUID,
        query: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        expand_parents: bool = True,
    ) -> RetrievalResult:
        started = time.perf_counter()
        effective_k = top_k or self.settings.retrieval_top_k
        candidate_k = max(effective_k * 2, 20)

        # 1. Embed query
        embed_t0 = time.perf_counter()
        query_vec, _ = self.embedding_service.embed_query(query)
        embed_ms = round((time.perf_counter() - embed_t0) * 1000.0, 2)

        vec_literal = "[" + ",".join(f"{x:.8f}" for x in query_vec) + "]"
        doc_filter_sql = "AND c.document_id = ANY(:document_ids)" if document_ids else ""
        base_params: dict[str, Any] = {
            "owner_id": owner_id,
            "candidate_k": candidate_k,
        }
        if document_ids:
            base_params["document_ids"] = list(document_ids)

        # 2. Vector similarity search (pgvector cosine distance <=>)
        vec_sql = text(
            f"""
            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.original_filename AS document_name,
                c.owner_id,
                c.parent_chunk_id,
                c.chunk_type,
                c.evidence_type,
                c.page_start,
                c.page_end,
                c.heading_path,
                c.content,
                c.extraction_method,
                c.extraction_confidence,
                c.is_approximate,
                c.bbox_json,
                c.metadata_json,
                GREATEST(0.0, 1.0 - (e.embedding <=> CAST(:qvec AS vector))) AS vec_score
            FROM embeddings e
            JOIN chunks c ON c.id = e.chunk_id
            JOIN documents d ON d.id = c.document_id
            WHERE c.owner_id = :owner_id
              AND d.owner_id = :owner_id
              AND d.status = 'completed'
              AND c.chunk_type <> 'parent'
              {doc_filter_sql}
            ORDER BY e.embedding <=> CAST(:qvec AS vector) ASC
            LIMIT :candidate_k
            """
        )
        vec_rows = db.execute(vec_sql, {**base_params, "qvec": vec_literal}).mappings().all()

        # 3. PostgreSQL Full-Text Search (websearch + OR keyword fallback via GIN index)
        or_q = build_or_tsquery_string(query)
        fts_rows: list[Any] = []
        if or_q:
            fts_sql = text(
                f"""
                WITH q AS (
                    SELECT
                        websearch_to_tsquery('english', :raw_query) AS exact_q,
                        to_tsquery('english', :or_query) AS or_q
                )
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    d.original_filename AS document_name,
                    c.owner_id,
                    c.parent_chunk_id,
                    c.chunk_type,
                    c.evidence_type,
                    c.page_start,
                    c.page_end,
                    c.heading_path,
                    c.content,
                    c.extraction_method,
                    c.extraction_confidence,
                    c.is_approximate,
                    c.bbox_json,
                    c.metadata_json,
                    (
                        ts_rank_cd(c.search_vector, q.exact_q) * 2.0
                        + ts_rank_cd(c.search_vector, q.or_q)
                    ) AS fts_score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                CROSS JOIN q
                WHERE c.owner_id = :owner_id
                  AND d.owner_id = :owner_id
                  AND d.status = 'completed'
                  AND c.chunk_type <> 'parent'
                  AND (c.search_vector @@ q.exact_q OR c.search_vector @@ q.or_q)
                  {doc_filter_sql}
                ORDER BY fts_score DESC
                LIMIT :candidate_k
                """
            )
            fts_rows = (
                db.execute(
                    fts_sql,
                    {**base_params, "raw_query": query, "or_query": or_q},
                )
                .mappings()
                .all()
            )

        # 4. Reciprocal Rank Fusion + weighted score fusion
        w_vec = self.settings.retrieval_vector_weight
        w_fts = self.settings.retrieval_fts_weight
        k_rrf = 60.0
        max_rrf = (w_vec + w_fts) / (k_rrf + 1.0)

        merged: dict[uuid.UUID, RetrievedChunk] = {}

        for rank, row in enumerate(vec_rows, start=1):
            cid = row["chunk_id"]
            v_score = float(row["vec_score"] or 0.0)
            rrf_part = w_vec / (k_rrf + rank)
            item = RetrievedChunk(
                chunk_id=cid,
                document_id=row["document_id"],
                document_name=row["document_name"],
                owner_id=row["owner_id"],
                parent_chunk_id=row["parent_chunk_id"],
                chunk_type=row["chunk_type"],
                evidence_type=row["evidence_type"],
                page_start=int(row["page_start"]),
                page_end=int(row["page_end"]),
                heading_path=list(row["heading_path"] or []),
                content=row["content"],
                context_text=row["content"],
                extraction_method=row["extraction_method"],
                extraction_confidence=float(row["extraction_confidence"]),
                is_approximate=bool(row["is_approximate"]),
                bbox=row["bbox_json"],
                metadata=dict(row["metadata_json"] or {}),
                vector_score=round(v_score, 4),
                fts_score=0.0,
                hybrid_score=round(min(1.0, rrf_part / max_rrf), 4),
            )
            merged[cid] = item

        max_fts = max((float(r["fts_score"] or 0.0) for r in fts_rows), default=1.0) or 1.0
        for rank, row in enumerate(fts_rows, start=1):
            cid = row["chunk_id"]
            raw_fts = float(row["fts_score"] or 0.0)
            norm_fts = min(1.0, raw_fts / max_fts)
            rrf_part = w_fts / (k_rrf + rank)

            if cid in merged:
                existing = merged[cid]
                existing.fts_score = round(norm_fts, 4)
                prev_rrf = existing.hybrid_score * max_rrf
                existing.hybrid_score = round(min(1.0, (prev_rrf + rrf_part) / max_rrf), 4)
            else:
                merged[cid] = RetrievedChunk(
                    chunk_id=cid,
                    document_id=row["document_id"],
                    document_name=row["document_name"],
                    owner_id=row["owner_id"],
                    parent_chunk_id=row["parent_chunk_id"],
                    chunk_type=row["chunk_type"],
                    evidence_type=row["evidence_type"],
                    page_start=int(row["page_start"]),
                    page_end=int(row["page_end"]),
                    heading_path=list(row["heading_path"] or []),
                    content=row["content"],
                    context_text=row["content"],
                    extraction_method=row["extraction_method"],
                    extraction_confidence=float(row["extraction_confidence"]),
                    is_approximate=bool(row["is_approximate"]),
                    bbox=row["bbox_json"],
                    metadata=dict(row["metadata_json"] or {}),
                    vector_score=0.0,
                    fts_score=round(norm_fts, 4),
                    hybrid_score=round(min(1.0, rrf_part / max_rrf), 4),
                )

        # Combine RRF with raw signal boost so high-confidence vector/FTS matches rank cleanly
        for item in merged.values():
            combined = 0.55 * item.hybrid_score + 0.30 * item.vector_score + 0.15 * item.fts_score
            item.hybrid_score = round(min(1.0, combined), 4)

        ranked = sorted(merged.values(), key=lambda x: x.hybrid_score, reverse=True)[:effective_k]

        # 5. Parent-child expansion (strictly filtered by owner_id)
        if expand_parents and ranked:
            parent_ids = list(
                {item.parent_chunk_id for item in ranked if item.parent_chunk_id is not None}
            )
            if parent_ids:
                parent_rows = db.scalars(
                    select(Chunk).where(
                        Chunk.id.in_(parent_ids),
                        Chunk.owner_id == owner_id,
                    )
                ).all()
                parent_map = {p.id: p for p in parent_rows}
                for item in ranked:
                    if item.parent_chunk_id and item.parent_chunk_id in parent_map:
                        parent = parent_map[item.parent_chunk_id]
                        item.context_text = parent.content
                        item.page_start = min(item.page_start, int(parent.page_start))
                        item.page_end = max(item.page_end, int(parent.page_end))

        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return RetrievalResult(
            query=query,
            items=ranked,
            stats={
                "vector_candidates": len(vec_rows),
                "fts_candidates": len(fts_rows),
                "merged_returned": len(ranked),
                "embed_ms": embed_ms,
                "total_retrieval_ms": total_ms,
            },
        )
