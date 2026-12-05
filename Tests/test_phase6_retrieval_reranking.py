"""Phase 6 tests: hybrid pgvector+FTS retrieval, parent-child expansion, tenant filtering, and verified reranking."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from Core.config import Settings, get_settings
from Database.session import session_scope
from Reranking.reranker import (
    OllamaQwen3RerankerAdapter,
    RerankerUnavailableError,
    TransformersMiniLMFallbackAdapter,
    TransformersQwen3RerankerAdapter,
    VerifiedRerankerService,
)
from Retrieval.hybrid import HybridRetriever, RetrievedChunk
from Tests.test_phase4_ingestion import _make_text_and_table_pdf
from Workers.celery_app import celery_app


def _make_candidate(text: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_name="doc.pdf",
        owner_id=uuid.uuid4(),
        parent_chunk_id=None,
        chunk_type="normal",
        evidence_type="text",
        page_start=1,
        page_end=1,
        heading_path=["Overview"],
        content=text,
        context_text=text,
        extraction_method="docling_text",
        extraction_confidence=0.95,
        is_approximate=False,
        bbox=None,
        metadata={},
        hybrid_score=score,
    )


@pytest.mark.integration
def test_ollama_reranker_adapter_detects_degenerate_logits() -> None:
    adapter = OllamaQwen3RerankerAdapter()
    with pytest.raises(RerankerUnavailableError):
        adapter.score_pairs(
            "What is the capital of France?",
            ["Paris is the capital of France.", "Bananas are yellow fruits."],
        )


@pytest.mark.integration
@pytest.mark.slow
def test_verified_reranker_orders_relevant_above_irrelevant() -> None:
    svc = VerifiedRerankerService(Settings(reranker_backend="auto"))
    c_irrel = _make_candidate("Bananas are yellow curved tropical fruits rich in potassium.", 0.9)
    c_rel = _make_candidate(
        "Acme Robotics achieved record annual recurring revenue of $12.5M in FY2026.", 0.2
    )
    c_semi = _make_candidate("Robotics companies operate across North America.", 0.5)

    out = svc.rerank(
        "What was Acme Robotics annual recurring revenue in FY2026?",
        [c_irrel, c_semi, c_rel],
        top_k=3,
    )
    assert out.backend_used in {"transformers_qwen3", "transformers_minilm"}
    assert out.items[0].chunk_id == c_rel.chunk_id
    assert out.items[0].rerank_score is not None
    assert out.items[-1].rerank_score is not None
    assert out.items[0].rerank_score > out.items[-1].rerank_score + 0.15


@pytest.mark.integration
@pytest.mark.slow
def test_minilm_fallback_reranker_scores_and_orders() -> None:
    adapter = TransformersMiniLMFallbackAdapter()
    scores = adapter.score_pairs(
        "What is the warehouse battery count?",
        [
            "Verified battery stock count is 412 units in warehouse WH-9042.",
            "The quarterly board meeting took place on Tuesday morning.",
        ],
    )
    adapter.unload()
    assert len(scores) == 2
    assert scores[0] > scores[1] + 0.2


@pytest.mark.integration
@pytest.mark.slow
def test_hybrid_retrieval_parent_expansion_and_tenant_isolation(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("ENABLE_VISION_CHART_EXTRACTION", "false")
    get_settings.cache_clear()
    prev_eager = celery_app.conf.task_always_eager
    celery_app.conf.task_always_eager = True
    try:
        s_a = client.post(
            "/api/v1/auth/signup",
            json={"email": "ret_a@example.com", "password": "StrongPassword123!"},
        )
        token_a = s_a.json()["access_token"]
        owner_a = uuid.UUID(s_a.json()["user"]["id"])

        s_b = client.post(
            "/api/v1/auth/signup",
            json={"email": "ret_b@example.com", "password": "StrongPassword123!"},
        )
        owner_b = uuid.UUID(s_b.json()["user"]["id"])

        pdf_file = tmp_path / "acme.pdf"
        _make_text_and_table_pdf(pdf_file)
        up = client.post(
            "/api/v1/documents/upload",
            headers={"Authorization": f"Bearer {token_a}"},
            files={"file": ("acme.pdf", pdf_file.read_bytes(), "application/pdf")},
        )
        assert up.status_code == 202
        doc_a_id = uuid.UUID(up.json()["document_id"])

        retriever = HybridRetriever()
        with session_scope() as db:
            res_a = retriever.retrieve(
                db,
                owner_id=owner_a,
                query="What was Acme Robotics revenue in Q3 2026?",
                document_ids=[doc_a_id],
                top_k=5,
            )
            assert len(res_a.items) >= 1
            assert any("12.5M" in x.context_text or "3.4M" in x.content for x in res_a.items)
            assert res_a.stats["vector_candidates"] >= 1
            assert res_a.stats["fts_candidates"] >= 1

            # Tenant isolation: User B querying User A's document_id gets zero results
            res_b = retriever.retrieve(
                db,
                owner_id=owner_b,
                query="What was Acme Robotics revenue in Q3 2026?",
                document_ids=[doc_a_id],
                top_k=5,
            )
            assert res_b.items == []
    finally:
        celery_app.conf.task_always_eager = prev_eager
        get_settings.cache_clear()
