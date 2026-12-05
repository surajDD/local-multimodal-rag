"""Phase 5 tests: chunking strategies, runtime embedding verification, and pgvector storage."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from Chunking.strategies import MultimodalChunker
from Core.config import Settings, get_settings
from Core.exceptions import DimensionMismatchError
from Database.models import Chunk, EmbeddingRecord
from Database.session import session_scope
from Embedding.service import EmbeddingService
from Ingestion.models import (
    ExtractedBlock,
    ExtractedDocument,
    ExtractedPage,
    ExtractedTable,
    ExtractedVisual,
)
from Tests.test_phase4_ingestion import _make_text_and_table_pdf
from Workers.celery_app import celery_app


def _build_synthetic_extracted_doc() -> ExtractedDocument:
    doc_id = uuid.uuid4()
    owner_id = uuid.uuid4()
    long_paras = [
        ExtractedBlock(
            page_number=1,
            block_index=i,
            block_type="paragraph",
            text=(
                f"Paragraph {i}: Local multimodal retrieval combines dense semantic vectors "
                f"with PostgreSQL full-text search rankings. Hardware memory efficiency on "
                f"Apple Silicon requires sequential model lifecycles and bounded context windows. "
            ) * 8,
            heading_path=["Architecture", "Retrieval Design"],
        )
        for i in range(6)
    ]

    giant_rows = [[f"Item-{r}", f"{r * 10} units", f"${r * 2.5:.2f}"] for r in range(1, 70)]
    md_lines = [
        "| Item | Quantity | Cost |",
        "| --- | --- | --- |",
        *[f"| {r[0]} | {r[1]} | {r[2]} |" for r in giant_rows],
    ]
    giant_table = ExtractedTable(
        page_number=2,
        table_index=0,
        headers=["Item", "Quantity", "Cost"],
        rows=giant_rows,
        markdown="\n".join(md_lines),
        heading_path=["Appendix", "Inventory"],
        caption="Full Inventory Schedule",
    )

    chart_vis = ExtractedVisual(
        page_number=2,
        visual_index=0,
        visual_kind="chart",
        image_path="tenants/u/documents/d/figures/p0002_fig000.png",
        caption="Figure 2: Quarterly Latency",
        surrounding_text="Latency improved every quarter in 2026.",
        heading_path=["Benchmarks"],
        ocr_text="Q1 120ms Q2 95ms",
        chart_title="Quarterly Query Latency",
        legend_items=["p50", "p95"],
        axis_labels={"x": "Quarter", "y": "Milliseconds"},
        units="ms",
        data_points=[{"label": "Q1", "value": "120", "approximate": False}],
        summary_text="p50 latency dropped from 120ms to 95ms.",
        is_approximate=False,
        extraction_method="vision_multimodal_qwen3.5",
        extraction_confidence=0.88,
    )

    img_vis = ExtractedVisual(
        page_number=2,
        visual_index=1,
        visual_kind="image",
        image_path="tenants/u/documents/d/figures/p0002_fig001.png",
        caption="Figure 3: Rack Layout",
        surrounding_text="Mac Studio cluster rack.",
        heading_path=["Hardware"],
        ocr_text="NODE-01",
        summary_text="Photograph of local inference workstation.",
        is_approximate=False,
        extraction_method="pymupdf_image",
        extraction_confidence=0.82,
    )

    return ExtractedDocument(
        document_id=doc_id,
        owner_id=owner_id,
        original_filename="spec.pdf",
        page_count=2,
        pages=[
            ExtractedPage(
                page_number=1,
                is_scanned=False,
                extraction_method="docling_text",
                extraction_confidence=0.95,
                raw_text="page1",
                blocks=long_paras,
            ),
            ExtractedPage(
                page_number=2,
                is_scanned=False,
                extraction_method="docling_text",
                extraction_confidence=0.95,
                raw_text="page2",
                tables=[giant_table],
                visuals=[chart_vis, img_vis],
            ),
        ],
    )


@pytest.mark.unit
def test_parent_child_normal_semantic_table_chart_image_chunking() -> None:
    cfg = Settings(
        parent_chunk_min_tokens=400,
        parent_chunk_max_tokens=900,
        child_chunk_min_tokens=150,
        child_chunk_max_tokens=320,
        normal_chunk_min_tokens=350,
        normal_chunk_max_tokens=600,
        chunk_overlap_tokens=60,
    )
    doc = _build_synthetic_extracted_doc()
    chunker = MultimodalChunker(cfg)

    # 1. Parent-child + Table + Chart + Image
    pc_chunks = chunker.chunk_document(doc, strategy="parent_child")
    parents = [c for c in pc_chunks if c.chunk_type == "parent"]
    children = [c for c in pc_chunks if c.chunk_type == "child"]
    tables = [c for c in pc_chunks if c.chunk_type == "table"]
    charts = [c for c in pc_chunks if c.chunk_type == "chart"]
    images = [c for c in pc_chunks if c.chunk_type == "image_context"]

    assert len(parents) >= 1
    assert len(children) >= len(parents)
    parent_ids = {p.chunk_id for p in parents}
    for ch in children:
        assert ch.parent_chunk_id in parent_ids
        assert ch.is_embeddable is True
    for p in parents:
        assert p.is_embeddable is False

    # Oversized table split strictly by rows, repeating header on every piece!
    assert len(tables) >= 2
    for t in tables:
        assert "| Item | Quantity | Cost |" in t.content
        assert t.evidence_type == "table"

    assert len(charts) == 1
    assert "Quarterly Query Latency" in charts[0].content
    assert "ms" in charts[0].content

    assert len(images) == 1
    assert "Rack Layout" in images[0].content

    # 2. Normal and Semantic strategies
    norm_chunks = chunker.chunk_document(doc, strategy="normal")
    assert any(c.chunk_type == "normal" for c in norm_chunks)

    sem_chunks = chunker.chunk_document(doc, strategy="semantic")
    assert any(c.chunk_type == "normal" and c.metadata.get("strategy") == "semantic" for c in sem_chunks)


@pytest.mark.integration
def test_embedding_service_verifies_runtime_dimension() -> None:
    svc = EmbeddingService(Settings(embedding_expected_dimension=1024))
    dim = svc.verify_runtime_dimension()
    assert dim == 1024

    vecs, out_dim = svc.embed_texts(["Apple Silicon M1 unified memory RAG"])
    assert out_dim == 1024
    assert len(vecs) == 1
    assert len(vecs[0]) == 1024

    # Mismatch expectation must raise DimensionMismatchError, never silently insert
    bad_svc = EmbeddingService(Settings(embedding_expected_dimension=768))
    with pytest.raises(DimensionMismatchError):
        bad_svc.verify_runtime_dimension()


@pytest.mark.integration
@pytest.mark.slow
def test_upload_pipeline_stores_chunks_fts_and_pgvector_embeddings(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("ENABLE_VISION_CHART_EXTRACTION", "false")
    get_settings.cache_clear()
    prev_eager = celery_app.conf.task_always_eager
    celery_app.conf.task_always_eager = True
    try:
        signup = client.post(
            "/api/v1/auth/signup",
            json={"email": "phase5@example.com", "password": "StrongPassword123!"},
        )
        token = signup.json()["access_token"]

        pdf_file = tmp_path / "phase5_table.pdf"
        _make_text_and_table_pdf(pdf_file)
        resp = client.post(
            "/api/v1/documents/upload",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": ("phase5_table.pdf", pdf_file.read_bytes(), "application/pdf")},
        )
        assert resp.status_code == 202, resp.text
        doc_id = uuid.UUID(resp.json()["document_id"])

        with session_scope() as db:
            chunks = list(
                db.scalars(select(Chunk).where(Chunk.document_id == doc_id)).all()
            )
            embs = list(
                db.scalars(select(EmbeddingRecord).where(EmbeddingRecord.document_id == doc_id)).all()
            )
            assert len(chunks) >= 2
            assert any(c.chunk_type == "table" for c in chunks)
            embeddable_count = sum(1 for c in chunks if c.chunk_type != "parent")
            assert len(embs) == embeddable_count
            assert all(e.dimension == 1024 for e in embs)
    finally:
        celery_app.conf.task_always_eager = prev_eager
        get_settings.cache_clear()
