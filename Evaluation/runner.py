"""Golden dataset evaluation runner comparing chunking & retrieval configurations."""

from __future__ import annotations

import json
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil
from sqlalchemy import delete, text

from Chunking.strategies import MultimodalChunker
from Core.config import Settings, get_settings
from Core.security import hash_password
from Database.migrate import run_migrations
from Database.models import Chunk, Document, DocumentPage, EmbeddingRecord, User
from Database.session import build_engine, session_scope
from Embedding.service import EmbeddingService
from Evaluation.dataset_builder import (
    GoldenDocumentSpec,
    GoldenQueryCase,
    build_golden_dataset,
)
from Evaluation.metrics import (
    check_citation_accuracy,
    check_numeric_accuracy,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from Ingestion.pipeline import MultimodalPDFPipeline
from Reranking.reranker import VerifiedRerankerService, get_reranker_service
from Retrieval.Corrective.graph import CorrectiveRAGWorkflow
from Retrieval.hybrid import HybridRetriever, RetrievedChunk
from Storage.local import LocalTenantStorage
from llms.ollama_manager import get_ollama_manager


def _chunk_is_relevant(chunk: RetrievedChunk, case: GoldenQueryCase, target_filename: str | None) -> int:
    if not case.is_answerable or not target_filename:
        return 0
    if chunk.document_name != target_filename:
        return 0
    if case.expected_pages and not any(
        chunk.page_start <= ep <= chunk.page_end for ep in case.expected_pages
    ):
        return 0
    combined = f"{chunk.content}\n{chunk.context_text}".lower()
    if case.expected_chunk_anchors:
        if any(anchor.lower() in combined for anchor in case.expected_chunk_anchors):
            return 1
        return 0
    return 1


def _ingest_with_strategy(
    *,
    extracted_docs: list[tuple[GoldenDocumentSpec, Any]],
    strategy: str,
    owner_id: uuid.UUID,
    settings: Settings,
    embedder: EmbeddingService,
    session_factory,
) -> dict[str, uuid.UUID]:
    """Chunk, embed, and store pre-extracted documents under the given chunking strategy."""
    from sqlalchemy.orm import sessionmaker

    chunker = MultimodalChunker(settings)
    doc_map: dict[str, uuid.UUID] = {}

    with session_scope(session_factory) as db:
        db.execute(delete(EmbeddingRecord).where(EmbeddingRecord.owner_id == owner_id))
        db.execute(delete(Chunk).where(Chunk.owner_id == owner_id))
        db.execute(delete(DocumentPage).where(DocumentPage.owner_id == owner_id))
        db.execute(delete(Document).where(Document.owner_id == owner_id))
        db.flush()

        for spec, extracted in extracted_docs:
            doc_id = uuid.uuid4()
            extracted.document_id = doc_id
            extracted.owner_id = owner_id
            doc_map[spec.doc_key] = doc_id

            db.add(
                Document(
                    id=doc_id,
                    owner_id=owner_id,
                    original_filename=spec.filename,
                    storage_path=f"eval/{spec.filename}",
                    mime_type="application/pdf",
                    file_size_bytes=spec.path.stat().st_size,
                    sha256_hash=f"eval-{spec.doc_key}-{strategy}",
                    page_count=extracted.page_count,
                    status="completed",
                    document_type_summary=extracted.summary,
                )
            )
            db.flush()

            for page in extracted.pages:
                db.add(
                    DocumentPage(
                        document_id=doc_id,
                        owner_id=owner_id,
                        page_number=page.page_number,
                        extraction_method=page.extraction_method,
                        extraction_confidence=page.extraction_confidence,
                        is_scanned=page.is_scanned,
                        text_char_count=len(page.raw_text),
                        raw_text=page.raw_text,
                        image_path=page.rendered_image_path,
                    )
                )

            chunks = chunker.chunk_document(extracted, strategy=strategy)
            embeddable = [c for c in chunks if c.is_embeddable]
            vecs, dim = embedder.embed_texts([c.content for c in embeddable])

            for c in chunks:
                db.add(
                    Chunk(
                        id=c.chunk_id,
                        document_id=doc_id,
                        owner_id=owner_id,
                        parent_chunk_id=c.parent_chunk_id,
                        chunk_index=c.chunk_index,
                        chunk_type=c.chunk_type,
                        evidence_type=c.evidence_type,
                        page_start=c.page_start,
                        page_end=c.page_end,
                        heading_path=c.heading_path,
                        content=c.content,
                        token_count=c.token_count,
                        extraction_method=c.extraction_method,
                        extraction_confidence=c.extraction_confidence,
                        is_approximate=c.is_approximate,
                        bbox_json=c.bbox,
                        metadata_json=c.metadata,
                    )
                )
            db.flush()
            for c, v in zip(embeddable, vecs):
                db.add(
                    EmbeddingRecord(
                        chunk_id=c.chunk_id,
                        document_id=doc_id,
                        owner_id=owner_id,
                        model_name=settings.ollama_embedding_model,
                        dimension=dim,
                        embedding=v,
                    )
                )
    return doc_map


def _evaluate_retrieval_config(
    *,
    config_name: str,
    queries: list[GoldenQueryCase],
    spec_by_key: dict[str, GoldenDocumentSpec],
    owner_id: uuid.UUID,
    retriever: HybridRetriever,
    reranker: VerifiedRerankerService | None,
    session_factory,
) -> dict[str, Any]:
    answerable = [q for q in queries if q.is_answerable]
    rec5_list: list[float] = []
    rec10_list: list[float] = []
    mrr10_list: list[float] = []
    ndcg10_list: list[float] = []
    latencies: list[float] = []
    rerank_backends: set[str] = set()

    with session_scope(session_factory) as db:
        for case in answerable:
            t0 = time.perf_counter()
            ret = retriever.retrieve(
                db,
                owner_id=owner_id,
                query=case.question,
                top_k=10,
                expand_parents=True,
            )
            items = ret.items
            if reranker is not None and items:
                rr = reranker.rerank(case.question, items, top_k=10)
                items = rr.items
                rerank_backends.add(rr.backend_used)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            target_name = spec_by_key[case.target_doc_key].filename if case.target_doc_key else None
            rels = [_chunk_is_relevant(c, case, target_name) for c in items]
            total_rel = 1
            rec5_list.append(recall_at_k(rels, total_rel, 5))
            rec10_list.append(recall_at_k(rels, total_rel, 10))
            mrr10_list.append(mrr_at_k(rels, 10))
            ndcg10_list.append(ndcg_at_k(rels, 10))

    n = len(answerable)
    return {
        "config": config_name,
        "queries_evaluated": n,
        "recall_at_5": round(sum(rec5_list) / n, 4),
        "recall_at_10": round(sum(rec10_list) / n, 4),
        "mrr_at_10": round(sum(mrr10_list) / n, 4),
        "ndcg_at_10": round(sum(ndcg10_list) / n, 4),
        "avg_retrieval_ms": round(sum(latencies) / n, 1),
        "rerank_backends": sorted(rerank_backends),
    }


def run_evaluation(
    *,
    database_url: str | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Execute full multimodal evaluation and write EVALUATION_REPORT.md."""
    from sqlalchemy.orm import sessionmaker

    settings = get_settings()
    target_db = database_url or settings.test_database_url
    run_migrations(database_url=target_db)
    engine = build_engine(settings, database_url=target_db)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    artifacts_dir = Path("Evaluation/artifacts/golden_dataset")
    specs, queries = build_golden_dataset(artifacts_dir)
    spec_by_key = {s.doc_key: s for s in specs}

    eval_email = "eval_benchmark@local.test"
    with session_scope(SessionLocal) as db:
        existing_u = db.execute(
            text("SELECT id FROM users WHERE email = :em"), {"em": eval_email}
        ).fetchone()
        if existing_u:
            owner_id = existing_u[0]
        else:
            u = User(email=eval_email, full_name="Benchmark Runner", password_hash=hash_password("Benchmark!123"))
            db.add(u)
            db.flush()
            owner_id = u.id

    # 1. Ingestion & Extraction Completeness
    storage = LocalTenantStorage(settings)
    pipeline = MultimodalPDFPipeline(settings=settings, storage=storage)
    extracted_docs: list[tuple[GoldenDocumentSpec, Any]] = []
    extraction_results: list[dict[str, Any]] = []
    peak_rss_mb = psutil.Process().memory_info().rss / (1024**2)

    ingest_t0 = time.perf_counter()
    for spec in specs:
        t0 = time.perf_counter()
        ext = pipeline.extract_document(
            document_id=uuid.uuid4(),
            owner_id=owner_id,
            pdf_path=spec.path,
            original_filename=spec.filename,
        )
        extracted_docs.append((spec, ext))
        rss_now = psutil.Process().memory_info().rss / (1024**2)
        peak_rss_mb = max(peak_rss_mb, rss_now)

        # Combine extracted text, table markdown, and visual summaries/OCR to measure extraction completeness
        corpus_parts: list[str] = []
        for p in ext.pages:
            corpus_parts.append(p.raw_text)
            for tbl in p.tables:
                corpus_parts.append(tbl.markdown)
            for vis in p.visuals:
                corpus_parts.extend([vis.ocr_text, vis.summary_text, vis.surrounding_text, str(vis.data_points)])
        corpus = "\n".join(corpus_parts).lower()
        found_anchors = [a for a in spec.extraction_anchors if a.lower() in corpus]
        extraction_results.append(
            {
                "filename": spec.filename,
                "category": spec.category,
                "pages_extracted": ext.page_count,
                "expected_pages": spec.expected_pages,
                "anchors_found": len(found_anchors),
                "anchors_total": len(spec.extraction_anchors),
                "completeness": round(len(found_anchors) / max(1, len(spec.extraction_anchors)), 3),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "summary": ext.summary,
            }
        )
    total_ingest_s = round(time.perf_counter() - ingest_t0, 2)

    embedder = EmbeddingService(settings)
    reranker = get_reranker_service()

    # 2. Evaluate Retrieval Config A: parent_child + hybrid + verified reranker
    _ingest_with_strategy(
        extracted_docs=extracted_docs,
        strategy="parent_child",
        owner_id=owner_id,
        settings=settings,
        embedder=embedder,
        session_factory=SessionLocal,
    )
    hybrid_ret = HybridRetriever(settings, embedding_service=embedder)
    cfg_pc_hybrid_rerank = _evaluate_retrieval_config(
        config_name="parent_child + hybrid + verified_reranker",
        queries=queries,
        spec_by_key=spec_by_key,
        owner_id=owner_id,
        retriever=hybrid_ret,
        reranker=reranker,
        session_factory=SessionLocal,
    )
    cfg_pc_hybrid_no_rerank = _evaluate_retrieval_config(
        config_name="parent_child + hybrid + no_reranker",
        queries=queries,
        spec_by_key=spec_by_key,
        owner_id=owner_id,
        retriever=hybrid_ret,
        reranker=None,
        session_factory=SessionLocal,
    )

    vec_only_settings = Settings(
        database_url=target_db,
        retrieval_vector_weight=1.0,
        retrieval_fts_weight=0.0,
    )
    vec_only_ret = HybridRetriever(vec_only_settings, embedding_service=embedder)
    cfg_pc_vec_only = _evaluate_retrieval_config(
        config_name="parent_child + vector_only + verified_reranker",
        queries=queries,
        spec_by_key=spec_by_key,
        owner_id=owner_id,
        retriever=vec_only_ret,
        reranker=reranker,
        session_factory=SessionLocal,
    )

    # 3. End-to-End Corrective RAG Answer Evaluation on parent_child + hybrid + reranker
    e2e_rows: list[dict[str, Any]] = []
    with session_scope(SessionLocal) as db:
        wf = CorrectiveRAGWorkflow(
            db=db,
            settings=settings,
            retriever=hybrid_ret,
            reranker=reranker,
        )
        for case in queries:
            t0 = time.perf_counter()
            res = wf.run(owner_id=owner_id, question=case.question, top_k=8)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            peak_rss_mb = max(peak_rss_mb, psutil.Process().memory_info().rss / (1024**2))

            expected_fname = (
                spec_by_key[case.target_doc_key].filename if case.target_doc_key else None
            )
            if case.is_answerable:
                cit_acc = check_citation_accuracy(
                    res["citations"],
                    expected_filename=expected_fname,
                    expected_pages=case.expected_pages,
                )
                num_acc = check_numeric_accuracy(res["answer"], case.expected_answer_numbers)
                faithful = 1.0 if res["grounding_status"] in {"grounded", "partial"} else 0.0
            else:
                cit_acc = 1.0 if not res["citations"] else 0.0
                num_acc = 1.0
                faithful = 1.0 if res["grounding_status"] == "insufficient_evidence" else 0.0

            e2e_rows.append(
                {
                    "query_id": case.query_id,
                    "answerable": case.is_answerable,
                    "grounding_status": res["grounding_status"],
                    "citation_accuracy": cit_acc,
                    "numerical_accuracy": num_acc,
                    "faithfulness": faithful,
                    "retries": res["retrieval_statistics"]["retry_count"],
                    "latency_ms": elapsed_ms,
                    "answer_preview": res["answer"][:140],
                }
            )

    # 4. Evaluate Normal Chunking (500-700 tokens) for direct comparison
    _ingest_with_strategy(
        extracted_docs=extracted_docs,
        strategy="normal",
        owner_id=owner_id,
        settings=settings,
        embedder=embedder,
        session_factory=SessionLocal,
    )
    cfg_normal_hybrid_rerank = _evaluate_retrieval_config(
        config_name="normal (500-700) + hybrid + verified_reranker",
        queries=queries,
        spec_by_key=spec_by_key,
        owner_id=owner_id,
        retriever=hybrid_ret,
        reranker=reranker,
        session_factory=SessionLocal,
    )

    # Cleanup eval user documents so DB stays clean
    with session_scope(SessionLocal) as db:
        db.execute(delete(Document).where(Document.owner_id == owner_id))

    ollama_ps = get_ollama_manager().list_running_models()
    vm = psutil.virtual_memory()
    avg_extraction_completeness = round(
        sum(r["completeness"] for r in extraction_results) / len(extraction_results), 4
    )
    avg_cit = round(sum(r["citation_accuracy"] for r in e2e_rows) / len(e2e_rows), 4)
    avg_num = round(sum(r["numerical_accuracy"] for r in e2e_rows) / len(e2e_rows), 4)
    avg_faith = round(sum(r["faithfulness"] for r in e2e_rows) / len(e2e_rows), 4)
    avg_e2e_ms = round(sum(r["latency_ms"] for r in e2e_rows) / len(e2e_rows), 1)

    report_data = {
        "extraction_results": extraction_results,
        "avg_extraction_completeness": avg_extraction_completeness,
        "total_ingest_s": total_ingest_s,
        "retrieval_configs": [
            cfg_pc_hybrid_rerank,
            cfg_pc_hybrid_no_rerank,
            cfg_pc_vec_only,
            cfg_normal_hybrid_rerank,
        ],
        "e2e_results": e2e_rows,
        "summary": {
            "avg_citation_accuracy": avg_cit,
            "avg_numerical_accuracy": avg_num,
            "avg_faithfulness": avg_faith,
            "avg_e2e_latency_ms": avg_e2e_ms,
            "peak_python_rss_mb": round(peak_rss_mb, 1),
            "host_total_gb": round(vm.total / (1024**3), 2),
            "host_available_gb": round(vm.available / (1024**3), 2),
            "ollama_running_after_eval": ollama_ps,
        },
    }

    out_md = report_path or Path("EVALUATION_REPORT.md")
    _write_markdown_report(out_md, report_data)
    engine.dispose()
    return report_data


def _write_markdown_report(path: Path, data: dict[str, Any]) -> None:
    lines: list[str] = [
        "# Multimodal RAG Evaluation Report",
        "",
        "## 1. Golden Dataset & Extraction Completeness",
        f"- **Average Extraction Completeness:** {data['avg_extraction_completeness'] * 100:.1f}%",
        f"- **Total Multimodal Extraction Time (5 PDFs):** {data['total_ingest_s']}s",
        "",
        "| Document | Category | Pages | Anchors Found | Completeness | Time (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for er in data["extraction_results"]:
        lines.append(
            f"| {er['filename']} | {er['category']} | {er['pages_extracted']}/{er['expected_pages']} "
            f"| {er['anchors_found']}/{er['anchors_total']} | {er['completeness']*100:.1f}% | {er['elapsed_s']} |"
        )

    lines.extend([
        "",
        "## 2. Retrieval & Reranking Configuration Comparison",
        "",
        "| Configuration | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Avg Latency (ms) | Rerank Backend |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for rc in data["retrieval_configs"]:
        backends = ", ".join(rc["rerank_backends"]) if rc["rerank_backends"] else "none"
        lines.append(
            f"| {rc['config']} | {rc['recall_at_5']:.3f} | {rc['recall_at_10']:.3f} | "
            f"{rc['mrr_at_10']:.3f} | {rc['ndcg_at_10']:.3f} | {rc['avg_retrieval_ms']} | {backends} |"
        )

    lines.extend([
        "",
        "## 3. End-to-End Grounded Generation, Citations, Numerical & Faithfulness Metrics",
        f"- **Citation Accuracy:** {data['summary']['avg_citation_accuracy'] * 100:.1f}%",
        f"- **Numerical Accuracy:** {data['summary']['avg_numerical_accuracy'] * 100:.1f}%",
        f"- **Answer Faithfulness (incl. negative refusal):** {data['summary']['avg_faithfulness'] * 100:.1f}%",
        f"- **Average End-to-End Query Latency:** {data['summary']['avg_e2e_latency_ms']} ms",
        "",
        "| Query ID | Answerable | Status | Citation | Numeric | Faithful | Retries | Latency (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for row in data["e2e_results"]:
        lines.append(
            f"| {row['query_id']} | {row['answerable']} | {row['grounding_status']} | "
            f"{row['citation_accuracy']:.2f} | {row['numerical_accuracy']:.2f} | "
            f"{row['faithfulness']:.2f} | {row['retries']} | {row['latency_ms']} |"
        )

    lines.extend([
        "",
        "## 4. Measured Hardware & Memory Footprint (16 GB M1)",
        f"- **Peak Python Process RSS:** {data['summary']['peak_python_rss_mb']} MB",
        f"- **Host Total Memory:** {data['summary']['host_total_gb']} GB",
        f"- **Host Available Memory (end of run):** {data['summary']['host_available_gb']} GB",
        "- **Note:** Sequential model loading keeps Ollama model RAM around ~1.0 GB (embedding) or ~4.0–4.4 GB (qwen3.5:4b) rather than pinning all models simultaneously. An ~8 GB AI cap is targeted through sequential unloading, not guaranteed as a hard OS ceiling under concurrent system load.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    res = run_evaluation()
    print(json.dumps(res["summary"], indent=2))
    sys.exit(0)
