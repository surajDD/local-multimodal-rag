"""Tests for general PDF/chart robustness, top_k=1 retrieval, POST tuning params, and DOCX/XLSX/XLS."""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace

import docx
import openpyxl
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from Chunking.strategies import MultimodalChunker
from Core.config import Settings, get_settings
from Core.exceptions import ValidationError
from Core.security import sanitize_filename
from Database.models import Chunk
from Database.session import session_scope
from Guardrails.guardrail_service import GuardrailService
from Ingestion.models import ExtractedBlock, ExtractedDocument, ExtractedPage
from Ingestion.multimodal import MultimodalVisualAnalyzer, _salvage_vision_json
from Ingestion.validators import validate_document_bytes
from Reranking.reranker import RerankOutput
from Retrieval.Corrective.graph import CorrectiveRAGWorkflow
from Retrieval.hybrid import RetrievalResult, RetrievedChunk
from Workers.celery_app import celery_app


def _make_docx_bytes() -> bytes:
    d = docx.Document()
    d.add_heading("Orion Operations Handbook", level=0)
    d.add_heading("1. Overview", level=1)
    d.add_paragraph(
        "Orion Aerospace operates local wind-tunnel telemetry clusters in Pune. "
        "Scheduled maintenance occurs every 90 days with target uptime 99.95%."
    )
    tbl = d.add_table(rows=3, cols=2)
    tbl.cell(0, 0).text = "Metric"
    tbl.cell(0, 1).text = "Target"
    tbl.cell(1, 0).text = "P95 Latency"
    tbl.cell(1, 1).text = "140 ms"
    tbl.cell(2, 0).text = "Error Budget"
    tbl.cell(2, 1).text = "0.05%"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Revenue2026"
    ws.append(["Annual Regional Summary", "", ""])
    ws.append(["Region", "Revenue_INR_Cr", "Growth_Pct"])
    ws.append(["West", 412.5, 14.2])
    ws.append(["South", 388.0, 11.8])
    ws2 = wb.create_sheet("Headcount")
    ws2.append(["Department", "Employees"])
    ws2.append(["Engineering", 240])
    ws2.append(["Operations", 85])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _make_spreadsheetml_xls_bytes() -> bytes:
    xml_doc = """<?xml version="1.0"?>
<?mso-application progid="Excel.Sheet"?>
<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet"
 xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">
 <Worksheet ss:Name="Inventory">
  <Table>
   <Row><Cell><Data ss:Type="String">SKU</Data></Cell><Cell><Data ss:Type="String">Warehouse</Data></Cell><Cell><Data ss:Type="String">Units</Data></Cell></Row>
   <Row><Cell><Data ss:Type="String">BAT-900</Data></Cell><Cell><Data ss:Type="String">Mumbai-Hub</Data></Cell><Cell><Data ss:Type="Number">1250</Data></Cell></Row>
  </Table>
 </Worksheet>
</Workbook>
"""
    return xml_doc.encode("utf-8")


@pytest.mark.unit
def test_multiformat_filename_and_validators(tmp_path: Path) -> None:
    assert sanitize_filename("../../secret/Budget (Q4).xlsx") == "Budget_Q4.xlsx"
    assert sanitize_filename("policy v2.DOCX") == "policy_v2.docx"
    assert sanitize_filename("ledger.xls") == "ledger.xls"

    docx_bytes = _make_docx_bytes()
    v_docx = validate_document_bytes(
        content=docx_bytes,
        filename="ops.docx",
        declared_mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert v_docx.file_format == "docx"
    assert v_docx.page_count >= 1

    xlsx_bytes = _make_xlsx_bytes()
    v_xlsx = validate_document_bytes(
        content=xlsx_bytes,
        filename="fin.xlsx",
        declared_mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    assert v_xlsx.file_format == "xlsx"
    assert v_xlsx.page_count == 2

    xls_bytes = _make_spreadsheetml_xls_bytes()
    v_xls = validate_document_bytes(
        content=xls_bytes,
        filename="legacy.xls",
        declared_mime_type="application/vnd.ms-excel",
    )
    assert v_xls.file_format == "xls"
    assert v_xls.page_count == 1

    # Extension spoofing must fail
    with pytest.raises(ValidationError):
        validate_document_bytes(
            content=docx_bytes,
            filename="spoofed.pdf",
            declared_mime_type="application/pdf",
        )

    # Macro-enabled DOCX containing vbaProject.bin must be blocked by Guardrails
    macro_buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zin, zipfile.ZipFile(
        macro_buf, "w"
    ) as zout:
        for item in zin.infolist():
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("word/vbaProject.bin", b"FAKE_VBA_MACRO")
    guard = GuardrailService(Settings(guardrail_log_dir=tmp_path / "logs", guardrail_audit_db_enabled=False))
    with pytest.raises(ValidationError):
        guard.validate_document_upload_security(
            owner_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            content=macro_buf.getvalue(),
            file_format="docx",
        )


@pytest.mark.unit
def test_salvage_truncated_vision_chart_json() -> None:
    truncated = (
        '{\n'
        '  "visual_kind": "chart",\n'
        '  "chart_title": "Annual GDP Estimates and Growth Rates",\n'
        '  "legend_items": ["GDP Levels", "GDP Growth"],\n'
        '  "axis_labels": {"x": "Fiscal Year", "y": "Rate (%)"},\n'
        '  "units": "%",\n'
        '  "data_points": [\n'
        '    {"label": "2019-20", "value": "3.9", "approximate": false},\n'
        '    {"label": "2020-21", "value": "-5.8", "approximate": false},\n'
        '    {"label": "2021-22", "value": "9.7'
    )
    parsed = _salvage_vision_json(truncated)
    assert parsed is not None
    norm = MultimodalVisualAnalyzer._normalize_vision_output(
        parsed,
        heuristic_kind="docling_picture",
        ocr_text="",
        caption=None,
    )
    assert norm["visual_kind"] == "chart"
    assert norm["chart_title"] == "Annual GDP Estimates and Growth Rates"
    assert len(norm["data_points"]) == 2
    assert any(
        dp.get("label") == "2020-21" and dp.get("value") == "-5.8"
        for dp in norm["data_points"]
    )
    assert "-5.8" in norm["summary_text"]


@pytest.mark.unit
def test_chunker_merges_micro_headings_and_groups_short_sections() -> None:
    doc = ExtractedDocument(
        document_id=uuid.uuid4(),
        owner_id=uuid.uuid4(),
        original_filename="story.pdf",
        page_count=1,
        pages=[
            ExtractedPage(
                page_number=1,
                is_scanned=False,
                extraction_method="docling_text",
                extraction_confidence=0.95,
                raw_text="Title and chapters",
                blocks=[
                    ExtractedBlock(
                        page_number=1,
                        block_index=0,
                        block_type="heading",
                        text="Pip and the Secret of the Sky",
                        heading_path=["Pip and the Secret of the Sky"],
                    ),
                    ExtractedBlock(
                        page_number=1,
                        block_index=1,
                        block_type="paragraph",
                        text="Chapter 1 describes Pip the red squirrel living in Whispering Woods oak tree. " * 6,
                        heading_path=["Chapter 1"],
                    ),
                    ExtractedBlock(
                        page_number=1,
                        block_index=2,
                        block_type="paragraph",
                        text="Chapter 2 describes finding the bright red kite tangled in the meadow bramble. " * 6,
                        heading_path=["Chapter 2"],
                    ),
                    ExtractedBlock(
                        page_number=1,
                        block_index=3,
                        block_type="heading",
                        text="The End",
                        heading_path=["The End"],
                    ),
                ],
            )
        ],
    )
    chunker = MultimodalChunker(
        Settings(parent_chunk_min_tokens=400, parent_chunk_max_tokens=1200, child_chunk_min_tokens=50, child_chunk_max_tokens=200)
    )
    chunks = chunker.chunk_document(doc, strategy="parent_child")
    children = [c for c in chunks if c.chunk_type == "child"]
    parents = [c for c in chunks if c.chunk_type == "parent"]

    assert len(parents) == 1
    assert "Pip and the Secret of the Sky" in parents[0].content
    assert "Whispering Woods" in parents[0].content
    assert "The End" in parents[0].content
    assert not any(c.content.strip() == "The End" for c in children)
    assert not any(c.content.strip() == "Pip and the Secret of the Sky" for c in children)


@pytest.mark.unit
def test_topk_one_reranks_wide_candidate_pool_and_forwards_tuning_params() -> None:
    owner_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    c1 = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=doc_id,
        document_name="doc.pdf",
        owner_id=owner_id,
        parent_chunk_id=None,
        chunk_type="normal",
        evidence_type="text",
        page_start=1,
        page_end=1,
        heading_path=["Intro"],
        content="General introduction paragraph.",
        context_text="General introduction paragraph.",
        extraction_method="docling_text",
        extraction_confidence=0.95,
        is_approximate=False,
        bbox=None,
        metadata={},
        hybrid_score=0.90,
    )
    c2 = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=doc_id,
        document_name="doc.pdf",
        owner_id=owner_id,
        parent_chunk_id=None,
        chunk_type="normal",
        evidence_type="text",
        page_start=1,
        page_end=1,
        heading_path=["Target"],
        content="Exact battery stock count is 412 units.",
        context_text="Exact battery stock count is 412 units.",
        extraction_method="docling_text",
        extraction_confidence=0.95,
        is_approximate=False,
        bbox=None,
        metadata={},
        hybrid_score=0.70,
    )

    seen_retrieve_k: list[int | None] = []
    seen_gen_kwargs: dict[str, object] = {}

    class StubRetriever:
        def retrieve(self, db, *, owner_id, query, document_ids=None, top_k=None, expand_parents=True):
            seen_retrieve_k.append(top_k)
            return RetrievalResult(query=query, items=[c1, c2], stats={"vector_candidates": 2})

    class StubReranker:
        def rerank(self, query, candidates, top_k=None):
            assert len(candidates) == 2
            c1.rerank_score = 0.20
            c2.rerank_score = 0.98
            ordered = sorted(candidates, key=lambda x: x.rerank_score or 0.0, reverse=True)
            return RerankOutput(
                items=ordered[: (top_k or len(ordered))],
                backend_used="stub",
                model_name="stub",
                device="cpu",
                latency_ms=1.0,
                rss_mb=50.0,
            )

    class StubGenerator:
        def grade_evidence(self, *, question, chunks):
            return True, "Found count", ""

        def rewrite_query(self, *, question, reason, suggested=""):
            return question

        def generate(
            self,
            *,
            question,
            context_result,
            force_insufficient=False,
            temperature=None,
            top_p=None,
            top_k_sampling=None,
            repeat_penalty=None,
            max_tokens=None,
            enable_thinking=None,
        ):
            seen_gen_kwargs.update(
                {
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k_sampling": top_k_sampling,
                    "repeat_penalty": repeat_penalty,
                    "max_tokens": max_tokens,
                    "enable_thinking": enable_thinking,
                }
            )
            winner = context_result.included_chunks[0]
            return {
                "answer": "Verified count is 412 units.",
                "grounding_status": "grounded",
                "citations": [
                    {
                        "document_id": str(winner.document_id),
                        "document_name": winner.document_name,
                        "page_start": winner.page_start,
                        "page_end": winner.page_end,
                        "chunk_id": str(winner.chunk_id),
                        "evidence_type": winner.evidence_type,
                        "extraction_method": winner.extraction_method,
                        "extraction_confidence": winner.extraction_confidence,
                        "is_approximate": winner.is_approximate,
                        "heading_path": winner.heading_path,
                    }
                ],
                "supporting_evidence": [],
            }

    wf = CorrectiveRAGWorkflow(
        db=SimpleNamespace(),
        settings=Settings(retrieval_top_k=12),
        retriever=StubRetriever(),  # type: ignore[arg-type]
        reranker=StubReranker(),  # type: ignore[arg-type]
        generator=StubGenerator(),  # type: ignore[arg-type]
    )
    out = wf.run(
        owner_id=owner_id,
        question="What is the stock count?",
        top_k=1,
        temperature=0.35,
        top_p=0.85,
        top_k_sampling=30,
        repeat_penalty=1.1,
        max_tokens=512,
        enable_thinking=False,
    )
    # Candidate retrieval fetched wider pool (>=12), NOT truncated to 1 before reranking!
    assert seen_retrieve_k[0] == 12
    assert out["grounding_status"] == "grounded"
    assert len(out["citations"]) == 1
    assert out["citations"][0]["chunk_id"] == str(c2.chunk_id)
    assert seen_gen_kwargs == {
        "temperature": 0.35,
        "top_p": 0.85,
        "top_k_sampling": 30,
        "repeat_penalty": 1.1,
        "max_tokens": 512,
        "enable_thinking": False,
    }


@pytest.mark.integration
@pytest.mark.slow
def test_docx_xlsx_xls_upload_and_tuned_retrieval_e2e(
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
            json={"email": "office_u@example.com", "password": "StrongPassword123!"},
        )
        assert signup.status_code == 201
        headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}

        # 1. Upload DOCX
        up_docx = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={
                "file": (
                    "handbook.docx",
                    _make_docx_bytes(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert up_docx.status_code == 202, up_docx.text
        docx_id = up_docx.json()["document_id"]

        # 2. Upload XLSX
        up_xlsx = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={
                "file": (
                    "financials.xlsx",
                    _make_xlsx_bytes(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert up_xlsx.status_code == 202, up_xlsx.text
        xlsx_id = up_xlsx.json()["document_id"]

        # 3. Upload XLS
        up_xls = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={
                "file": (
                    "inventory.xls",
                    _make_spreadsheetml_xls_bytes(),
                    "application/vnd.ms-excel",
                )
            },
        )
        assert up_xls.status_code == 202, up_xls.text
        xls_id = up_xls.json()["document_id"]

        with session_scope() as db:
            for d_id in (docx_id, xlsx_id, xls_id):
                c_list = db.scalars(
                    select(Chunk).where(Chunk.document_id == uuid.UUID(d_id))
                ).all()
                assert len(c_list) >= 1

        # 4. Query DOCX with top_k=1 and explicit tuning parameters
        ans_docx = client.post(
            "/api/v1/answers",
            headers=headers,
            json={
                "question": "What is the P95 Latency target and uptime target in Orion handbook?",
                "document_ids": [docx_id],
                "top_k": 1,
                "temperature": 0.1,
                "top_p": 0.9,
                "top_k_sampling": 35,
                "repeat_penalty": 1.05,
                "max_tokens": 256,
                "expand_parents": True,
                "rerank": True,
            },
        )
        assert ans_docx.status_code == 200, ans_docx.text
        b_docx = ans_docx.json()
        assert b_docx["grounding_status"] in {"grounded", "partial"}
        assert "140" in b_docx["answer"] or "99.95" in b_docx["answer"]
        assert b_docx["generation_parameters"]["top_k"] == 1
        assert b_docx["generation_parameters"]["top_p"] == 0.9
        assert b_docx["generation_parameters"]["temperature"] == 0.1

        # 5. Query XLSX with rerank disabled & top_k=2
        ans_xlsx = client.post(
            "/api/v1/answers",
            headers=headers,
            json={
                "question": "What was the West region Revenue_INR_Cr in Revenue2026?",
                "document_ids": [xlsx_id],
                "top_k": 2,
                "rerank": False,
            },
        )
        assert ans_xlsx.status_code == 200, ans_xlsx.text
        b_xlsx = ans_xlsx.json()
        assert b_xlsx["grounding_status"] in {"grounded", "partial"}
        assert "412.5" in b_xlsx["answer"]
        assert b_xlsx["reranking_information"]["backend"] == "disabled"

        # 6. Query XLS
        ans_xls = client.post(
            "/api/v1/answers",
            headers=headers,
            json={
                "question": "How many units of BAT-900 are in Mumbai-Hub?",
                "document_ids": [xls_id],
            },
        )
        assert ans_xls.status_code == 200, ans_xls.text
        b_xls = ans_xls.json()
        assert b_xls["grounding_status"] in {"grounded", "partial"}
        assert "1250" in b_xls["answer"] or "1,250" in b_xls["answer"]
    finally:
        celery_app.conf.task_always_eager = prev_eager
        get_settings.cache_clear()
