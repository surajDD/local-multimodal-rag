"""Phase 9 tests: evaluation metrics, golden dataset generation, and worker retry behavior."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from Core.config import get_settings
from Core.exceptions import OllamaTimeoutError
from Database.models import IngestionJob
from Database.session import session_scope
from Evaluation.dataset_builder import build_golden_dataset
from Evaluation.metrics import (
    check_citation_accuracy,
    check_numeric_accuracy,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from Tests.test_phase4_ingestion import _make_text_and_table_pdf
from Workers.celery_app import celery_app
from Workers.pipeline_runner import IngestionOrchestrator


@pytest.mark.unit
def test_evaluation_metrics_and_golden_dataset_builder(tmp_path: Path) -> None:
    rels = [0, 1, 0, 1, 0]
    assert recall_at_k(rels, 2, 5) == 1.0
    assert recall_at_k(rels, 2, 1) == 0.0
    assert mrr_at_k(rels, 10) == 0.5
    assert 0.0 < ndcg_at_k(rels, 5) < 1.0

    assert check_numeric_accuracy("Revenue was $5.8M in Q3.", ["5.8"]) == 1.0
    assert (
        check_citation_accuracy(
            [{"document_name": "03_financial_table.pdf", "page_start": 1, "page_end": 1}],
            expected_filename="03_financial_table.pdf",
            expected_pages=[1],
        )
        == 1.0
    )
    assert (
        check_citation_accuracy(
            [],
            expected_filename=None,
            expected_pages=[],
        )
        == 1.0
    )

    docs, queries = build_golden_dataset(tmp_path / "golden")
    assert len(docs) == 5
    assert {d.category for d in docs} == {"text", "scanned", "table", "chart", "mixed"}
    for d in docs:
        assert d.path.exists()
        assert d.path.stat().st_size > 200
    assert len(queries) == 10
    assert any(not q.is_answerable for q in queries)


@pytest.mark.integration
@pytest.mark.slow
def test_celery_worker_retries_transient_failure_and_completes(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("ENABLE_VISION_CHART_EXTRACTION", "false")
    get_settings.cache_clear()
    prev_eager = celery_app.conf.task_always_eager
    celery_app.conf.task_always_eager = True

    calls = {"count": 0}
    orig_run = IngestionOrchestrator.run

    def flaky_run(self, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise OllamaTimeoutError("Simulated transient Ollama timeout on attempt 1")
        return orig_run(self, **kwargs)

    monkeypatch.setattr(IngestionOrchestrator, "run", flaky_run)
    try:
        signup = client.post(
            "/api/v1/auth/signup",
            json={"email": "retry_u@example.com", "password": "StrongPassword123!"},
        )
        token = signup.json()["access_token"]

        pdf_file = tmp_path / "retry.pdf"
        _make_text_and_table_pdf(pdf_file)
        resp = client.post(
            "/api/v1/documents/upload",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": ("retry.pdf", pdf_file.read_bytes(), "application/pdf")},
        )
        assert resp.status_code == 202
        job_id = uuid.UUID(resp.json()["job_id"])

        assert calls["count"] == 2
        with session_scope() as db:
            job = db.get(IngestionJob, job_id)
            assert job is not None
            assert job.status == "completed"
            assert job.attempt_count >= 2
    finally:
        celery_app.conf.task_always_eager = prev_eager
        get_settings.cache_clear()
