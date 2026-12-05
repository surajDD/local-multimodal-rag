"""Phase 3 tests: PDF validation, tenant-isolated upload, Celery progress, idempotency, deletion."""

from __future__ import annotations

import io
import uuid

import pymupdf
import pytest
from fastapi.testclient import TestClient

from Core.config import Settings, get_settings
from Core.exceptions import PayloadTooLargeError, ValidationError
from Ingestion.validators import validate_pdf_bytes
from Workers.celery_app import celery_app
from Workers.pipeline_runner import IngestionOrchestrator


def make_minimal_pdf_bytes(text: str = "Hello local multimodal RAG.") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _signup_and_token(client: TestClient, email: str) -> str:
    resp = client.post(
        "/api/v1/auth/signup",
        json={"email": email, "password": "StrongPassword123!"},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["access_token"]


@pytest.mark.unit
def test_pdf_validator_rejects_bad_signatures_mime_and_oversize() -> None:
    small_cfg = Settings(max_upload_size_bytes=2048)

    with pytest.raises(ValidationError):
        validate_pdf_bytes(
            content=b"<html>not a pdf</html>",
            filename="evil.html",
            declared_mime_type="text/html",
            settings=small_cfg,
        )

    with pytest.raises(ValidationError):
        validate_pdf_bytes(
            content=b"not really a pdf",
            filename="fake.pdf",
            declared_mime_type="application/pdf",
            settings=small_cfg,
        )

    with pytest.raises(PayloadTooLargeError):
        validate_pdf_bytes(
            content=b"%PDF-" + b"0" * 3000,
            filename="huge.pdf",
            declared_mime_type="application/pdf",
            settings=small_cfg,
        )

    valid_bytes = make_minimal_pdf_bytes("Valid PDF check")
    res = validate_pdf_bytes(
        content=valid_bytes,
        filename="../../weird name (1).pdf",
        declared_mime_type="application/pdf",
        settings=Settings(),
    )
    assert res.safe_filename == "weird_name_1.pdf"
    assert res.page_count == 1


@pytest.mark.integration
def test_upload_progress_tenant_isolation_idempotency_and_delete(
    client: TestClient, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "storage"))
    get_settings.cache_clear()
    prev_eager = celery_app.conf.task_always_eager
    celery_app.conf.task_always_eager = True
    try:
        token_a = _signup_and_token(client, "tenant_a@example.com")
        token_b = _signup_and_token(client, "tenant_b@example.com")

        # Non-PDF upload rejected cleanly
        bad_resp = client.post(
            "/api/v1/documents/upload",
            headers={"Authorization": f"Bearer {token_a}"},
            files={"file": ("payload.pdf", io.BytesIO(b"MZ_NOT_A_PDF"), "application/pdf")},
        )
        assert bad_resp.status_code == 422

        # Valid PDF upload by User A returns HTTP 202
        pdf_bytes = make_minimal_pdf_bytes("Tenant A confidential report.")
        up_resp = client.post(
            "/api/v1/documents/upload",
            headers={"Authorization": f"Bearer {token_a}"},
            files={"file": ("../secret/report.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        )
        assert up_resp.status_code == 202, up_resp.text
        up_data = up_resp.json()
        doc_id = up_data["document_id"]
        job_id = up_data["job_id"]
        assert up_data["filename"] == "report.pdf"

        # Progress should reach completed (100%)
        prog_resp = client.get(
            f"/api/v1/documents/{doc_id}/progress",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert prog_resp.status_code == 200
        prog = prog_resp.json()
        assert prog["status"] == "completed"
        assert prog["current_stage"] == "completed"
        assert prog["progress_percent"] == 100

        # Idempotency: running orchestrator again skips safely
        doc_resp = client.get(
            f"/api/v1/documents/{doc_id}",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert doc_resp.status_code == 200
        # Get owner_id via list/DB or signup response; let's check via login
        login_a = client.post(
            "/api/v1/auth/login",
            json={"email": "tenant_a@example.com", "password": "StrongPassword123!"},
        )
        owner_a_id = uuid.UUID(login_a.json()["user"]["id"])
        idem_res = IngestionOrchestrator().run(
            document_id=uuid.UUID(doc_id),
            job_id=uuid.UUID(job_id),
            owner_id=owner_a_id,
        )
        assert idem_res.get("skipped") is True

        # Tenant isolation: User B cannot list, inspect, track progress, or delete User A's document
        assert client.get("/api/v1/documents", headers={"Authorization": f"Bearer {token_b}"}).json() == []
        assert client.get(f"/api/v1/documents/{doc_id}", headers={"Authorization": f"Bearer {token_b}"}).status_code == 404
        assert client.get(f"/api/v1/documents/{doc_id}/progress", headers={"Authorization": f"Bearer {token_b}"}).status_code == 404
        assert client.delete(f"/api/v1/documents/{doc_id}", headers={"Authorization": f"Bearer {token_b}"}).status_code == 404

        # User A deletes document safely (removes DB records + stored files)
        del_resp = client.delete(
            f"/api/v1/documents/{doc_id}",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert del_resp.json()["files_removed"] is True

        # Subsequent GET returns 404
        assert client.get(f"/api/v1/documents/{doc_id}", headers={"Authorization": f"Bearer {token_a}"}).status_code == 404
    finally:
        celery_app.conf.task_always_eager = prev_eager
        get_settings.cache_clear()
