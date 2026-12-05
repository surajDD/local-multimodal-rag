"""Phase 8 tests: Redis exact/semantic cache, invalidation, Ollama lifecycle, CPU fallback, and security."""

from __future__ import annotations

import uuid
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from Cache.redis_cache import RedisCoordinator
from Core.config import Settings, get_settings
from Core.exceptions import (
    OllamaModelNotFoundError,
    OllamaServiceError,
    OllamaTimeoutError,
)
from Retrieval.Cache.rag_cache import RetrievalCacheService
from Tests.test_phase4_ingestion import _make_text_and_table_pdf
from Workers.celery_app import celery_app
from llms.ollama_manager import OllamaModelManager


@pytest.mark.unit
def test_ollama_manager_error_handling_and_cpu_fallback(monkeypatch) -> None:
    cfg = Settings(
        ollama_base_url="http://127.0.0.1:11434",
        ollama_keep_alive="5m",
        ollama_sequential_model_loading=False,
    )
    mgr = OllamaModelManager(cfg)

    # 1. Model not found (404)
    def mock_404(path, payload, *, model_name):
        raise OllamaModelNotFoundError(f"model '{model_name}' not found")

    monkeypatch.setattr(mgr, "_post_json", mock_404)
    with pytest.raises(OllamaModelNotFoundError):
        mgr.chat([{"role": "user", "content": "hi"}], model="missing-model:latest")

    # 2. Timeout
    def mock_timeout(path, payload, *, model_name):
        raise OllamaTimeoutError("timeout")

    monkeypatch.setattr(mgr, "_post_json", mock_timeout)
    with pytest.raises(OllamaTimeoutError):
        mgr.embed(["hello"])

    # 3. GPU/MLX OOM triggers CPU fallback num_gpu=0 automatically
    seen_payloads: list[dict] = []

    def mock_oom_then_cpu(path, payload, *, model_name):
        seen_payloads.append(payload)
        if payload.get("options", {}).get("num_gpu", -1) != 0:
            raise OllamaServiceError("Metal out of memory allocating buffer")
        return {
            "message": {"role": "assistant", "content": "ok cpu"},
            "load_duration": 10_000_000,
            "prompt_eval_count": 5,
            "eval_count": 2,
        }

    monkeypatch.setattr(mgr, "_post_json", mock_oom_then_cpu)
    content, metrics = mgr.chat([{"role": "user", "content": "hi"}])
    assert content == "ok cpu"
    assert metrics.used_cpu_fallback is True
    assert seen_payloads[-1]["options"]["num_gpu"] == 0


@pytest.mark.integration
def test_ollama_sequential_lifecycle_and_no_forever_until() -> None:
    cfg = Settings(
        ollama_keep_alive="5m",
        ollama_sequential_model_loading=True,
        ollama_unload_on_switch=True,
    )
    mgr = OllamaModelManager(cfg)

    # Load embedding model, then switch to LLM -> embedding should be unloaded cleanly
    vecs, _ = mgr.embed(["lifecycle test"])
    assert len(vecs[0]) == 1024

    text_out, _ = mgr.chat(
        [{"role": "user", "content": "Reply with OK"}],
        temperature=0.0,
        max_tokens=8,
        think=False,
    )
    assert len(text_out) >= 1

    running = mgr.list_running_models()
    names = [m.get("name") for m in running]
    assert cfg.ollama_embedding_model not in names
    for rm in running:
        expires = str(rm.get("expires_at") or "")
        assert not expires.startswith("0001-01-01")
        assert "forever" not in expires.lower()

    # Clean up loaded model after test
    mgr.unload_model(cfg.ollama_llm_model)


@pytest.mark.integration
@pytest.mark.slow
def test_redis_cache_exact_semantic_tenant_isolation_and_invalidation(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("ENABLE_VISION_CHART_EXTRACTION", "false")
    get_settings.cache_clear()
    prev_eager = celery_app.conf.task_always_eager
    celery_app.conf.task_always_eager = True
    try:
        # Clear Redis RAG keys before test
        from Api.deps import get_redis_client

        r_cli = get_redis_client()
        for k in r_cli.scan_iter("rag:*"):
            r_cli.delete(k)

        s_a = client.post(
            "/api/v1/auth/signup",
            json={"email": "cache_a@example.com", "password": "StrongPassword123!"},
        )
        token_a = s_a.json()["access_token"]

        s_b = client.post(
            "/api/v1/auth/signup",
            json={"email": "cache_b@example.com", "password": "StrongPassword123!"},
        )
        token_b = s_b.json()["access_token"]

        pdf_file = tmp_path / "cache_doc.pdf"
        _make_text_and_table_pdf(pdf_file)
        pdf_bytes = pdf_file.read_bytes()

        up_a = client.post(
            "/api/v1/documents/upload",
            headers={"Authorization": f"Bearer {token_a}"},
            files={"file": ("cache_doc.pdf", pdf_bytes, "application/pdf")},
        )
        assert up_a.status_code == 202
        doc_a_id = up_a.json()["document_id"]

        # Security headers present
        assert up_a.headers.get("X-Content-Type-Options") == "nosniff"
        assert up_a.headers.get("X-Frame-Options") == "DENY"
        assert up_a.headers.get("X-Request-ID")

        q_text = "What was Acme Robotics annual recurring revenue in FY2026?"
        r1 = client.post(
            "/api/v1/answers",
            headers={"Authorization": f"Bearer {token_a}"},
            json={"question": q_text, "document_ids": [doc_a_id]},
        )
        assert r1.status_code == 200
        assert r1.json()["cache_status"]["hit"] is False

        # Exact cache hit (normalized whitespace/case)
        r2 = client.post(
            "/api/v1/answers",
            headers={"Authorization": f"Bearer {token_a}"},
            json={"question": "  what was acme robotics annual recurring revenue in fy2026? ", "document_ids": [doc_a_id]},
        )
        assert r2.status_code == 200
        assert r2.json()["cache_status"]["hit"] is True
        assert r2.json()["cache_status"]["type"] == "exact"

        # Semantic cache hit on close paraphrase
        r_sem = client.post(
            "/api/v1/answers",
            headers={"Authorization": f"Bearer {token_a}"},
            json={"question": "What was Acme Robotics annual recurring revenue for FY 2026?", "document_ids": [doc_a_id]},
        )
        assert r_sem.status_code == 200
        assert r_sem.json()["cache_status"]["hit"] is True
        assert r_sem.json()["cache_status"]["type"] == "semantic"
        assert r_sem.json()["cache_status"]["similarity"] >= 0.92

        # Tenant isolation: User B uploads identical PDF bytes and asks exact same question -> MUST NOT hit User A cache
        up_b = client.post(
            "/api/v1/documents/upload",
            headers={"Authorization": f"Bearer {token_b}"},
            files={"file": ("cache_doc.pdf", pdf_bytes, "application/pdf")},
        )
        assert up_b.status_code == 202
        doc_b_id = up_b.json()["document_id"]

        r_b = client.post(
            "/api/v1/answers",
            headers={"Authorization": f"Bearer {token_b}"},
            json={"question": q_text, "document_ids": [doc_b_id]},
        )
        assert r_b.status_code == 200
        assert r_b.json()["cache_status"]["hit"] is False

        # Document deletion invalidates User A's cache and removes data safely
        del_a = client.delete(
            f"/api/v1/documents/{doc_a_id}",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert del_a.status_code == 200
        assert del_a.json()["cache_entries_invalidated"] >= 1

        # Re-asking after delete must NOT serve stale cached answer
        r_after_del = client.post(
            "/api/v1/answers",
            headers={"Authorization": f"Bearer {token_a}"},
            json={"question": q_text},
        )
        assert r_after_del.status_code == 200
        assert r_after_del.json()["cache_status"]["hit"] is False
        assert r_after_del.json()["grounding_status"] == "insufficient_evidence"
    finally:
        celery_app.conf.task_always_eager = prev_eager
        get_settings.cache_clear()


@pytest.mark.integration
def test_rate_limiting_enforces_429(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("AUTH_RATE_LIMIT_PER_MINUTE", "3")
    get_settings.cache_clear()
    from Api.deps import get_redis_client

    r_cli = get_redis_client()
    for k in r_cli.scan_iter("rl:auth:*"):
        r_cli.delete(k)

    try:
        statuses = []
        for i in range(4):
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": f"nobody{i}@example.com", "password": "wrongpassword"},
            )
            statuses.append(resp.status_code)
        assert statuses[:3] == [401, 401, 401]
        assert statuses[3] == 429
    finally:
        for k in r_cli.scan_iter("rl:auth:*"):
            r_cli.delete(k)
        get_settings.cache_clear()
