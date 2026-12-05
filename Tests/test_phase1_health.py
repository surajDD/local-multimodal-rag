"""Phase 1 unit and infrastructure health tests."""

from __future__ import annotations

import pytest

from Core.config import Settings
from Core.health import run_full_health_check
from llms.diagnostics import collect_ollama_diagnostics
from llms.ollama_manager import OllamaModelManager, extract_json_object


@pytest.mark.unit
def test_settings_never_preserve_forever_keep_alive() -> None:
    assert Settings(ollama_keep_alive="Forever").ollama_keep_alive == "5m"
    assert Settings(ollama_keep_alive="-1").ollama_keep_alive == "5m"

    cfg = Settings(ollama_keep_alive="10m")
    assert cfg.ollama_keep_alive == "10m"
    assert cfg.ollama_num_ctx == 4096
    assert cfg.embedding_expected_dimension == 1024


@pytest.mark.unit
def test_extract_json_object_handles_fences_and_thinking() -> None:
    raw = '<think>reasoning here</think>\n```json\n{"answer": "42", "grounded": true}\n```'
    parsed = extract_json_object(raw)
    assert parsed == {"answer": "42", "grounded": True}


@pytest.mark.integration
def test_phase1_full_health_check() -> None:
    cfg = Settings()
    mgr = OllamaModelManager(cfg)
    health = run_full_health_check(cfg, manager=mgr)

    assert health["components"]["postgres"]["status"] == "ok"
    assert health["components"]["postgres"]["pgvector_installed"] is True
    assert health["components"]["redis"]["status"] == "ok"
    assert health["components"]["tesseract"]["status"] == "ok"
    assert health["components"]["ollama"]["status"] == "ok"
    assert health["components"]["ollama"]["models"]["llm"]["available"] is True
    assert health["components"]["ollama"]["models"]["embedding"]["available"] is True
    assert health["components"]["ollama"]["models"]["reranker"]["available"] is True


@pytest.mark.integration
def test_phase1_ollama_diagnostics() -> None:
    diag = collect_ollama_diagnostics()
    assert diag["ollama_reachable"] is True
    assert all(diag["required_models_present"].values())
