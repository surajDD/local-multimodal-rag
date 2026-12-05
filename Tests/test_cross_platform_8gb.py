"""Unit tests for Windows 11 (8 GB RAM) tuning, cross-platform pools, Tesseract, and paths."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from Core.config import Settings
from Core.exceptions import OllamaServiceError, ValidationError
from Core.memory import (
    detect_memory_profile,
    resolve_celery_pool,
    resolve_tesseract_cmd,
)
from Ingestion.docling_extractor import DoclingExtractor
from Reranking.reranker import (
    TransformersMiniLMFallbackAdapter,
    VerifiedRerankerService,
    _resolve_torch_device,
)
from Retrieval.hybrid import RetrievedChunk
from Storage.local import LocalTenantStorage
from llms.ollama_manager import OllamaModelManager


@pytest.mark.unit
def test_memory_profile_detection_and_8gb_settings_tuning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OLLAMA_KEEP_ALIVE", raising=False)
    assert detect_memory_profile("auto", total_ram_bytes=int(7.8 * 1024**3)) == "low_8gb"
    assert detect_memory_profile("auto", total_ram_bytes=int(16.0 * 1024**3)) == "standard"
    assert detect_memory_profile("low_8gb", total_ram_bytes=int(16.0 * 1024**3)) == "low_8gb"
    assert detect_memory_profile("standard", total_ram_bytes=int(8.0 * 1024**3)) == "standard"

    low_cfg = Settings(_env_file=None, memory_profile="low_8gb")
    assert low_cfg.effective_memory_profile == "low_8gb"
    assert low_cfg.ollama_num_ctx == 2048
    assert low_cfg.ollama_max_tokens == 768
    assert low_cfg.ollama_keep_alive == "2m"
    assert low_cfg.context_max_tokens == 1600
    assert low_cfg.reranker_backend == "transformers_minilm"
    assert low_cfg.pdf_render_dpi == 120
    assert low_cfg.embedding_batch_size == 4
    assert low_cfg.db_pool_size == 3

    # Explicit overrides must be respected even in low_8gb mode
    custom_cfg = Settings(_env_file=None, memory_profile="low_8gb", ollama_num_ctx=4096)
    assert custom_cfg.ollama_num_ctx == 4096
    assert custom_cfg.context_max_tokens == 1600


@pytest.mark.unit
def test_cross_platform_celery_pool_resolution() -> None:
    assert resolve_celery_pool("auto", platform_name="win32") == "solo"
    assert resolve_celery_pool("auto", platform_name="darwin") == "prefork"
    assert resolve_celery_pool("auto", platform_name="linux") == "prefork"
    assert resolve_celery_pool("threads", platform_name="win32") == "threads"
    assert resolve_celery_pool("solo", platform_name="darwin") == "solo"


@pytest.mark.unit
def test_tesseract_discovery_on_windows_when_not_in_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_prog = tmp_path / "Program Files"
    fake_exe = fake_prog / "Tesseract-OCR" / "tesseract.exe"
    fake_exe.parent.mkdir(parents=True)
    fake_exe.write_bytes(b"MZ")

    monkeypatch.setattr("Core.memory.shutil.which", lambda _cmd: None)
    monkeypatch.setenv("ProgramFiles", str(fake_prog))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "Program Files (x86)"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))

    resolved = resolve_tesseract_cmd("tesseract", platform_name="win32")
    assert resolved == str(fake_exe)


@pytest.mark.unit
def test_storage_handles_posix_and_windows_separators_and_blocks_traversal(
    tmp_path: Path,
) -> None:
    storage = LocalTenantStorage(Settings(_env_file=None, storage_root=tmp_path / "storage"))
    uid = uuid.uuid4()
    did = uuid.uuid4()
    rel = storage.save_uploaded_document(
        owner_id=uid,
        document_id=did,
        content=b"%PDF-1.4\n",
        extension=".pdf",
    )
    assert "\\" not in rel
    assert storage.resolve_relative_path(rel).exists()
    # Resolving Windows-style backslash relative paths also works safely
    win_rel = rel.replace("/", "\\")
    assert storage.resolve_relative_path(win_rel).exists()

    with pytest.raises(ValidationError):
        storage.resolve_relative_path("..\\..\\outside.pdf")


@pytest.mark.unit
def test_reranker_device_resolution_and_8gb_minilm_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _resolve_torch_device("cpu") == "cpu"
    assert _resolve_torch_device("auto") in {"mps", "cuda", "cpu"}

    cfg = Settings(_env_file=None, memory_profile="low_8gb", reranker_backend="auto")
    mgr = OllamaModelManager(cfg)
    monkeypatch.setattr(mgr, "unload_other_models", lambda _target: [])

    svc = VerifiedRerankerService(settings=cfg, ollama_manager=mgr)
    monkeypatch.setattr(svc, "_probe_ollama_reranker", lambda: (False, "probe disabled"))
    monkeypatch.setattr("Reranking.reranker._resolve_torch_device", lambda _d: "cpu")

    class _FakeVM:
        available = int(2.5 * 1024**3)
        total = int(8.0 * 1024**3)

    monkeypatch.setattr("Reranking.reranker.psutil.virtual_memory", lambda: _FakeVM())
    monkeypatch.setattr(
        TransformersMiniLMFallbackAdapter,
        "score_pairs",
        lambda self, _q, passages: [0.9 - 0.1 * i for i in range(len(passages))],
    )

    chunk = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_name="doc.pdf",
        owner_id=uuid.uuid4(),
        parent_chunk_id=None,
        chunk_type="normal",
        evidence_type="text",
        page_start=1,
        page_end=1,
        heading_path=[],
        content="Sample text",
        context_text="Sample text",
        extraction_method="pymupdf_text",
        extraction_confidence=0.9,
        is_approximate=False,
        bbox=None,
        metadata={},
        hybrid_score=0.5,
    )
    out = svc.rerank("query", [chunk], top_k=1)
    assert out.backend_used == "transformers_minilm"
    assert "low_8gb" in (out.fallback_reason or "")


@pytest.mark.unit
def test_ollama_cuda_oom_fallback_and_num_thread_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(
        _env_file=None,
        ollama_sequential_model_loading=False,
        ollama_num_thread=4,
    )
    mgr = OllamaModelManager(cfg)
    seen: list[dict] = []

    def fake_post(path: str, payload: dict, *, model_name: str) -> dict:
        seen.append(payload)
        if payload.get("options", {}).get("num_gpu", -1) != 0:
            raise OllamaServiceError("CUDA error: out of VRAM buffer")
        return {
            "message": {"role": "assistant", "content": "ok"},
            "load_duration": 1_000_000,
            "prompt_eval_count": 3,
            "eval_count": 1,
        }

    monkeypatch.setattr(mgr, "_post_json", fake_post)
    text_out, metrics = mgr.chat([{"role": "user", "content": "hi"}])
    assert text_out == "ok"
    assert metrics.used_cpu_fallback is True
    assert seen[0]["options"]["num_thread"] == 4
    assert seen[-1]["options"]["num_gpu"] == 0


@pytest.mark.unit
def test_docling_can_be_disabled_in_low_memory_mode(tmp_path: Path) -> None:
    extractor = DoclingExtractor(Settings(_env_file=None, docling_enabled=False))
    res = extractor.extract(tmp_path / "missing.pdf")
    assert res.succeeded is False
    assert any("disabled" in w.lower() for w in res.warnings)
