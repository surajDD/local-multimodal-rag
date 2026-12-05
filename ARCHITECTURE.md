# Architecture Overview — Local Multimodal RAG System

## 1. High-Level Design

The system is a 100% local, privacy-preserving multimodal RAG platform engineered for **macOS Apple Silicon (`16 GB` unified memory)** and tuned for **Windows 11 (`8 GB` RAM)**, combining FastAPI, Celery, Redis/Memurai, PostgreSQL + `pgvector`, Docling, PyMuPDF, Tesseract OCR, HuggingFace Transformers reranking, LangChain, LangGraph, and Ollama.

```
Client
  │
  ▼ (JWT Bearer Auth, Rate Limiting, Security Headers)
FastAPI (`Api/main.py`)
  ├── /api/v1/auth/*       ──► Argon2id + JWT + Refresh Rotation (`Api/auth_service.py`)
  ├── /api/v1/documents/*  ──► PDF Validation + LocalTenantStorage ──► Celery Queue (Redis)
  ├── /api/v1/answers      ──► Tenant Redis Cache (`Retrieval/Cache/`) ──► LangGraph Corrective RAG
  └── /api/v1/health       ──► Postgres, pgvector, Redis, Ollama, Tesseract, RAM probes

Celery Heavy Worker (`Workers/celery_app.py`, concurrency=1)
  └── 9-Stage Ingestion (`Workers/pipeline_runner.py`, `Ingestion/pipeline.py`)
        1. Upload & 2. Validation (`Ingestion/validators.py`)
        3. Docling Structure + PyMuPDF Rendering (`Ingestion/docling_extractor.py`, `Ingestion/pymupdf_extractor.py`)
        4. Selective Tesseract OCR (`Ingestion/ocr.py`)
        5. Table, Vector Chart, and Image Extraction (`Ingestion/multimodal.py` via `qwen3.5:4b` vision)
        6. Multimodal Chunking (`Chunking/strategies.py`)
        7. Embedding + Runtime 1024-dim Verification (`Embedding/service.py` via `qwen3-embedding:0.6b`)
        8. PostgreSQL + pgvector HNSW + GIN FTS Storage (`Database/models.py`)
        9. Completion + Tenant Cache Invalidation (`Cache/redis_cache.py`)
```

## 2. Module Layout (Preserving Existing Repository Directories)

| Directory | Responsibility |
| --- | --- |
| `Api/` | FastAPI app (`main.py`), JWT/rate-limit dependencies (`deps.py`), auth service, schemas, v1 routes |
| `Core/` | Typed `pydantic-settings` (`config.py`), adaptive 8GB/platform helpers (`memory.py`), structlog (`logging.py`), Argon2/JWT/sanitization (`security.py`), exceptions, health probes |
| `Database/` | SQLAlchemy 2.0 ORM (`models.py`), sessions (`session.py`), Alembic migrations (`alembic/`), tenant-scoped repositories (`repositories.py`) |
| `Storage/` | Tenant-isolated local storage (`local.py`) with path traversal checks |
| `Ingestion/` | PDF validation, Docling extractor, PyMuPDF renderer/vector-chart clusterer, Tesseract OCR, multimodal vision analyzer, pipeline |
| `Chunking/` | Token estimation, structure-aware, semantic, parent-child (`800–1200` / `250–350`), normal (`500–700`), table, chart, and image chunkers |
| `Embedding/` | `qwen3-embedding:0.6b` batched embedder with runtime dimension assertion (`1024`) |
| `Retrieval/` | Hybrid pgvector HNSW + PostgreSQL GIN FTS (`hybrid.py`), `Corrective/graph.py`, `Cache/rag_cache.py` |
| `Context/` | Token-budgeted context assembly (`builder.py`) with parent deduplication and `<untrusted_document_evidence>` fencing |
| `Reranking/` | Verified reranker adapters (`reranker.py`): Ollama diagnostic probe, local Transformers `Qwen/Qwen3-Reranker-0.6B` (MPS/CPU), MiniLM fallback |
| `llms/` | Centralized `OllamaModelManager` (`ollama_manager.py`), grounded generator/grader/rewriter (`generator.py`), diagnostics CLI (`diagnostics.py`) |
| `Cache/` | Redis distributed ingestion locks and tenant-scoped cache invalidation (`redis_cache.py`) |
| `Workers/` | Celery app (`celery_app.py`, concurrency=1), retryable idempotent task (`tasks.py`), 9-stage runner (`pipeline_runner.py`) |
| `Evaluation/` | Golden 5-category multimodal dataset builder (`dataset_builder.py`), metrics (`metrics.py`), configuration benchmark runner (`runner.py`) |
| `Tests/` | Unit and integration test suites across Phases 1–9 |

## 3. Memory & Model Lifecycle Strategy (16 GB M1 & 8 GB Windows 11)

- **Adaptive memory profile (`Core/memory.py`):** `MEMORY_PROFILE=auto` inspects host physical RAM via `psutil`. Systems with `<= 9.5 GB` RAM (such as 8 GB Windows 11 laptops) automatically enter `low_8gb` mode, bounding `OLLAMA_NUM_CTX=2048`, `CONTEXT_MAX_TOKENS=1600`, `OLLAMA_KEEP_ALIVE=2m`, `RERANKER_BACKEND=transformers_minilm` (~90 MB vs ~2.4 GB fp32 on CPU), `PDF_RENDER_DPI=120`, Docling batch sizes (`1`), and PyTorch CPU threads.
- **Cross-platform Celery pool:** `Workers/celery_app.py` resolves `CELERY_WORKER_POOL=auto` to `solo` on Windows (`win32`, avoiding POSIX `fork()` crashes) and `prefork` (`concurrency=1`, `worker_max_tasks_per_child=10`) on macOS/Linux.
- **No permanent residency:** `Core/config.py` explicitly overrides `OLLAMA_KEEP_ALIVE=-1` or `Forever` to `"5m"` (or `"2m"` in `low_8gb` mode).
- **Sequential model loading:** `OllamaModelManager` serializes model inference (`OLLAMA_MAX_CONCURRENCY=1`) and unloads previously loaded Ollama models (`keep_alive=0`) when switching between `qwen3-embedding:0.6b` (~0.6–1.0 GB) and `qwen3.5:2b` (~2.4–3.1 GB on 8 GB Windows) / `qwen3.5:4b` (~4.0–4.4 GB on 16 GB M1). In `low_8gb` mode, Ollama models are also unloaded before Docling loads its layout/table models.
- **Reranker architecture:** Live probing of Ollama proved `dengcao/Qwen3-Reranker-0.6B:Q8_0` has no `/api/rerank` endpoint (404), no `/api/embed` support (501), and emits uniform degenerate logprobs (`-11.929455`) on `/api/generate` and `/api/chat`. `VerifiedRerankerService` detects this automatically and runs `Qwen/Qwen3-Reranker-0.6B` on MPS/CUDA/CPU (standard profile) or `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90 MB, `low_8gb` profile / fallback), unloading weights after use when configured.
- **Honest memory caveat:** An ~8 GB total ceiling is managed via sequential unloading, single-worker Celery execution, bounded contexts, and lightweight reranking, not a hard OS memory cap; closing heavy browser tabs on 8 GB Windows 11 is still recommended.

## 4. Security & Tenant Isolation

- Passwords hashed with **Argon2id**; refresh tokens stored solely as SHA-256 hashes with **family reuse detection** (reusing a rotated token revokes the entire token family).
- Logout revokes refresh tokens in PostgreSQL and blacklists the active access-token `jti` in Redis.
- Every document, page, chunk, embedding, query history, and Redis cache key is scoped to the JWT-verified `owner_id`; client-supplied user IDs are never accepted.
- Retrieved evidence is wrapped in `<untrusted_document_evidence>` delimiters and sanitized against prompt-injection directives.
