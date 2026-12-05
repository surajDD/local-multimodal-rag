# Local Multimodal RAG System

**Local Multimodal RAG** is a privacy-first, 100% offline Retrieval-Augmented Generation platform with **zero paid APIs or cloud LLMs**. Built with **FastAPI**, **LangGraph**, **PostgreSQL (`pgvector` HNSW + `GIN` Full-Text Search)**, **Docling**, **PyMuPDF**, **Tesseract OCR**, **Ollama (`qwen3.5`, `qwen3-embedding`)**, **Celery**, **Redis**, and a **React + TypeScript** workspace, it extracts and answers questions from **text PDFs, scanned PDFs, tables, vector charts, images, DOCX, and XLSX/XLS** files with verified citations, multi-stage AI guardrails, and adaptive memory management for **macOS (Apple Silicon M1/M2/M3)** and **Windows 11 (8 GB RAM)**.

---

## Documentation Index

| Guide | Description |
| --- | --- |
| [macOS Setup Guide](SETUP_MACOS.md) | Step-by-step Homebrew install, Ollama models, Python venv, DB migrations, and startup on Apple Silicon |
| [Windows 11 (8 GB RAM) Setup Guide](SETUP_WINDOWS.md) | Native `winget` dependencies, `pgvector` setup, `qwen3.5:2b` 8 GB tuning, PowerShell commands, and troubleshooting |
| [Architecture Overview](ARCHITECTURE.md) | System design, module layout, adaptive 8 GB / 16 GB memory lifecycle, and tenant isolation |
| [API Documentation](API_DOCS.md) | `/api/v1` endpoints for authentication, document upload/progress, grounded Q&A, and health checks |
| [AI Guardrails & Daily Audit Logs](GUARDRAILS.md) | Multi-stage safety guardrails, hot-reloadable policy overrides, JSONL/DB audit logs, and adversarial test matrix |

---

## Key Dependencies & System Requirements

| Dependency | macOS (16 GB M1 Recommended) | Windows 11 (8 GB RAM Tuned) |
| --- | --- | --- |
| **Python** | `3.12` (`brew install python@3.12 uv`) | `3.12` (`winget install --id Python.Python.3.12 -e`) |
| **PostgreSQL + pgvector** | `postgresql@17` + `pgvector` (`>= 0.8`) | `PostgreSQL.PostgreSQL.17` + `pgvector` (`nmake /F Makefile.win`) |
| **Redis** | `redis` (`>= 7`) | `Memurai.MemuraiDeveloper` (native Windows Redis-compatible service) |
| **Tesseract OCR** | `brew install tesseract` | `winget install --id UB-Mannheim.TesseractOCR -e` (auto-discovered) |
| **Ollama Models** | `qwen3.5:4b`, `qwen3-embedding:0.6b`, `dengcao/Qwen3-Reranker-0.6B:Q8_0` | `qwen3.5:2b`, `qwen3-embedding:0.6b` |
| **Node.js** | `brew install node` (LTS) | `winget install --id OpenJS.NodeJS.LTS -e` |
| **Config Template** | `.env.example` (`MEMORY_PROFILE=auto`) | `.env.windows-8gb.example` (`MEMORY_PROFILE=low_8gb`) |

---

## Quick Start

### macOS (Apple Silicon) — Full guide: [SETUP_MACOS.md](SETUP_MACOS.md)
```bash
uv venv --python /opt/homebrew/bin/python3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
cp .env.example .env    # set JWT_SECRET_KEY
.venv/bin/python -m Database.migrate --with-test
.venv/bin/python -m llms.diagnostics
cd Frontend && npm install && cd ..

# Run (3 terminals):
.venv/bin/celery -A Workers.celery_app worker --loglevel=info --concurrency=1 --pool=solo
.venv/bin/uvicorn Api.main:app --host 127.0.0.1 --port 8000
cd Frontend && npm run dev
```

### Windows 11 (8 GB RAM, PowerShell) — Full guide: [SETUP_WINDOWS.md](SETUP_WINDOWS.md)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.windows-8gb.example .env   # set JWT_SECRET_KEY & Postgres password
.\.venv\Scripts\python -m Database.migrate --with-test
.\.venv\Scripts\python -m llms.diagnostics
cd Frontend; npm install; npm run build; cd ..

# Run (3 PowerShell terminals):
.\.venv\Scripts\celery -A Workers.celery_app worker --pool=solo --loglevel=info
.\.venv\Scripts\uvicorn Api.main:app --host 127.0.0.1 --port 8000
cd Frontend; npm start
```

---

## Running Tests & Evaluation

### macOS
```bash
.venv/bin/pytest -m unit -v          # Offline unit tests
.venv/bin/pytest -v                  # Full unit + integration suite
.venv/bin/python -m Evaluation.runner
```

### Windows 11 (PowerShell)
```powershell
.\.venv\Scripts\pytest -m unit -v    # Offline unit tests
.\.venv\Scripts\pytest -v            # Full unit + integration suite
.\.venv\Scripts\python -m Evaluation.runner
```

<img width="1343" height="884" alt="image" src="https://github.com/user-attachments/assets/100cb638-6ca0-4d9d-8ef2-88ae7dccb975" />
<img width="1393" height="888" alt="image" src="https://github.com/user-attachments/assets/0f450f94-16cb-4b01-b729-36dcd284d0f7" />


