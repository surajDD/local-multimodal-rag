# macOS (Apple Silicon M1/M2/M3) Setup Guide

Complete installation, dependency, startup, and verification instructions for running the Local Multimodal RAG System on macOS (Apple Silicon, 16 GB+ unified memory recommended; 8 GB Macs are automatically detected and tuned via `MEMORY_PROFILE=auto`).

---

## 1. System Prerequisites & Dependencies

Install Homebrew if not already installed, then install the required system packages:

```bash
# 1. Python 3.12 and uv (fast virtual environment & package manager)
brew install python@3.12 uv

# 2. PostgreSQL (17 or 18) + pgvector extension
brew install postgresql@17 pgvector

# 3. Redis (message broker & exact/semantic RAG cache)
brew install redis

# 4. Tesseract OCR (for scanned PDFs and image/chart crops)
brew install tesseract

# 5. Node.js LTS (for the React + Express Frontend BFF)
brew install node

# 6. Ollama (local LLM & embedding runtime)
brew install --cask ollama
# Or CLI formula: brew install ollama
```

> **Note:** If you install `postgresql@18` instead of `postgresql@17`, ensure `pgvector` is built/linked for that PostgreSQL version and add PostgreSQL's `bin` folder to your `PATH` (e.g., `echo 'export PATH="/opt/homebrew/opt/postgresql@17/bin:$PATH"' >> ~/.zshrc`).

---

## 2. Start Required Background Services

Start PostgreSQL, Redis, and Ollama:

```bash
brew services start postgresql@17
brew services start redis
open -a Ollama   # or in a separate terminal: ollama serve
```

Verify each service is reachable:

```bash
pg_isready
redis-cli ping          # Expected: PONG
tesseract --version
ollama --version
```

---

## 3. Pull Required Local Ollama Models

For 16 GB+ Apple Silicon Macs (standard profile):

```bash
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
ollama pull dengcao/Qwen3-Reranker-0.6B:Q8_0
```

> **8 GB MacBook Air / Mac mini note:** If your Mac has 8 GB unified memory, the application automatically switches `MEMORY_PROFILE=auto` to `low_8gb` (`OLLAMA_NUM_CTX=2048`, `RERANKER_BACKEND=transformers_minilm`, `OLLAMA_KEEP_ALIVE=2m`). You may also prefer `ollama pull qwen3.5:2b` and set `OLLAMA_LLM_MODEL=qwen3.5:2b` in `.env`.

Verify installed models:

```bash
ollama list
```

---

## 4. Python Virtual Environment & Dependencies

From the repository root (`RAGSystem/`):

```bash
# Create Python 3.12 virtual environment
uv venv --python /opt/homebrew/bin/python3.12 .venv

# Install application + dev/test dependencies
uv pip install --python .venv/bin/python -e ".[dev]"
```

*(Alternative without `uv`: `python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"`.)*

### Python Dependencies Installed (`pyproject.toml`)
- **API & Auth:** `fastapi`, `uvicorn[standard]`, `pydantic`, `pydantic-settings`, `python-multipart`, `argon2-cffi`, `pyjwt`, `email-validator`, `httpx`
- **Database & Migrations:** `sqlalchemy`, `psycopg[binary]`, `pgvector`, `alembic`
- **Queue & Cache:** `celery`, `redis`
- **RAG & Document Parsing:** `langchain-core`, `langchain-community`, `langgraph`, `docling`, `pymupdf`, `pytesseract`, `pillow`, `python-docx`, `openpyxl`, `xlrd`
- **ML / Reranking / Telemetry:** `torch` (with Apple Silicon MPS support), `transformers`, `sentence-transformers`, `numpy`, `psutil`, `structlog`
- **Testing (`[dev]`):** `pytest`, `pytest-asyncio`

---

## 5. Environment Configuration (`.env`)

1. Copy the example config:
   ```bash
   cp .env.example .env
   ```
2. Generate a strong 64-character hex JWT secret and set `JWT_SECRET_KEY` in `.env`:
   ```bash
   .venv/bin/python -c "import secrets; print(secrets.token_hex(32))"
   ```
3. On macOS Homebrew PostgreSQL, `DATABASE_URL=postgresql+psycopg://localhost:5432/ragsystem` works directly using your local macOS user role.

---

## 6. Initialize PostgreSQL Databases & Migrations

Run the automated migration runner (creates `ragsystem` / `ragsystem_test` if missing, enables `pgvector`, and applies Alembic migrations):

```bash
# Development + test databases:
.venv/bin/python -m Database.migrate --with-test
```

---

## 7. Frontend Dependencies (`Frontend/`)

Install Node.js dependencies for the web UI and Express BFF:

```bash
cd Frontend
npm install
cd ..
```

---

## 8. Verify Diagnostics & Run Tests

1. Check infrastructure, Tesseract, RAM profile, and Ollama models:
   ```bash
   .venv/bin/python -m llms.diagnostics
   ```
2. Run offline unit tests:
   ```bash
   .venv/bin/pytest -m unit -v
   ```
3. Run the full unit + integration suite (requires PostgreSQL, Redis, Ollama, Tesseract):
   ```bash
   .venv/bin/pytest -v
   ```
4. Check Frontend TypeScript types:
   ```bash
   cd Frontend && npm run lint && cd ..
   ```

---

## 9. Running the Full Application (3 Terminals)

- **Terminal 1 — Celery Ingestion Worker:**
  ```bash
  .venv/bin/celery -A Workers.celery_app worker --loglevel=info --concurrency=1 --pool=solo
  ```
- **Terminal 2 — FastAPI Backend (`http://127.0.0.1:8000`):**
  ```bash
  .venv/bin/uvicorn Api.main:app --host 127.0.0.1 --port 8000
  ```
- **Terminal 3 — Frontend UI & BFF (`http://127.0.0.1:3000`):**
  ```bash
  cd Frontend
  npm run dev
  ```
  *(For production mode: `npm run build && npm start`.)*

Open:
- **Web UI:** `http://127.0.0.1:3000`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/api/v1/docs`
- **Health Endpoint:** `http://127.0.0.1:8000/api/v1/health`
