# Windows 11 (8 GB RAM) Setup Guide

Complete step-by-step installation, dependency, memory-tuning, startup, and testing instructions for running the Local Multimodal RAG System on **Windows 11 with 8 GB RAM**.

---

## 1. How 8 GB RAM Tuning Works

On an 8 GB Windows 11 PC, Windows itself uses ~2.5–3.2 GB RAM, leaving ~4.5–5.3 GB for the entire AI + database stack. Avoid Docker Desktop if possible on 8 GB (it reserves ~1.5–2.5 GB for a Linux VM). Installing services **natively on Windows 11** keeps overhead low.

When `MEMORY_PROFILE=auto` (or `low_8gb` in `.env.windows-8gb.example`), the application automatically enables the **8 GB RAM profile** (`<= 9.5 GB` host RAM detected):

| Component | Standard (16 GB M1) | Tuned (Windows 11 8 GB RAM) | Memory Saved |
| --- | --- | --- | --- |
| Primary LLM | `qwen3.5:4b` (~4.0–4.4 GB) | `qwen3.5:2b` (~2.0–2.9 GB runtime) | ~1.5–2.0 GB |
| Context Window (`OLLAMA_NUM_CTX`) | `4096` (`CONTEXT_MAX_TOKENS=3000`) | `2048` (`CONTEXT_MAX_TOKENS=1600`) | ~50% KV cache RAM |
| Model Residency (`OLLAMA_KEEP_ALIVE`) | `5m` | `2m` + `OLLAMA_UNLOAD_ON_SWITCH=true` | Frees RAM faster |
| Reranker (`RERANKER_BACKEND`) | `Qwen/Qwen3-Reranker-0.6B` (~2.4 GB CPU fp32) | `transformers_minilm` (~90 MB CPU) | **~2.3 GB** |
| Celery Worker Pool | `prefork` (POSIX) | `solo` (native Windows, single process) | Prevents fork crash + ~150 MB |
| PyTorch / Docling | `batch=default`, `DPI=150` | `layout_batch=1`, `table_batch=1`, `threads<=4`, `DPI=120` | ~300–500 MB peak |

---

## 2. System Prerequisites & Dependencies (PowerShell)

Open **PowerShell** (Run as Administrator when installing system services) and install all native Windows dependencies using `winget`:

```powershell
# 1. Python 3.12 (recommended for prebuilt PyTorch, Docling, PyMuPDF wheels)
winget install --id Python.Python.3.12 -e

# 2. Node.js LTS (for Frontend UI + Express BFF)
winget install --id OpenJS.NodeJS.LTS -e

# 3. Git for Windows (needed if building pgvector or cloning)
winget install --id Git.Git -e

# 4. PostgreSQL 17 (remember the 'postgres' superuser password you enter!)
winget install --id PostgreSQL.PostgreSQL.17 -e

# 5. Memurai Developer (native Windows Redis-compatible server — zero WSL VM overhead)
winget install --id Memurai.MemuraiDeveloper -e

# 6. Tesseract OCR
winget install --id UB-Mannheim.TesseractOCR -e

# 7. Ollama for Windows
winget install --id Ollama.Ollama -e
```

**Restart PowerShell** after installation so updated `PATH` entries take effect.

> **Tesseract Note:** Even if `UB-Mannheim.TesseractOCR` is not added to `PATH`, the application automatically checks `C:\Program Files\Tesseract-OCR\tesseract.exe` and `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe`.

---

## 3. Install `pgvector` for Windows PostgreSQL

The official Windows PostgreSQL installer does not bundle `pgvector`. Choose **Option A** (recommended for 8 GB RAM — native, zero VM overhead) or **Option B** (lightweight container for Postgres + Redis only).

### Option A: Native `pgvector` on Windows PostgreSQL (Recommended for 8 GB RAM)
1. Install **Visual Studio Build Tools** with the **"Desktop development with C++"** workload.
2. Open **"x64 Native Tools Command Prompt for VS"** as Administrator.
3. Run:
   ```cmd
   set "PGROOT=C:\Program Files\PostgreSQL\17"
   cd /d %TEMP%
   git clone --branch v0.8.0 https://github.com/pgvector/pgvector.git
   cd pgvector
   nmake /F Makefile.win
   nmake /F Makefile.win install
   ```
4. Ensure PostgreSQL's `bin` directory is in `PATH` or verify `psql --version`.

### Option B: WSL2 / Docker Only for PostgreSQL + Redis (Alternative)
If you prefer not to compile `pgvector`, cap WSL2 memory first so it doesn't consume half your 8 GB RAM. Create `%UserProfile%\.wslconfig`:
```ini
[wsl2]
memory=1536MB
processors=2
swap=2GB
```
Restart WSL (`wsl --shutdown`), then run PostgreSQL+pgvector and Redis via Docker/WSL while running Python, Ollama, Tesseract, and Node natively on Windows.

---

## 4. Configure Ollama for 8 GB Windows 11 & Pull Models

Set recommended Ollama environment variables (User scope in PowerShell) so Ollama never keeps multiple models loaded simultaneously:

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
```

Restart the Ollama app from the system tray (or restart your terminal), then pull the 8 GB-friendly models:

```powershell
ollama pull qwen3.5:2b
ollama pull qwen3-embedding:0.6b
```

*(Optional: If your system has >= 4.5 GB free RAM with no browser/IDE open, you can test `qwen3.5:4b`, though `qwen3.5:2b` is strongly recommended for smooth 8 GB Windows 11 operation.)*

Verify models & services:

```powershell
ollama list
memurai-cli ping    # Expected: PONG (or redis-cli ping)
```

---

## 5. Python Virtual Environment & Dependencies

In PowerShell, inside the `RAGSystem` directory:

```powershell
# Allow local PowerShell script execution for activating .venv (one-time)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Create Python 3.12 virtual environment
py -3.12 -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Upgrade pip and install application + test dependencies
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

> **Note:** On Windows without an NVIDIA GPU, `pip install torch` installs the standard PyTorch wheel (CPU works automatically with `transformers_minilm` using only ~90 MB RAM). If you have an NVIDIA GPU with CUDA drivers installed, you may optionally install the CUDA wheel from `https://pytorch.org/get-started/locally/`.

---

## 6. Configure `.env` for Windows 11 (8 GB RAM)

1. Copy the pre-tuned 8 GB Windows profile:
   ```powershell
   Copy-Item .env.windows-8gb.example .env
   ```
2. Generate a random 64-character hex JWT secret:
   ```powershell
   .\.venv\Scripts\python -c "import secrets; print(secrets.token_hex(32))"
   ```
3. Open `.env` and update:
   - `JWT_SECRET_KEY=<paste_generated_hex_secret>`
   - `DATABASE_URL=postgresql+psycopg://postgres:YOUR_POSTGRES_PASSWORD@127.0.0.1:5432/ragsystem`
   - `TEST_DATABASE_URL=postgresql+psycopg://postgres:YOUR_POSTGRES_PASSWORD@127.0.0.1:5432/ragsystem_test`

> **Important:** Windows PostgreSQL requires a username and password (`postgres:PASSWORD`) unless you explicitly configured `trust` in `pg_hba.conf`. Using `127.0.0.1` instead of `localhost` avoids Windows IPv6 (`::1`) connection delays.

---

## 7. Initialize Database & Frontend

1. Create `ragsystem` & `ragsystem_test`, enable `pgvector`, and run Alembic migrations:
   ```powershell
   .\.venv\Scripts\python -m Database.migrate --with-test
   ```
2. Install Frontend Node.js dependencies:
   ```powershell
   cd Frontend
   npm install
   cd ..
   ```

---

## 8. Verify Diagnostics & Run Tests

1. Run system diagnostics (verifies Ollama, models, Tesseract auto-detection, memory profile = `low_8gb`, and `celery_pool = solo`):
   ```powershell
   .\.venv\Scripts\python -m llms.diagnostics
   ```
2. Run offline unit tests:
   ```powershell
   .\.venv\Scripts\pytest -m unit -v
   ```
3. Run the full unit + integration test suite:
   ```powershell
   .\.venv\Scripts\pytest -v
   ```
4. Check Frontend TypeScript build:
   ```powershell
   cd Frontend
   npm run lint
   npm run build
   cd ..
   ```

---

## 9. Running the Full Application on Windows 11 (3 PowerShell Windows)

Close unnecessary browser tabs/heavy apps to keep RAM free, then open 3 PowerShell terminals in `RAGSystem`:

- **Terminal 1 — Celery Worker (Windows requires `--pool=solo`):**
  ```powershell
  .\.venv\Scripts\celery -A Workers.celery_app worker --pool=solo --loglevel=info
  ```
- **Terminal 2 — FastAPI Backend (`http://127.0.0.1:8000`):**
  ```powershell
  .\.venv\Scripts\uvicorn Api.main:app --host 127.0.0.1 --port 8000
  ```
- **Terminal 3 — Frontend UI & BFF (`http://127.0.0.1:3000`):**
  ```powershell
  cd Frontend
  npm run build
  npm start
  ```
  *(Using `npm run build` + `npm start` uses less RAM than Vite dev mode on 8 GB systems; `npm run dev` also works for active frontend development.)*

Open in your browser:
- **Web UI:** `http://127.0.0.1:3000`
- **API Docs:** `http://127.0.0.1:8000/api/v1/docs`
- **Health Check:** `http://127.0.0.1:8000/api/v1/health`

---

## 10. Windows 11 (8 GB RAM) Troubleshooting

- **Celery crashes with `ValueError: not enough values to unpack` or `os.fork` errors:**
  Always ensure `CELERY_WORKER_POOL=solo` in `.env` and pass `--pool=solo` when launching Celery on Windows.
- **High RAM usage during large PDF ingestion:**
  Set `DOCLING_ENABLED=false` in `.env` to fall back to lightweight PyMuPDF + Tesseract OCR extraction (~600 MB less peak RAM during PDF ingestion).
- **Ollama request timeout on first query (`ReadTimeout`):**
  On CPU-only 8 GB laptops, cold-loading `qwen3.5:2b` or generating long answers can take 30–90 seconds. `.env.windows-8gb.example` sets `OLLAMA_TIMEOUT_SECONDS=180`; increase to `240` if needed.
- **Tesseract not found:**
  Verify `C:\Program Files\Tesseract-OCR\tesseract.exe` exists, or set `TESSERACT_CMD=C:\path\to\tesseract.exe` in `.env`.
- **Pagefile / Virtual Memory:**
  Keep Windows virtual memory (pagefile) set to **"Automatically manage paging file size for all drives"** in System Properties so temporary model transitions never hit hard allocation failures.
