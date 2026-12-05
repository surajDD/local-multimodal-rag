# API Documentation (`/api/v1`)

All protected routes require `Authorization: Bearer <access_token>`. Tenant ownership is always derived exclusively from the verified JWT subject.

## Authentication

### `POST /api/v1/auth/signup`
Create a user account and receive an access/refresh token pair (`201 Created`).
- **Body:** `{"email": "user@example.com", "password": "...", "full_name": "Optional"}`

### `POST /api/v1/auth/login`
Authenticate credentials (`200 OK`).
- **Body:** `{"email": "user@example.com", "password": "..."}`

### `POST /api/v1/auth/refresh`
Rotate refresh token (`200 OK`). Reusing an already rotated refresh token revokes the entire token family (`401`).
- **Body:** `{"refresh_token": "..."}`

### `POST /api/v1/auth/logout`
Revoke refresh token family and blacklist active access token `jti` in Redis (`200 OK`).
- **Headers:** `Authorization: Bearer <access_token>`
- **Body (optional):** `{"refresh_token": "..."}`

---

## Documents

### `POST /api/v1/documents/upload`
Validate PDF (`%PDF-` signature, MIME, max upload size, page count), store per-tenant, persist DB job, and enqueue Celery task (`202 Accepted`).
- **Headers:** `Authorization: Bearer <access_token>`
- **Form:** `file=@report.pdf` (`multipart/form-data`)
- **Response (`202`):** `{"document_id", "job_id", "filename", "mime_type", "file_size_bytes", "page_count", "status": "queued", "message"}`

### `GET /api/v1/documents`
List documents owned by the authenticated user (`limit`, `offset`).

### `GET /api/v1/documents/{id}`
Retrieve document metadata and latest ingestion job for the owner (`404` if missing or owned by another user).

### `GET /api/v1/documents/{id}/progress`
Retrieve current ingestion stage (`upload`, `validation`, `pdf_extraction`, `ocr`, `table_chart_image_extraction`, `chunking`, `embedding`, `database_storage`, `completed`), `progress_percent` (`0..100`), `stage_details`, `attempt_count`, and `error_message`.

### `DELETE /api/v1/documents/{id}`
Safely delete document, pages, chunks, embeddings (inside PostgreSQL transaction), local stored files, and tenant Redis cache entries.

---

## Question Answering & Health

### `POST /api/v1/answers`
Run tenant-scoped Redis cache lookup + LangGraph Corrective RAG workflow (`200 OK`).
- **Body:** `{"question": "...", "document_ids": ["..."] | null, "top_k": 12 | null, "use_cache": true}`
- **Response:**
  - `answer`: grounded text or insufficient-evidence notice
  - `grounding_status`: `"grounded" | "partial" | "insufficient_evidence"`
  - `citations`: list of `{document_id, document_name, page_start, page_end, chunk_id, evidence_type, extraction_method, extraction_confidence, is_approximate, heading_path}`
  - `supporting_evidence`: retrieved chunks with hybrid and rerank scores
  - `retrieval_statistics`: vector/FTS counts, timings, `retry_count` (`<= 1`), `rewritten_query`, `grade_sufficient`
  - `reranking_information`: backend, model, device, latency, RSS MB, fallback note
  - `cache_status`: hit/miss/exact/semantic metadata
  - `latency_ms`: end-to-end latency

### `GET /api/v1/health`
Check PostgreSQL + `pgvector`, Redis, Ollama daemon + required models, Tesseract binary, and host/process memory.
