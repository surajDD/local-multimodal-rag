"""Application configuration powered by pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from Core.memory import detect_memory_profile, resolve_celery_pool


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Local Multimodal RAG"
    app_env: str = "development"
    app_debug: bool = False
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"
    log_json: bool = False

    # Security & Authentication
    jwt_secret_key: str = Field(
        default="dev-insecure-change-me-at-least-32-chars-long",
        min_length=32,
    )
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = Field(default=15, ge=1, le=1440)
    refresh_token_expire_days: int = Field(default=7, ge=1, le=90)
    rate_limit_per_minute: int = Field(default=60, ge=1)
    auth_rate_limit_per_minute: int = Field(default=20, ge=1)

    # File Upload & Storage
    storage_root: Path = Path("./storage_data")
    max_upload_size_bytes: int = Field(default=10_485_760, ge=1024)
    allowed_mime_types: str = (
        "application/pdf,"
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document,"
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,"
        "application/vnd.ms-excel,"
        "application/msexcel,"
        "application/x-msexcel,"
        "application/x-excel"
    )
    max_pdf_pages: int = Field(default=200, ge=1)
    max_spreadsheet_sheets: int = Field(default=100, ge=1, le=500)
    max_spreadsheet_rows_per_sheet: int = Field(default=50_000, ge=100)

    # PostgreSQL + pgvector
    database_url: str = "postgresql+psycopg://localhost:5432/ragsystem"
    test_database_url: str = "postgresql+psycopg://localhost:5432/ragsystem_test"
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=5, ge=0, le=50)

    # Cross-platform Runtime & Memory Profile
    memory_profile: str = "auto"  # auto | standard | low_8gb

    # Redis & Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    celery_worker_pool: str = "auto"  # auto | prefork | solo | threads
    celery_worker_concurrency: int = Field(default=1, ge=1, le=8)
    celery_task_time_limit: int = Field(default=1800, ge=60)
    celery_task_soft_time_limit: int = Field(default=1500, ge=30)

    # Ollama Local Models
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "qwen3.5:4b"
    ollama_embedding_model: str = "qwen3-embedding:0.6b"
    ollama_reranker_model: str = "dengcao/Qwen3-Reranker-0.6B:Q8_0"
    ollama_keep_alive: str = "5m"
    ollama_num_ctx: int = Field(default=4096, ge=512, le=32768)
    ollama_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    ollama_top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    ollama_top_k: int = Field(default=40, ge=1, le=200)
    ollama_repeat_penalty: float = Field(default=1.05, ge=0.5, le=2.0)
    ollama_max_tokens: int = Field(default=1024, ge=64, le=8192)
    ollama_enable_thinking: bool = False
    ollama_timeout_seconds: float = Field(default=120.0, ge=5.0)
    ollama_connect_timeout_seconds: float = Field(default=10.0, ge=1.0)
    ollama_max_concurrency: int = Field(default=1, ge=1, le=4)
    ollama_sequential_model_loading: bool = True
    ollama_unload_on_switch: bool = True
    ollama_num_gpu: int = -1
    ollama_num_thread: int = Field(default=0, ge=0, le=64)

    # Embeddings
    embedding_expected_dimension: int = Field(default=1024, ge=64, le=8192)
    embedding_batch_size: int = Field(default=8, ge=1, le=64)
    embedding_verify_on_startup: bool = True

    # Reranking
    reranker_backend: str = "auto"  # auto | transformers_qwen3 | transformers_minilm | ollama
    reranker_hf_model: str = "Qwen/Qwen3-Reranker-0.6B"
    reranker_fallback_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_device: str = "auto"  # auto | mps | cuda | cpu
    reranker_batch_size: int = Field(default=4, ge=1, le=32)
    reranker_max_length: int = Field(default=1024, ge=128, le=4096)
    reranker_top_k: int = Field(default=8, ge=1, le=50)
    reranker_unload_after_use: bool = True

    # Ingestion & OCR
    docling_enabled: bool = True
    pdf_render_dpi: int = Field(default=150, ge=72, le=300)
    ocr_min_text_chars_per_page: int = Field(default=80, ge=0)
    ocr_language: str = "eng"
    tesseract_cmd: str = "tesseract"
    enable_vision_chart_extraction: bool = True
    max_vision_figures_per_doc: int = Field(default=20, ge=0, le=100)
    vision_max_tokens: int = Field(default=1536, ge=256, le=4096)

    # Chunking
    chunking_strategy: str = "parent_child"  # parent_child | normal | semantic
    parent_chunk_min_tokens: int = Field(default=800, ge=100)
    parent_chunk_max_tokens: int = Field(default=1200, ge=200)
    child_chunk_min_tokens: int = Field(default=250, ge=50)
    child_chunk_max_tokens: int = Field(default=350, ge=100)
    normal_chunk_min_tokens: int = Field(default=500, ge=100)
    normal_chunk_max_tokens: int = Field(default=700, ge=150)
    chunk_overlap_tokens: int = Field(default=90, ge=0, le=400)

    # Retrieval & Corrective RAG
    retrieval_top_k: int = Field(default=12, ge=1, le=50)
    retrieval_vector_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    retrieval_fts_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    corrective_max_retries: int = Field(default=1, ge=0, le=1)
    min_evidence_score: float = Field(default=0.25, ge=0.0, le=1.0)
    context_max_tokens: int = Field(default=3000, ge=500, le=16000)

    # Redis Caching
    cache_exact_ttl_seconds: int = Field(default=3600, ge=0)
    cache_semantic_enabled: bool = True
    cache_semantic_threshold: float = Field(default=0.92, ge=0.5, le=1.0)
    cache_semantic_ttl_seconds: int = Field(default=1800, ge=0)
    prompt_version: str = "v1"

    # AI Guardrails & Daily Audit Logging
    guardrail_enabled: bool = True
    guardrail_log_dir: Path = Path("./logs")
    guardrail_audit_enabled: bool = True
    guardrail_audit_db_enabled: bool = True
    guardrail_policy_file: Path = Path("./Guardrails/policy_overrides.json")
    guardrail_max_question_length: int = Field(default=2000, ge=32, le=10000)
    guardrail_min_question_length: int = Field(default=2, ge=1, le=50)
    guardrail_block_direct_injection: bool = True
    guardrail_pii_enabled: bool = True
    guardrail_pii_policy: str = "redact"  # redact | flag | block
    guardrail_strict_citation_check: bool = True
    guardrail_strict_numerical_check: bool = True
    guardrail_max_pdf_xref_objects: int = Field(default=50000, ge=100)
    guardrail_max_uncompressed_text_bytes: int = Field(default=20_000_000, ge=100_000)

    @field_validator("ollama_keep_alive")
    @classmethod
    def forbid_forever_keep_alive(cls, value: str) -> str:
        """Never preserve 'Forever' / -1 residency in application configuration."""
        cleaned = value.strip()
        if cleaned.lower() in {"-1", "forever", "inf", "infinite", ""}:
            return "5m"
        return cleaned

    @model_validator(mode="after")
    def apply_low_memory_profile_defaults(self) -> "Settings":
        """Auto-tune unset defaults when running in low_8gb mode (<= 9.5 GB host RAM)."""
        if self.effective_memory_profile != "low_8gb":
            return self

        low_mem_defaults: dict[str, object] = {
            "db_pool_size": 3,
            "db_max_overflow": 2,
            "celery_worker_concurrency": 1,
            "ollama_keep_alive": "2m",
            "ollama_num_ctx": 2048,
            "ollama_max_tokens": 768,
            "ollama_max_concurrency": 1,
            "ollama_sequential_model_loading": True,
            "ollama_unload_on_switch": True,
            "embedding_batch_size": 4,
            "reranker_backend": "transformers_minilm",
            "reranker_batch_size": 2,
            "reranker_max_length": 512,
            "reranker_top_k": 6,
            "reranker_unload_after_use": True,
            "pdf_render_dpi": 120,
            "max_vision_figures_per_doc": 8,
            "vision_max_tokens": 1024,
            "retrieval_top_k": 8,
            "context_max_tokens": 1600,
        }
        for field_name, tuned_val in low_mem_defaults.items():
            if field_name not in self.model_fields_set:
                object.__setattr__(self, field_name, tuned_val)
        return self

    @property
    def effective_memory_profile(self) -> str:
        """Resolved memory profile ('standard' or 'low_8gb')."""
        return detect_memory_profile(self.memory_profile)

    @property
    def effective_celery_pool(self) -> str:
        """Resolved Celery pool ('solo' on Windows, 'prefork' on macOS/Linux unless overridden)."""
        return resolve_celery_pool(self.celery_worker_pool)

    @property
    def allowed_mime_type_list(self) -> List[str]:
        return [item.strip().lower() for item in self.allowed_mime_types.split(",") if item.strip()]

    @property
    def storage_root_resolved(self) -> Path:
        return self.storage_root.expanduser().resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
