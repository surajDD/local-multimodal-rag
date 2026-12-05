"""System health check probes for PostgreSQL+pgvector, Redis, Ollama, Tesseract, and RAM."""

from __future__ import annotations

import subprocess
from typing import Any

import redis
from sqlalchemy import create_engine, text

from Core.config import Settings, get_settings
from Core.exceptions import OllamaServiceError
from Core.memory import get_memory_budget_snapshot, resolve_tesseract_cmd
from llms.ollama_manager import OllamaModelManager, get_ollama_manager


def check_postgres(settings: Settings) -> dict[str, Any]:
    """Verify PostgreSQL connectivity and pgvector availability."""
    try:
        engine = create_engine(settings.database_url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            ext_row = conn.execute(
                text(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
                )
            ).fetchone()
            avail_row = conn.execute(
                text(
                    "SELECT default_version FROM pg_available_extensions WHERE name = 'vector'"
                )
            ).fetchone()
        engine.dispose()
        return {
            "status": "ok" if ext_row else "degraded",
            "pgvector_installed": ext_row is not None,
            "pgvector_version": ext_row[0] if ext_row else None,
            "pgvector_available": avail_row[0] if avail_row else None,
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def check_redis(settings: Settings) -> dict[str, Any]:
    """Verify Redis connectivity via PING."""
    try:
        client = redis.Redis.from_url(settings.redis_url, socket_connect_timeout=3)
        pong = bool(client.ping())
        info = client.info(section="memory")
        client.close()
        return {
            "status": "ok" if pong else "error",
            "ping": pong,
            "used_memory_human": info.get("used_memory_human"),
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def check_ollama(
    settings: Settings, manager: OllamaModelManager | None = None
) -> dict[str, Any]:
    """Verify Ollama reachability, required models, and current loaded memory."""
    mgr = manager or get_ollama_manager()
    try:
        version = mgr.get_version()
        required = {
            "llm": settings.ollama_llm_model,
            "embedding": settings.ollama_embedding_model,
            "reranker": settings.ollama_reranker_model,
        }
        models_status = {
            role: {"name": name, "available": mgr.model_exists(name)}
            for role, name in required.items()
        }
        all_present = all(item["available"] for item in models_status.values())
        running = mgr.list_running_models()
        return {
            "status": "ok" if all_present else "degraded",
            "version": version,
            "keep_alive_default": settings.ollama_keep_alive,
            "num_ctx": settings.ollama_num_ctx,
            "models": models_status,
            "running_models": [
                {
                    "name": m.get("name"),
                    "size_mb": round((m.get("size") or 0) / (1024**2), 1),
                    "expires_at": m.get("expires_at"),
                }
                for m in running
            ],
        }
    except OllamaServiceError as exc:
        return {"status": "error", "error": str(exc)}


def check_tesseract(settings: Settings) -> dict[str, Any]:
    """Verify Tesseract OCR binary availability."""
    cmd_path = resolve_tesseract_cmd(settings.tesseract_cmd)
    if not cmd_path:
        return {"status": "error", "error": f"'{settings.tesseract_cmd}' not found in PATH or standard install directories"}
    try:
        proc = subprocess.run(
            [cmd_path, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        first_line = (proc.stdout or proc.stderr or "").splitlines()[0:1]
        return {
            "status": "ok" if proc.returncode == 0 else "error",
            "path": cmd_path,
            "version": first_line[0] if first_line else "unknown",
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def run_full_health_check(
    settings: Settings | None = None,
    manager: OllamaModelManager | None = None,
) -> dict[str, Any]:
    """Run all infrastructure health checks and summarize overall status."""
    cfg = settings or get_settings()
    pg = check_postgres(cfg)
    rd = check_redis(cfg)
    ol = check_ollama(cfg, manager=manager)
    ocr = check_tesseract(cfg)

    mem = get_memory_budget_snapshot(cfg.memory_profile)
    mem["celery_worker_pool"] = cfg.effective_celery_pool
    mem["reranker_backend"] = cfg.reranker_backend

    components = {
        "postgres": pg,
        "redis": rd,
        "ollama": ol,
        "tesseract": ocr,
    }
    statuses = [c["status"] for c in components.values()]
    if "error" in statuses:
        overall = "degraded" if pg["status"] == "ok" and rd["status"] == "ok" else "unhealthy"
    elif "degraded" in statuses:
        overall = "degraded"
    else:
        overall = "healthy"

    return {
        "status": overall,
        "components": components,
        "memory": mem,
    }
