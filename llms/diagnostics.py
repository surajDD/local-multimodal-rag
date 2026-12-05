"""Diagnostics utility explaining Ollama models, ps memory state, and runtime runners."""

from __future__ import annotations

import json
import sys
from typing import Any

from Core.config import get_settings
from Core.exceptions import OllamaServiceError
from Core.memory import get_memory_budget_snapshot, resolve_tesseract_cmd
from llms.ollama_manager import OllamaModelManager, get_ollama_manager


def collect_ollama_diagnostics(manager: OllamaModelManager | None = None) -> dict[str, Any]:
    """Collect Ollama version, local models, running ps snapshot, and memory details."""
    settings = get_settings()
    mgr = manager or get_ollama_manager()
    mem = get_memory_budget_snapshot(settings.memory_profile)

    result: dict[str, Any] = {
        "base_url": settings.ollama_base_url,
        "platform": sys.platform,
        "memory_profile": settings.effective_memory_profile,
        "configured": {
            "llm_model": settings.ollama_llm_model,
            "embedding_model": settings.ollama_embedding_model,
            "reranker_model": settings.ollama_reranker_model,
            "reranker_backend": settings.reranker_backend,
            "celery_pool": settings.effective_celery_pool,
            "keep_alive": settings.ollama_keep_alive,
            "num_ctx": settings.ollama_num_ctx,
            "context_max_tokens": settings.context_max_tokens,
            "sequential_model_loading": settings.ollama_sequential_model_loading,
            "unload_on_switch": settings.ollama_unload_on_switch,
        },
        "host_memory": mem,
        "tesseract_path": resolve_tesseract_cmd(settings.tesseract_cmd),
        "ollama_reachable": False,
        "version": None,
        "installed_models": [],
        "running_models": [],
        "required_models_present": {},
        "warnings": [],
    }

    try:
        result["version"] = mgr.get_version()
        result["ollama_reachable"] = True
        installed = mgr.list_local_models()
        running = mgr.list_running_models()
        result["installed_models"] = [
            {
                "name": m.get("name"),
                "size_mb": round((m.get("size") or 0) / (1024**2), 1),
                "family": (m.get("details") or {}).get("family"),
                "quantization": (m.get("details") or {}).get("quantization_level"),
            }
            for m in installed
        ]
        result["running_models"] = [
            {
                "name": m.get("name"),
                "size_mb": round((m.get("size") or 0) / (1024**2), 1),
                "vram_mb": round((m.get("size_vram") or 0) / (1024**2), 1),
                "context_length": m.get("context_length"),
                "expires_at": m.get("expires_at"),
            }
            for m in running
        ]
        required = [
            settings.ollama_llm_model,
            settings.ollama_embedding_model,
            settings.ollama_reranker_model,
        ]
        for req in required:
            result["required_models_present"][req] = mgr.model_exists(req)
            if not result["required_models_present"][req]:
                result["warnings"].append(f"Required Ollama model missing: {req}")

        for rm in running:
            expires = str(rm.get("expires_at") or "")
            if expires.startswith("23") or "forever" in expires.lower() or "0001-01-01" in expires:
                result["warnings"].append(
                    f"Model {rm.get('name')} appears pinned long-term ({expires}); "
                    f"application calls override with keep_alive={settings.ollama_keep_alive}."
                )
        if settings.effective_memory_profile == "low_8gb" and "4b" in settings.ollama_llm_model.lower():
            if mem["host_available_gb"] < 4.2:
                result["warnings"].append(
                    f"8 GB RAM host has {mem['host_available_gb']} GB available while "
                    f"'{settings.ollama_llm_model}' is configured; consider 'qwen3.5:2b' "
                    "or closing background apps to avoid swap thrashing."
                )
    except OllamaServiceError as exc:
        result["warnings"].append(str(exc))

    return result


def main() -> int:
    diag = collect_ollama_diagnostics()
    print(json.dumps(diag, indent=2))
    return 0 if diag["ollama_reachable"] else 1


if __name__ == "__main__":
    sys.exit(main())
