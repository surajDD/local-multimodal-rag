"""Centralized Ollama HTTP client and model lifecycle manager for Apple Silicon and 8 GB hosts."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import psutil

from Core.config import Settings, get_settings
from Core.exceptions import (
    OllamaModelNotFoundError,
    OllamaServiceError,
    OllamaTimeoutError,
)
from Core.logging import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class InferenceMetrics:
    """Latency, loading, token, and memory metrics for an Ollama request."""

    model: str
    operation: str
    wall_ms: float
    load_ms: float
    prompt_eval_count: int = 0
    eval_count: int = 0
    used_cpu_fallback: bool = False
    process_rss_mb: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class OllamaModelManager:
    """Centralized, thread-safe Ollama client with sequential model lifecycle control.

    Design goals for 8 GB Windows / 16 GB M1 memory safety:
    - Never leave models pinned with keep_alive='Forever' (defaults to 5m standard / 2m low_8gb).
    - Serialize heavy model calls and optionally unload other loaded Ollama models
      before switching between embedding, reranking, and generation workloads.
    - Never automatically pull missing models during API requests.
    - Detect GPU/MLX/CUDA failures or OOM and provide CPU fallback (`num_gpu: 0`) where supported.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._semaphore = threading.BoundedSemaphore(self.settings.ollama_max_concurrency)
        self._state_lock = threading.Lock()
        self._last_metrics: list[InferenceMetrics] = []
        self._timeout = httpx.Timeout(
            timeout=self.settings.ollama_timeout_seconds,
            connect=self.settings.ollama_connect_timeout_seconds,
        )

    def _client(self) -> httpx.Client:
        return httpx.Client(base_url=self.settings.ollama_base_url, timeout=self._timeout)

    def list_local_models(self) -> list[dict[str, Any]]:
        """Query /api/tags for locally installed Ollama models."""
        try:
            with self._client() as client:
                resp = client.get("/api/tags")
                resp.raise_for_status()
                data = resp.json()
                return list(data.get("models", []))
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError("Timed out querying Ollama /api/tags") from exc
        except httpx.HTTPError as exc:
            raise OllamaServiceError(f"Failed to query Ollama /api/tags: {exc}") from exc

    def list_running_models(self) -> list[dict[str, Any]]:
        """Query /api/ps for currently loaded models and their runtime memory."""
        try:
            with self._client() as client:
                resp = client.get("/api/ps")
                resp.raise_for_status()
                data = resp.json()
                return list(data.get("models", []))
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError("Timed out querying Ollama /api/ps") from exc
        except httpx.HTTPError as exc:
            raise OllamaServiceError(f"Failed to query Ollama /api/ps: {exc}") from exc

    def show_model(self, model_name: str) -> dict[str, Any]:
        """Inspect model metadata and capabilities via /api/show."""
        return self._post_json("/api/show", {"name": model_name}, model_name=model_name)

    def get_version(self) -> str:
        """Return running Ollama server version string."""
        try:
            with self._client() as client:
                resp = client.get("/api/version")
                resp.raise_for_status()
                return str(resp.json().get("version", "unknown"))
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError("Timed out querying Ollama /api/version") from exc
        except httpx.HTTPError as exc:
            raise OllamaServiceError(f"Ollama service unreachable: {exc}") from exc

    def model_exists(self, model_name: str) -> bool:
        """Check whether the exact or tagged model exists locally without pulling."""
        installed = {m.get("name", "") for m in self.list_local_models()}
        if model_name in installed:
            return True
        if ":" not in model_name and f"{model_name}:latest" in installed:
            return True
        return False

    def unload_model(self, model_name: str) -> bool:
        """Unload a loaded Ollama model immediately via keep_alive=0."""
        endpoint = "/api/embed" if "embedding" in model_name.lower() else "/api/generate"
        payload: dict[str, Any] = {"model": model_name, "keep_alive": 0}
        if endpoint == "/api/embed":
            payload["input"] = ""
        try:
            with self._client() as client:
                resp = client.post(endpoint, json=payload)
                if resp.status_code == 200:
                    logger.info("ollama_model_unloaded", model=model_name, endpoint=endpoint)
                    return True
                # Fallback to /api/generate if /api/embed failed on non-embed model
                if endpoint != "/api/generate":
                    resp2 = client.post("/api/generate", json={"model": model_name, "keep_alive": 0})
                    if resp2.status_code == 200:
                        return True
        except httpx.HTTPError as exc:
            logger.warning("ollama_unload_warning", model=model_name, error=str(exc))
        return False

    def unload_other_models(self, target_model: str) -> list[str]:
        """Unload any loaded Ollama models other than target_model to conserve M1 RAM."""
        unloaded: list[str] = []
        try:
            running = self.list_running_models()
        except OllamaServiceError:
            return unloaded

        for item in running:
            name = item.get("name") or item.get("model")
            if name and name != target_model:
                if self.unload_model(name):
                    unloaded.append(name)
        return unloaded

    def prepare_for_model(self, target_model: str) -> None:
        """Ensure target_model fits comfortably by unloading conflicting models if enabled."""
        if not self.settings.ollama_sequential_model_loading:
            return
        if self.settings.ollama_unload_on_switch:
            self.unload_other_models(target_model)

    def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
        keep_alive: str | None = None,
    ) -> tuple[list[list[float]], InferenceMetrics]:
        """Generate embeddings via /api/embed with sequential lifecycle management."""
        target_model = model or self.settings.ollama_embedding_model
        effective_keep_alive = keep_alive or self.settings.ollama_keep_alive

        with self._semaphore:
            self.prepare_for_model(target_model)
            payload: dict[str, Any] = {
                "model": target_model,
                "input": texts,
                "keep_alive": effective_keep_alive,
            }
            embed_opts: dict[str, Any] = {}
            if self.settings.ollama_num_gpu >= 0:
                embed_opts["num_gpu"] = self.settings.ollama_num_gpu
            if self.settings.ollama_num_thread > 0:
                embed_opts["num_thread"] = self.settings.ollama_num_thread
            if embed_opts:
                payload["options"] = embed_opts

            started = time.perf_counter()
            used_cpu_fallback = False
            try:
                data = self._post_json("/api/embed", payload, model_name=target_model)
            except OllamaServiceError as exc:
                if self._should_retry_cpu(exc, payload):
                    used_cpu_fallback = True
                    payload["options"] = {**payload.get("options", {}), "num_gpu": 0}
                    data = self._post_json("/api/embed", payload, model_name=target_model)
                else:
                    raise

            wall_ms = (time.perf_counter() - started) * 1000.0
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(texts):
                raise OllamaServiceError(
                    f"Malformed /api/embed response from {target_model}: expected {len(texts)} vectors."
                )

            metrics = self._record_metrics(
                model=target_model,
                operation="embed",
                wall_ms=wall_ms,
                data=data,
                used_cpu_fallback=used_cpu_fallback,
                extra={"batch_size": len(texts)},
            )
            return embeddings, metrics

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        keep_alive: str | None = None,
        num_ctx: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        max_tokens: int | None = None,
        think: bool | None = None,
        extra_options: dict[str, Any] | None = None,
    ) -> tuple[str, InferenceMetrics]:
        """Run chat completion via /api/chat with safe defaults for MLX and GGUF runners."""
        target_model = model or self.settings.ollama_llm_model
        effective_keep_alive = keep_alive or self.settings.ollama_keep_alive
        effective_think = (
            self.settings.ollama_enable_thinking if think is None else think
        )

        options: dict[str, Any] = {
            "num_ctx": num_ctx or self.settings.ollama_num_ctx,
            "temperature": (
                self.settings.ollama_temperature if temperature is None else temperature
            ),
            "top_p": self.settings.ollama_top_p if top_p is None else top_p,
            "top_k": self.settings.ollama_top_k if top_k is None else top_k,
            "repeat_penalty": (
                self.settings.ollama_repeat_penalty
                if repeat_penalty is None
                else repeat_penalty
            ),
            "num_predict": max_tokens or self.settings.ollama_max_tokens,
        }
        if self.settings.ollama_num_gpu >= 0:
            options["num_gpu"] = self.settings.ollama_num_gpu
        if self.settings.ollama_num_thread > 0:
            options["num_thread"] = self.settings.ollama_num_thread
        if extra_options:
            options.update(extra_options)

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "think": effective_think,
            "keep_alive": effective_keep_alive,
            "options": options,
        }

        with self._semaphore:
            self.prepare_for_model(target_model)
            started = time.perf_counter()
            used_cpu_fallback = False
            try:
                data = self._post_json("/api/chat", payload, model_name=target_model)
            except OllamaServiceError as exc:
                if self._should_retry_cpu(exc, payload):
                    used_cpu_fallback = True
                    payload["options"]["num_gpu"] = 0
                    data = self._post_json("/api/chat", payload, model_name=target_model)
                else:
                    raise

            wall_ms = (time.perf_counter() - started) * 1000.0
            message = data.get("message")
            if not isinstance(message, dict) or "content" not in message:
                raise OllamaServiceError(f"Malformed /api/chat response from {target_model}")

            content = str(message.get("content") or "").strip()
            metrics = self._record_metrics(
                model=target_model,
                operation="chat",
                wall_ms=wall_ms,
                data=data,
                used_cpu_fallback=used_cpu_fallback,
            )
            return content, metrics

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        max_tokens: int | None = None,
        think: bool = False,
    ) -> tuple[dict[str, Any], InferenceMetrics]:
        """Execute chat and parse JSON safely without relying on MLX `format: json`.

        Note: Ollama's MLX runner for qwen3.5:4b returns HTTP 501 for `format: "json"`,
        so we instruct strict JSON output and extract/repair the JSON object reliably.
        """
        raw_text, metrics = self.chat(
            messages,
            model=model,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=repeat_penalty,
            max_tokens=max_tokens,
            think=think,
        )
        parsed = extract_json_object(raw_text)
        return parsed, metrics

    def generate_raw(
        self,
        prompt: str,
        *,
        model: str,
        raw: bool = True,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str | None = None,
    ) -> tuple[dict[str, Any], InferenceMetrics]:
        """Call /api/generate directly (used for probing / logprobs inspection)."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "raw": raw,
            "stream": False,
            "keep_alive": keep_alive or self.settings.ollama_keep_alive,
            "options": options or {},
        }
        if logprobs:
            payload["logprobs"] = True
        if top_logprobs is not None:
            payload["top_logprobs"] = top_logprobs

        with self._semaphore:
            self.prepare_for_model(model)
            started = time.perf_counter()
            data = self._post_json("/api/generate", payload, model_name=model)
            wall_ms = (time.perf_counter() - started) * 1000.0
            metrics = self._record_metrics(
                model=model,
                operation="generate",
                wall_ms=wall_ms,
                data=data,
                used_cpu_fallback=False,
            )
            return data, metrics

    def get_recent_metrics(self, limit: int = 20) -> list[InferenceMetrics]:
        with self._state_lock:
            return list(self._last_metrics[-limit:])

    def _should_retry_cpu(self, exc: OllamaServiceError, payload: dict[str, Any]) -> bool:
        opts = payload.get("options", {})
        if opts.get("num_gpu") == 0:
            return False
        msg = str(exc).lower()
        return any(
            token in msg
            for token in (
                "out of memory",
                "oom",
                "metal",
                "mlx",
                "cuda",
                "vulkan",
                "vram",
                "gpu",
                "alloc",
                "buffer",
            )
        )

    def _post_json(
        self, path: str, payload: dict[str, Any], *, model_name: str
    ) -> dict[str, Any]:
        try:
            with self._client() as client:
                resp = client.post(path, json=payload)
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama request {path} timed out for model '{model_name}'"
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaServiceError(
                f"Cannot connect to Ollama at {self.settings.ollama_base_url}: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaServiceError(f"Ollama HTTP transport error on {path}: {exc}") from exc

        if resp.status_code == 404:
            raise OllamaModelNotFoundError(
                f"Ollama model or endpoint not found for '{model_name}' on {path}: {resp.text}"
            )

        if resp.status_code >= 400:
            body_text = resp.text
            if "not found" in body_text.lower() and "model" in body_text.lower():
                raise OllamaModelNotFoundError(
                    f"Ollama model '{model_name}' is not installed locally: {body_text}"
                )
            raise OllamaServiceError(
                f"Ollama error HTTP {resp.status_code} on {path} for '{model_name}': {body_text}"
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise OllamaServiceError(
                f"Malformed non-JSON response from Ollama {path}: {resp.text[:200]}"
            ) from exc

        if not isinstance(data, dict):
            raise OllamaServiceError(f"Unexpected Ollama response shape on {path}")
        if "error" in data and data["error"]:
            err = str(data["error"])
            if "not found" in err.lower():
                raise OllamaModelNotFoundError(f"Ollama model '{model_name}' not found: {err}")
            raise OllamaServiceError(f"Ollama reported error for '{model_name}': {err}")
        return data

    def _record_metrics(
        self,
        *,
        model: str,
        operation: str,
        wall_ms: float,
        data: dict[str, Any],
        used_cpu_fallback: bool,
        extra: dict[str, Any] | None = None,
    ) -> InferenceMetrics:
        load_ns = float(data.get("load_duration") or 0.0)
        rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
        metric = InferenceMetrics(
            model=model,
            operation=operation,
            wall_ms=round(wall_ms, 2),
            load_ms=round(load_ns / 1_000_000.0, 2),
            prompt_eval_count=int(data.get("prompt_eval_count") or 0),
            eval_count=int(data.get("eval_count") or 0),
            used_cpu_fallback=used_cpu_fallback,
            process_rss_mb=round(rss_mb, 2),
            extra=extra or {},
        )
        with self._state_lock:
            self._last_metrics.append(metric)
            if len(self._last_metrics) > 200:
                self._last_metrics = self._last_metrics[-200:]
        logger.info(
            "ollama_inference",
            model=metric.model,
            operation=metric.operation,
            wall_ms=metric.wall_ms,
            load_ms=metric.load_ms,
            prompt_tokens=metric.prompt_eval_count,
            eval_tokens=metric.eval_count,
            cpu_fallback=metric.used_cpu_fallback,
            rss_mb=metric.process_rss_mb,
        )
        return metric


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from LLM text, handling markdown fences or thinking residue."""
    cleaned = raw_text.strip()
    # Strip <think>...</think> blocks if any leaked
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    # Strip ```json ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost {...}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise OllamaServiceError(
                f"Model returned invalid JSON object: {exc}; snippet={candidate[:200]}"
            ) from exc

    raise OllamaServiceError(f"Model output did not contain a JSON object: {cleaned[:200]}")


_manager_lock = threading.Lock()
_manager_singleton: OllamaModelManager | None = None


def get_ollama_manager() -> OllamaModelManager:
    """Return process-wide singleton OllamaModelManager."""
    global _manager_singleton
    with _manager_lock:
        if _manager_singleton is None:
            _manager_singleton = OllamaModelManager()
        return _manager_singleton
