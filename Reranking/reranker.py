"""Verified local reranking adapters (Ollama probe, Transformers Qwen3-Reranker MPS/CUDA/CPU, MiniLM fallback)."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Protocol

import psutil
import torch

from Core.config import Settings, get_settings
from Core.exceptions import AppError, OllamaServiceError
from Core.logging import get_logger
from Core.memory import apply_low_memory_torch_limits, release_process_memory
from Retrieval.hybrid import RetrievedChunk
from llms.ollama_manager import OllamaModelManager, get_ollama_manager

logger = get_logger(__name__)

_QWEN3_SYS_PROMPT = (
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
    'Note that the answer can only be "yes" or "no".'
)
_QWEN3_DEFAULT_INSTRUCT = "Given a query, retrieve relevant passages that answer the query"


class RerankerUnavailableError(AppError):
    status_code = 503
    error_code = "reranker_unavailable"


@dataclass(slots=True)
class RerankOutput:
    items: list[RetrievedChunk]
    backend_used: str
    model_name: str
    device: str
    latency_ms: float
    rss_mb: float
    fallback_reason: str | None = None


class BaseRerankerAdapter(Protocol):
    backend_name: str
    model_name: str
    device: str

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        ...

    def unload(self) -> None:
        ...


def _resolve_torch_device(configured: str) -> str:
    pref = configured.strip().lower()
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    has_cuda = torch.cuda.is_available()
    if pref == "cpu":
        return "cpu"
    if pref == "mps":
        return "mps" if has_mps else "cpu"
    if pref == "cuda":
        return "cuda" if has_cuda else "cpu"
    if has_mps:
        return "mps"
    if has_cuda:
        return "cuda"
    return "cpu"


def _release_torch_memory() -> None:
    release_process_memory()


class OllamaQwen3RerankerAdapter:
    """Adapter that inspects and scores via Ollama logprobs if supported by the runtime."""

    backend_name = "ollama_qwen3"
    device = "ollama"

    def __init__(
        self,
        settings: Settings | None = None,
        ollama_manager: OllamaModelManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ollama = ollama_manager or get_ollama_manager()
        self.model_name = self.settings.ollama_reranker_model

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores: list[float] = []
        raw_spreads: list[float] = []

        for doc_text in passages:
            prompt = (
                f"<|im_start|>system\n{_QWEN3_SYS_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n<Instruct>: {_QWEN3_DEFAULT_INSTRUCT}\n"
                f"<Query>: {query}\n<Document>: {doc_text[:1500]}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            data, _ = self.ollama.generate_raw(
                prompt,
                model=self.model_name,
                raw=True,
                logprobs=True,
                top_logprobs=20,
                options={"temperature": 0.0, "num_predict": 1},
            )
            logprobs = data.get("logprobs")
            if not isinstance(logprobs, list) or not logprobs:
                raise RerankerUnavailableError(
                    f"Ollama model '{self.model_name}' did not return logprobs for scoring."
                )
            first_tok = logprobs[0]
            top_entries = first_tok.get("top_logprobs") or []
            lp_map: dict[str, float] = {
                str(e.get("token", "")).strip().lower(): float(e.get("logprob", -20.0))
                for e in top_entries
            }
            if len(top_entries) >= 2:
                vals = [float(e.get("logprob", 0.0)) for e in top_entries]
                raw_spreads.append(max(vals) - min(vals))

            yes_lp = lp_map.get("yes")
            no_lp = lp_map.get("no")
            if yes_lp is None and no_lp is None:
                # Uniform distribution check
                if raw_spreads and max(raw_spreads) < 1e-4:
                    raise RerankerUnavailableError(
                        f"Ollama model '{self.model_name}' returned uniform degenerate logprobs."
                    )
                raise RerankerUnavailableError(
                    f"Ollama model '{self.model_name}' top_logprobs lacked yes/no scoring tokens."
                )

            y_v = yes_lp if yes_lp is not None else -20.0
            n_v = no_lp if no_lp is not None else -20.0
            m = max(y_v, n_v)
            p_yes = math.exp(y_v - m) / (math.exp(y_v - m) + math.exp(n_v - m))
            scores.append(float(p_yes))

        if raw_spreads and max(raw_spreads) < 1e-4:
            raise RerankerUnavailableError(
                f"Ollama model '{self.model_name}' produced degenerate uniform logits."
            )
        return scores

    def unload(self) -> None:
        self.ollama.unload_model(self.model_name)


class TransformersQwen3RerankerAdapter:
    """Local HuggingFace Transformers adapter for Qwen/Qwen3-Reranker-0.6B with MPS/CPU support."""

    backend_name = "transformers_qwen3"

    def __init__(self, settings: Settings | None = None, *, local_files_only: bool = False) -> None:
        self.settings = settings or get_settings()
        self.model_name = self.settings.reranker_hf_model
        self.device = _resolve_torch_device(self.settings.reranker_device)
        self.local_files_only = local_files_only
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._yes_id: int | None = None
        self._no_id: int | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        try:
            apply_low_memory_torch_limits(self.settings.effective_memory_profile)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                padding_side="left",
                local_files_only=self.local_files_only,
            )
            dtype = torch.float16 if self.device in {"mps", "cuda"} else torch.float32
            self._model = (
                AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    dtype=dtype,
                    local_files_only=self.local_files_only,
                )
                .to(self.device)
                .eval()
            )
            self._yes_id = int(self._tokenizer.convert_tokens_to_ids("yes"))
            self._no_id = int(self._tokenizer.convert_tokens_to_ids("no"))
        except Exception as exc:
            self.unload()
            raise RerankerUnavailableError(
                f"Failed to load Transformers Qwen3 reranker '{self.model_name}': {exc}"
            ) from exc

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        with self._lock:
            self._ensure_loaded()
            assert self._tokenizer is not None and self._model is not None
            assert self._yes_id is not None and self._no_id is not None

            prefix = f"<|im_start|>system\n{_QWEN3_SYS_PROMPT}<|im_end|>\n<|im_start|>user\n"
            suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            batch_size = max(1, self.settings.reranker_batch_size)
            scores: list[float] = []

            for start in range(0, len(passages), batch_size):
                batch_docs = passages[start : start + batch_size]
                texts = [
                    f"{prefix}<Instruct>: {_QWEN3_DEFAULT_INSTRUCT}\n"
                    f"<Query>: {query}\n<Document>: {doc}{suffix}"
                    for doc in batch_docs
                ]
                try:
                    inputs = self._tokenizer(
                        texts,
                        padding=True,
                        truncation=True,
                        max_length=self.settings.reranker_max_length,
                        return_tensors="pt",
                    ).to(self.device)
                    with torch.no_grad():
                        logits = self._model(**inputs).logits[:, -1, :]
                        pair_logits = torch.stack(
                            [logits[:, self._no_id], logits[:, self._yes_id]], dim=1
                        )
                        probs = torch.softmax(pair_logits.float(), dim=1)[:, 1].cpu().tolist()
                    scores.extend(float(p) for p in probs)
                except RuntimeError as exc:
                    if self.device in {"mps", "cuda"}:
                        logger.warning("reranker_gpu_cpu_fallback", device=self.device, error=str(exc))
                        self.device = "cpu"
                        self._model = self._model.float().to("cpu")
                        inputs = inputs.to("cpu")
                        with torch.no_grad():
                            logits = self._model(**inputs).logits[:, -1, :]
                            pair_logits = torch.stack(
                                [logits[:, self._no_id], logits[:, self._yes_id]], dim=1
                            )
                            probs = torch.softmax(pair_logits.float(), dim=1)[:, 1].cpu().tolist()
                        scores.extend(float(p) for p in probs)
                    else:
                        raise
            return scores

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        _release_torch_memory()


class TransformersMiniLMFallbackAdapter:
    """Lightweight MiniLM cross-encoder fallback (~90MB) with MPS/CPU support."""

    backend_name = "transformers_minilm"

    def __init__(self, settings: Settings | None = None, *, local_files_only: bool = False) -> None:
        self.settings = settings or get_settings()
        self.model_name = self.settings.reranker_fallback_model
        self.device = _resolve_torch_device(self.settings.reranker_device)
        self.local_files_only = local_files_only
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        try:
            apply_low_memory_torch_limits(self.settings.effective_memory_profile)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=self.local_files_only
            )
            self._model = (
                AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, local_files_only=self.local_files_only
                )
                .to(self.device)
                .eval()
            )
        except Exception as exc:
            self.unload()
            raise RerankerUnavailableError(
                f"Failed to load MiniLM cross-encoder '{self.model_name}': {exc}"
            ) from exc

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        with self._lock:
            self._ensure_loaded()
            assert self._tokenizer is not None and self._model is not None

            batch_size = max(1, self.settings.reranker_batch_size * 2)
            scores: list[float] = []
            for start in range(0, len(passages), batch_size):
                batch_docs = passages[start : start + batch_size]
                inputs = self._tokenizer(
                    [query] * len(batch_docs),
                    batch_docs,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                with torch.no_grad():
                    logits = self._model(**inputs).logits.squeeze(-1)
                    if logits.ndim == 0:
                        logits = logits.unsqueeze(0)
                    probs = torch.sigmoid(logits.float()).cpu().tolist()
                scores.extend(float(p) for p in probs)
            return scores

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        _release_torch_memory()


class VerifiedRerankerService:
    """Orchestrates verified local reranking with automatic backend probe and memory release."""

    def __init__(
        self,
        settings: Settings | None = None,
        ollama_manager: OllamaModelManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ollama = ollama_manager or get_ollama_manager()
        self._lock = threading.Lock()
        self._ollama_supported: bool | None = None
        self._ollama_probe_reason: str | None = None

    def _probe_ollama_reranker(self) -> tuple[bool, str | None]:
        if self._ollama_supported is not None:
            return self._ollama_supported, self._ollama_probe_reason

        adapter = OllamaQwen3RerankerAdapter(self.settings, self.ollama)
        try:
            scores = adapter.score_pairs(
                "What is the capital of France?",
                [
                    "Paris is the capital of France.",
                    "Bananas are yellow tropical fruits.",
                ],
            )
            if len(scores) == 2 and scores[0] > scores[1] + 0.05:
                self._ollama_supported = True
                self._ollama_probe_reason = None
            else:
                self._ollama_supported = False
                self._ollama_probe_reason = (
                    f"Ollama reranker failed discrimination probe: scores={scores}"
                )
        except (RerankerUnavailableError, OllamaServiceError) as exc:
            self._ollama_supported = False
            self._ollama_probe_reason = str(exc)
        return self._ollama_supported, self._ollama_probe_reason

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> RerankOutput:
        limit = top_k or self.settings.reranker_top_k
        if not candidates:
            return RerankOutput(
                items=[],
                backend_used="none",
                model_name="none",
                device="none",
                latency_ms=0.0,
                rss_mb=round(psutil.Process().memory_info().rss / (1024**2), 2),
            )

        started = time.perf_counter()
        passages = [c.content for c in candidates]
        backend_pref = self.settings.reranker_backend.strip().lower()
        fallback_reason: str | None = None

        adapter: BaseRerankerAdapter | None = None
        scores: list[float] | None = None

        if backend_pref == "ollama":
            adapter = OllamaQwen3RerankerAdapter(self.settings, self.ollama)
            scores = adapter.score_pairs(query, passages)
        elif backend_pref == "transformers_qwen3":
            if self.settings.ollama_sequential_model_loading and self.settings.ollama_unload_on_switch:
                self.ollama.unload_other_models("")
            adapter = TransformersQwen3RerankerAdapter(self.settings)
            scores = adapter.score_pairs(query, passages)
        elif backend_pref == "transformers_minilm":
            if self.settings.ollama_sequential_model_loading and self.settings.ollama_unload_on_switch:
                self.ollama.unload_other_models("")
            adapter = TransformersMiniLMFallbackAdapter(self.settings)
            scores = adapter.score_pairs(query, passages)
        else:
            # 'auto': inspect Ollama first (cached probe), then local Qwen3-Reranker Transformers, then MiniLM fallback
            ollama_ok, probe_err = self._probe_ollama_reranker()
            if ollama_ok:
                adapter = OllamaQwen3RerankerAdapter(self.settings, self.ollama)
                scores = adapter.score_pairs(query, passages)
            else:
                fallback_reason = probe_err
                if self.settings.ollama_sequential_model_loading and self.settings.ollama_unload_on_switch:
                    self.ollama.unload_other_models("")
                resolved_dev = _resolve_torch_device(self.settings.reranker_device)
                avail_gb = psutil.virtual_memory().available / (1024**3)
                prefer_minilm = (
                    self.settings.effective_memory_profile == "low_8gb"
                    and resolved_dev == "cpu"
                    and avail_gb < 4.5
                )
                if prefer_minilm:
                    logger.info(
                        "low_memory_8gb_minilm_reranker_selected",
                        available_gb=round(avail_gb, 2),
                    )
                    fallback_reason = f"{probe_err}; low_8gb_memory_profile_minilm"
                    adapter = TransformersMiniLMFallbackAdapter(self.settings)
                    scores = adapter.score_pairs(query, passages)
                else:
                    try:
                        adapter = TransformersQwen3RerankerAdapter(self.settings)
                        scores = adapter.score_pairs(query, passages)
                    except RerankerUnavailableError as qwen_exc:
                        logger.warning("qwen3_transformers_reranker_fallback_to_minilm", error=str(qwen_exc))
                        fallback_reason = f"{probe_err}; Qwen3 HF unavailable: {qwen_exc}"
                        adapter = TransformersMiniLMFallbackAdapter(self.settings)
                        scores = adapter.score_pairs(query, passages)

        assert adapter is not None and scores is not None
        for item, sc in zip(candidates, scores):
            item.rerank_score = round(float(sc), 4)

        sorted_items = sorted(
            candidates,
            key=lambda x: (x.rerank_score if x.rerank_score is not None else 0.0, x.hybrid_score),
            reverse=True,
        )[:limit]

        backend_used = adapter.backend_name
        model_name = adapter.model_name
        device = adapter.device

        if self.settings.reranker_unload_after_use:
            adapter.unload()

        wall_ms = round((time.perf_counter() - started) * 1000.0, 2)
        rss_mb = round(psutil.Process().memory_info().rss / (1024**2), 2)
        logger.info(
            "reranking_completed",
            backend=backend_used,
            model=model_name,
            device=device,
            candidates=len(candidates),
            returned=len(sorted_items),
            latency_ms=wall_ms,
            rss_mb=rss_mb,
            fallback_reason=fallback_reason,
        )
        return RerankOutput(
            items=sorted_items,
            backend_used=backend_used,
            model_name=model_name,
            device=device,
            latency_ms=wall_ms,
            rss_mb=rss_mb,
            fallback_reason=fallback_reason,
        )


_reranker_lock = threading.Lock()
_reranker_singleton: VerifiedRerankerService | None = None


def get_reranker_service() -> VerifiedRerankerService:
    """Return process-wide singleton VerifiedRerankerService (caches Ollama probe result)."""
    global _reranker_singleton
    with _reranker_lock:
        if _reranker_singleton is None:
            _reranker_singleton = VerifiedRerankerService()
        return _reranker_singleton
