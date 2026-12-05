"""Local embedding service using qwen3-embedding:0.6b with runtime dimension verification."""

from __future__ import annotations

import math
import threading

from Core.config import Settings, get_settings
from Core.exceptions import DimensionMismatchError
from Core.logging import get_logger
from llms.ollama_manager import OllamaModelManager, get_ollama_manager

logger = get_logger(__name__)


def l2_normalize(vector: list[float]) -> list[float]:
    """Normalize vector to unit L2 length for cosine similarity stability."""
    sq_sum = sum(v * v for v in vector)
    if sq_sum <= 0.0:
        return vector
    norm = math.sqrt(sq_sum)
    return [float(v / norm) for v in vector]


class EmbeddingService:
    """Generates and validates local embeddings via OllamaModelManager."""

    def __init__(
        self,
        settings: Settings | None = None,
        ollama_manager: OllamaModelManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ollama = ollama_manager or get_ollama_manager()
        self._lock = threading.Lock()
        self._verified_dim: int | None = None

    def verify_runtime_dimension(self) -> int:
        """Query the embedding model directly and confirm its actual output dimension."""
        with self._lock:
            if self._verified_dim is not None:
                return self._verified_dim

            vectors, metrics = self.ollama.embed(
                ["dimension verification probe"],
                model=self.settings.ollama_embedding_model,
            )
            if not vectors or not vectors[0]:
                raise DimensionMismatchError(
                    f"Embedding model '{self.settings.ollama_embedding_model}' returned empty vector"
                )
            actual_dim = len(vectors[0])
            expected = self.settings.embedding_expected_dimension
            if actual_dim != expected:
                raise DimensionMismatchError(
                    f"Embedding model '{self.settings.ollama_embedding_model}' returned "
                    f"{actual_dim} dimensions, but pgvector schema expects {expected}."
                )
            self._verified_dim = actual_dim
            logger.info(
                "embedding_dimension_verified",
                model=self.settings.ollama_embedding_model,
                dimension=actual_dim,
                load_ms=metrics.load_ms,
                wall_ms=metrics.wall_ms,
            )
            return actual_dim

    def embed_texts(self, texts: list[str]) -> tuple[list[list[float]], int]:
        """Embed texts in memory-safe batches and validate every vector's dimension."""
        if not texts:
            dim = self.verify_runtime_dimension()
            return [], dim

        verified_dim = self.verify_runtime_dimension()
        batch_size = max(1, self.settings.embedding_batch_size)
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + batch_size]]
            raw_vecs, _ = self.ollama.embed(
                batch,
                model=self.settings.ollama_embedding_model,
            )
            for vec in raw_vecs:
                if len(vec) != verified_dim:
                    raise DimensionMismatchError(
                        f"Batch vector dimension {len(vec)} != verified dimension {verified_dim}"
                    )
                all_vectors.append(l2_normalize(vec))

        return all_vectors, verified_dim

    def embed_query(self, query: str) -> tuple[list[float], int]:
        """Embed a single retrieval query with dimension verification."""
        vecs, dim = self.embed_texts([query])
        return vecs[0], dim
