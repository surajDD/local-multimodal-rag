"""Redis coordination, tenant-scoped cache invalidation, and distributed locks."""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import Generator

import redis

from Core.config import Settings, get_settings
from Core.logging import get_logger

logger = get_logger(__name__)


class RedisCoordinator:
    """Provides distributed ingestion locks and tenant-scoped cache invalidation."""

    def __init__(
        self,
        redis_client: redis.Redis | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = redis_client or redis.Redis.from_url(
            self.settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=3,
        )

    @contextlib.contextmanager
    def ingestion_lock(
        self, document_id: uuid.UUID | str, ttl_seconds: int = 1800
    ) -> Generator[bool, None, None]:
        """Acquire a Redis distributed lock to prevent duplicate processing of a document."""
        key = f"lock:ingest:{document_id}"
        token = str(uuid.uuid4())
        acquired = False
        try:
            acquired = bool(self.client.set(key, token, nx=True, ex=ttl_seconds))
        except redis.RedisError as exc:
            logger.warning("redis_lock_unavailable", key=key, error=str(exc))
            # Allow processing when Redis lock is unreachable so worker doesn't deadlock;
            # DB state check still enforces idempotency.
            yield True
            return

        try:
            yield acquired
        finally:
            if acquired:
                try:
                    # Safe release only if token matches
                    current = self.client.get(key)
                    if current == token:
                        self.client.delete(key)
                except redis.RedisError:
                    pass

    def invalidate_user_rag_cache(self, owner_id: uuid.UUID | str) -> int:
        """Delete all cached exact and semantic RAG entries scoped to a tenant."""
        patterns = [
            f"rag:exact:{owner_id}:*",
            f"rag:semantic:{owner_id}:*",
        ]
        deleted = 0
        try:
            for pattern in patterns:
                batch: list[str] = []
                for key in self.client.scan_iter(match=pattern, count=200):
                    batch.append(key)
                    if len(batch) >= 200:
                        deleted += int(self.client.delete(*batch))
                        batch.clear()
                if batch:
                    deleted += int(self.client.delete(*batch))
        except redis.RedisError as exc:
            logger.warning("redis_cache_invalidation_error", owner_id=str(owner_id), error=str(exc))
        return deleted
