"""Celery application configured for Redis broker/backend, cross-platform pools, and memory safety."""

from __future__ import annotations

import sys
from pathlib import Path

from celery import Celery

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from Core.config import get_settings
from Core.logging import configure_logging

settings = get_settings()
configure_logging()

celery_app = Celery(
    "local_multimodal_rag",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["Workers.tasks"],
)

_pool = settings.effective_celery_pool
_conf_updates: dict[str, object] = {
    "task_serializer": "json",
    "accept_content": ["json"],
    "result_serializer": "json",
    "timezone": "UTC",
    "enable_utc": True,
    # Memory protection: one heavy ingestion task at a time; 'solo' on Windows (no fork)
    "worker_pool": _pool,
    "worker_concurrency": 1 if _pool == "solo" else settings.celery_worker_concurrency,
    "worker_prefetch_multiplier": 1,
    "task_acks_late": True,
    "task_reject_on_worker_lost": True,
    "task_track_started": True,
    "task_time_limit": settings.celery_task_time_limit,
    "task_soft_time_limit": settings.celery_task_soft_time_limit,
    "broker_connection_retry_on_startup": True,
    "result_expires": 86400,
}
if _pool == "prefork":
    _conf_updates["worker_max_tasks_per_child"] = 10

celery_app.conf.update(**_conf_updates)
