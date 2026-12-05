"""Shared pytest fixtures for unit and integration tests using ragsystem_test."""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from Api.deps import reset_redis_pool
from Core.config import Settings, get_settings
from Database.migrate import run_migrations
from Database.session import get_engine, reset_engine


@pytest.fixture(scope="session")
def test_db_settings() -> Generator[Settings, None, None]:
    """Point DATABASE_URL to TEST_DATABASE_URL and run Alembic migrations once per session."""
    base_settings = Settings()
    os.environ["DATABASE_URL"] = base_settings.test_database_url
    get_settings.cache_clear()
    reset_engine()
    reset_redis_pool()

    settings = get_settings()
    run_migrations(database_url=settings.database_url)
    yield settings

    reset_engine()
    reset_redis_pool()
    get_settings.cache_clear()


@pytest.fixture()
def clean_db(test_db_settings: Settings) -> Generator[None, None, None]:
    """Truncate all application tables in ragsystem_test before each integration test."""
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE guardrail_audit_logs, query_history, embeddings, chunks, "
                "document_pages, ingestion_jobs, documents, refresh_tokens, users CASCADE"
            )
        )
    yield


@pytest.fixture()
def client(clean_db: None) -> Generator[TestClient, None, None]:
    from Api.main import create_app

    app = create_app()
    with TestClient(app) as tc:
        yield tc
