"""Database migration runner using Alembic with automatic non-destructive DB creation."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from Core.config import get_settings
from Core.logging import get_logger

logger = get_logger(__name__)

_SAFE_DB_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def ensure_database_exists(database_url: str) -> bool:
    """Create the target PostgreSQL database if it does not exist yet.

    Returns True if a new database was created, False if it already existed.
    Never drops or alters existing databases.
    """
    url = make_url(database_url)
    if url.get_backend_name() != "postgresql":
        return False

    db_name = (url.database or "").strip()
    if not db_name or db_name == "postgres":
        return False
    if not _SAFE_DB_NAME_RE.match(db_name):
        raise ValueError(f"Unsafe PostgreSQL database name '{db_name}'")

    maint_url = url.set(database="postgres")
    engine = create_engine(maint_url, isolation_level="AUTOCOMMIT", pool_pre_ping=True)
    try:
        with engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :db_name"),
                {"db_name": db_name},
            ).scalar()
            if exists:
                return False

            quoted_db = engine.dialect.identifier_preparer.quote(db_name)
            conn.execute(text(f"CREATE DATABASE {quoted_db}"))
            logger.info("database_created", database=db_name)
            return True
    finally:
        engine.dispose()


def run_migrations(database_url: str | None = None, revision: str = "head") -> None:
    """Ensure target database exists and apply Alembic migrations up to revision."""
    target_url = database_url or get_settings().database_url
    ensure_database_exists(target_url)

    root = Path(__file__).resolve().parent.parent
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "Database" / "alembic"))

    prev = os.environ.get("ALEMBIC_DATABASE_URL")
    os.environ["ALEMBIC_DATABASE_URL"] = target_url
    try:
        command.upgrade(cfg, revision)
    finally:
        if prev is None:
            os.environ.pop("ALEMBIC_DATABASE_URL", None)
        else:
            os.environ["ALEMBIC_DATABASE_URL"] = prev


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--with-test" in args:
        cfg_settings = get_settings()
        run_migrations(database_url=cfg_settings.database_url)
        run_migrations(database_url=cfg_settings.test_database_url)
    else:
        url_arg = args[0] if args else None
        run_migrations(database_url=url_arg)
    print("Database verified and migrations applied cleanly.")
