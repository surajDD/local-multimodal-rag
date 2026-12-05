"""Phase 2 tests: Argon2, JWT, refresh-token rotation, reuse detection, logout, health."""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from Core.config import get_settings
from Core.security import hash_password, sanitize_filename, verify_password
from Database.migrate import ensure_database_exists, run_migrations


@pytest.mark.unit
def test_argon2_password_hashing_and_filename_sanitization() -> None:
    pw = "SuperStrongLocalPass!2026"
    hashed = hash_password(pw)
    assert hashed.startswith("$argon2id$")
    assert verify_password(pw, hashed) is True
    assert verify_password("wrong-password", hashed) is False

    assert sanitize_filename("../../etc/passwd") == "passwd.pdf"
    assert sanitize_filename("Q3 Report (Final).pdf") == "Q3_Report_Final.pdf"


@pytest.mark.integration
def test_auth_signup_login_refresh_rotation_reuse_and_logout(client: TestClient) -> None:
    # 1. Signup
    resp = client.post(
        "/api/v1/auth/signup",
        json={
            "email": "Alice@Example.com",
            "password": "StrongPassword123!",
            "full_name": "Alice Doe",
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["user"]["email"] == "alice@example.com"
    access1 = data["access_token"]
    refresh1 = data["refresh_token"]

    # Duplicate signup fails cleanly with 409
    dup = client.post(
        "/api/v1/auth/signup",
        json={"email": "alice@example.com", "password": "StrongPassword123!"},
    )
    assert dup.status_code == 409

    # 2. Wrong password fails with 401
    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401

    # 3. Valid login succeeds
    login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "StrongPassword123!"},
    )
    assert login.status_code == 200
    refresh_login = login.json()["refresh_token"]

    # 4. Refresh token rotation
    refreshed = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": refresh_login},
    )
    assert refreshed.status_code == 200, refreshed.text
    access2 = refreshed.json()["access_token"]
    refresh2 = refreshed.json()["refresh_token"]
    assert refresh2 != refresh_login

    # 5. Reuse of rotated refresh token must fail AND revoke the replacement token (family revocation)
    reused = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": refresh_login},
    )
    assert reused.status_code == 401

    after_reuse = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": refresh2},
    )
    assert after_reuse.status_code == 401

    # 6. Logout blacklists access1 JTI and revokes refresh1
    logout_resp = client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {access1}"},
        json={"refresh_token": refresh1},
    )
    assert logout_resp.status_code == 200
    assert logout_resp.json()["logged_out"] is True

    # Reusing revoked access1 must fail with 401
    second_logout = client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {access1}"},
    )
    assert second_logout.status_code == 401

    # Refresh1 is also revoked
    revoked_ref = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": refresh1},
    )
    assert revoked_ref.status_code == 401
    assert access2  # rotated access token was issued prior to family revocation


@pytest.mark.integration
def test_api_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] in {"healthy", "degraded"}
    assert body["components"]["postgres"]["pgvector_installed"] is True
    assert body["components"]["redis"]["status"] == "ok"
    assert body["components"]["ollama"]["status"] == "ok"
    assert body["components"]["tesseract"]["status"] == "ok"


@pytest.mark.integration
def test_migrate_auto_creates_missing_database() -> None:
    base_url = make_url(get_settings().test_database_url)
    temp_db = f"ragsystem_tmp_{uuid.uuid4().hex[:8]}"
    temp_url = str(base_url.set(database=temp_db))
    maint_engine = create_engine(
        base_url.set(database="postgres"), isolation_level="AUTOCOMMIT"
    )

    try:
        # First call auto-creates missing DB, enables pgvector, and applies migrations
        run_migrations(database_url=temp_url)
        # Second call is a safe non-destructive no-op
        created_again = ensure_database_exists(temp_url)
        assert created_again is False

        temp_engine = create_engine(temp_url)
        try:
            with temp_engine.connect() as conn:
                ext = conn.execute(
                    text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
                ).scalar()
                users_tbl = conn.execute(
                    text("SELECT to_regclass('public.users')")
                ).scalar()
                assert ext == "vector"
                assert users_tbl is not None
        finally:
            temp_engine.dispose()
    finally:
        with maint_engine.connect() as conn:
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = :db_name AND pid <> pg_backend_pid()"
                ),
                {"db_name": temp_db},
            )
            quoted = maint_engine.dialect.identifier_preparer.quote(temp_db)
            conn.execute(text(f"DROP DATABASE IF EXISTS {quoted}"))
        maint_engine.dispose()
