"""Operator-session regression tests use a private temporary database and no providers."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.operator_auth import SESSION_COOKIE
from app.main import create_app
from app.services import operator_sessions
from app.telephony.base import ConnectionCheck, VerificationState
from conftest import make_settings

TOKEN = "operator-session-test-token-not-a-real-secret"
SESSION = "/api/operator/session"
ORIGIN = "http://localhost:5173"
BROWSER = {"Origin": ORIGIN, "X-AiraLexo-Request": "dashboard"}
BEARER = {"Authorization": f"Bearer {TOKEN}"}
BASE_URL = "https://localhost:5173"


@pytest.fixture
def settings(tmp_path):
    return make_settings(
        conversation_operator_token=TOKEN,
        conversation_session_db=tmp_path / "operator" / "sessions.sqlite3",
        recordings_dir=tmp_path / "recordings",
        live_calls_enabled=False,
    )


@pytest.fixture
def client(settings, provider):
    with TestClient(create_app(settings, provider.transport()), base_url=BASE_URL) as client:
        yield client


def login(client):
    return client.post(SESSION, headers=BROWSER | BEARER)


def test_login_persists_session_and_protects_private_artifacts(client, settings, provider):
    session_id = str(uuid4())
    folder = settings.recordings_dir / datetime.now(UTC).date().isoformat() / session_id
    folder.mkdir(parents=True)
    transcript = f"/api/conversations/{session_id}/files/transcript.txt"
    recording = f"/api/conversations/{session_id}/files/conversation.mp3"
    (folder / "transcript.txt").write_text("Test transcript", encoding="utf-8")
    (folder / "conversation.mp3").write_bytes(b"test recording")

    assert client.get(SESSION).json() == {"authenticated": False, "expires_at": None}
    for path in ("/api/conversations", transcript, recording):
        assert client.get(path).status_code == 401
    assert client.post(SESSION, headers=BROWSER | {"Authorization": "Bearer incorrect"}).status_code == 401

    result = login(client)
    cookie = result.headers["set-cookie"]
    assert result.status_code == 200
    assert result.headers["cache-control"] == "private, no-store"
    assert result.json()["authenticated"] is True
    assert all(flag in cookie for flag in ("HttpOnly", "Secure", "SameSite=strict", "Path=/", "Max-Age=604800"))
    assert "domain=" not in cookie.lower()
    session_id_cookie = client.cookies[SESSION_COOKIE]
    assert TOKEN not in cookie and TOKEN not in result.text and session_id_cookie not in result.text
    with closing(sqlite3.connect(settings.conversation_session_db)) as db:
        digest, expires_at = db.execute("SELECT digest, expires_at FROM sessions").fetchone()
    assert len(digest) == 32 and digest != session_id_cookie.encode()
    assert expires_at == result.json()["expires_at"]

    with TestClient(create_app(settings, provider.transport()), base_url=BASE_URL) as restarted:
        headers = {"Cookie": f"{SESSION_COOKIE}={session_id_cookie}"}
        assert restarted.get(SESSION, headers=headers).json() == result.json()
        assert restarted.get("/api/conversations", headers=headers).status_code == 200
        assert restarted.get(transcript, headers=headers).text == "Test transcript"
        response = restarted.get(recording, headers=headers)
        assert response.content == b"test recording"
        assert response.headers["cache-control"] == "private, no-store"
    assert provider.requests == []


def test_logout_revokes_the_cookie_on_the_server(client):
    assert login(client).status_code == 200
    replay = {"Cookie": f"{SESSION_COOKIE}={client.cookies[SESSION_COOKIE]}"}
    assert client.delete(SESSION, headers=BROWSER).status_code == 204
    assert SESSION_COOKIE not in client.cookies
    assert client.get(SESSION, headers=replay).json()["authenticated"] is False
    assert client.get("/api/conversations", headers=replay).status_code == 401
    assert client.delete(SESSION, headers=BROWSER).status_code == 204


def test_configured_expiry_is_absolute(settings, provider, monkeypatch):
    clock = SimpleNamespace(time=lambda: 1_000_000)
    monkeypatch.setattr(operator_sessions, "time", clock)
    shorter = settings.model_copy(update={"conversation_session_days": 2})
    with TestClient(create_app(shorter, provider.transport()), base_url=BASE_URL) as fresh:
        result = login(fresh)
        assert "Max-Age=172800" in result.headers["set-cookie"]
        expires_at = result.json()["expires_at"]
        assert expires_at == 1_172_800
        clock.time = lambda: expires_at - 1
        assert fresh.get(SESSION).json()["expires_at"] == expires_at
        clock.time = lambda: expires_at
        assert fresh.get(SESSION).json()["authenticated"] is False
        assert fresh.get("/api/conversations").status_code == 401


def test_operator_token_rotation_revokes_existing_sessions(client, settings, provider):
    assert login(client).status_code == 200
    rotated = settings.model_copy(update={"conversation_operator_token": make_settings(
        conversation_operator_token=TOKEN + "-rotated",
    ).conversation_operator_token})
    with TestClient(create_app(rotated, provider.transport()), base_url=BASE_URL) as fresh:
        replay = {"Cookie": f"{SESSION_COOKIE}={client.cookies[SESSION_COOKIE]}"}
        assert fresh.get(SESSION, headers=replay).json()["authenticated"] is False
        assert fresh.get("/api/conversations", headers=replay).status_code == 401


@pytest.mark.parametrize("headers", [{}, {"Origin": ORIGIN}, BROWSER | {"Origin": "http://localhost:4000"},
                                      BROWSER | {"Origin": "null"}, BROWSER | {"Sec-Fetch-Site": "cross-site"}])
def test_browser_mutations_require_allowed_origin_and_csrf_header(client, provider, headers):
    assert client.post(SESSION, headers=headers | BEARER).status_code == 403
    assert login(client).status_code == 200
    unknown = str(uuid4())
    for method, path in (
        ("DELETE", SESSION), ("POST", "/api/conversations/verify"), ("POST", "/api/calls/conversation"),
        ("POST", f"/api/conversations/{unknown}/end"), ("DELETE", f"/api/conversations/{unknown}"),
    ):
        assert client.request(method, path, headers=headers, json={"to": "+919876543210"}).status_code == 403
    assert client.get(SESSION).json()["authenticated"] is True
    assert provider.requests == []


def test_only_local_dashboard_origins_are_allowed(client, provider):
    preflight = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-airalexo-request"}
    for origin in (ORIGIN, "http://127.0.0.1:5173"):
        response = client.options(SESSION, headers=preflight | {"Origin": origin})
        assert response.headers["access-control-allow-origin"] == origin
    foreign = {"Origin": "https://other.example"}
    response = client.options(SESSION, headers=preflight | foreign)
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers
    assert login(client).status_code == 200
    assert client.get(SESSION, headers=foreign).status_code == 403
    assert client.get("/api/conversations", headers=foreign).status_code == 403
    assert client.post("/api/calls/test", headers=foreign, json={"to": "+919876543210"}).status_code == 403
    assert provider.requests == []


def test_session_and_cached_readiness_do_not_call_providers(client, provider, monkeypatch):
    async def unexpected(*_):
        pytest.fail("Session restore ran a provider test")

    monkeypatch.setattr("app.api.conversations.verify_deepgram", unexpected)
    monkeypatch.setattr("app.api.conversations.verify_gemini", unexpected)
    path = "/api/conversations/verify"
    assert client.get(path).status_code == 401
    assert client.get(path, headers=BROWSER | BEARER).status_code == 401
    assert client.get(path, headers=BEARER).status_code == 200
    assert login(client).status_code == 200
    assert client.get(path).json() is None

    checks = client.app.state.conversations.provider_checks
    for name in ("deepgram_stt", "deepgram_tts", "gemini"):
        checks[name] = ConnectionCheck(VerificationState.VERIFIED, "Test provider passed")
    assert client.get(SESSION).json()["authenticated"] is True
    assert client.get(path).json()["ready"] is True
    # A same-origin mutation with the CSRF header still reaches call safety checks.
    assert client.post("/api/calls/conversation", headers=BROWSER, json={"to": "+919876543210"}).status_code == 503
    assert provider.requests == []
