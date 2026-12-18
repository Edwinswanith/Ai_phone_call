"""GET /api/health and GET /api/providers/status. All provider HTTP is mocked."""

from __future__ import annotations

import httpx

from tests.conftest import AUTH_ID, AUTH_TOKEN, MockProvider

DG_KEY = "dg-secret-key-value"
GM_KEY = "gemini-secret-key-value"


def test_health(client_factory) -> None:
    resp = client_factory().get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "app_env": "test", "phase": 1, "live_calls_enabled": True}


def test_status_without_verify_makes_no_network_calls(client_factory, provider: MockProvider) -> None:
    resp = client_factory(deepgram_api_key=DG_KEY).get("/api/providers/status")
    assert resp.status_code == 200
    data = resp.json()
    by_id = {p["id"]: p for p in data["providers"]}
    assert set(by_id) == {"plivo", "deepgram_stt", "gemini", "deepgram_tts"}
    assert by_id["plivo"]["configured"] is True
    assert by_id["deepgram_stt"]["configured"] is True
    assert by_id["deepgram_tts"]["configured"] is True
    assert by_id["gemini"]["configured"] is False
    assert by_id["gemini"]["missing"] == ["GEMINI_API_KEY"]
    assert all(p["verification"] == "not_checked" for p in data["providers"])
    assert provider.requests == []
    for secret in (AUTH_ID, AUTH_TOKEN, DG_KEY):
        assert secret not in resp.text


def test_status_verify_reports_real_outcomes(client_factory, provider: MockProvider) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.plivo.com":
            return httpx.Response(200, json={"account_type": "standard", "auth_id": AUTH_ID})
        if host == "generativelanguage.googleapis.com":
            assert request.headers["x-goog-api-key"] == GM_KEY
            raise httpx.ConnectTimeout("timeout", request=request)
        raise AssertionError(host)

    provider.handler = handler
    resp = client_factory(
        deepgram_api_key=DG_KEY,
        gemini_api_key=GM_KEY,
    ).get("/api/providers/status?verify=true")
    assert resp.status_code == 200
    by_id = {p["id"]: p for p in resp.json()["providers"]}
    assert by_id["plivo"]["verification"] == "verified"
    assert by_id["plivo"]["info"]["account_type"] == "standard"
    assert by_id["deepgram_stt"]["verification"] == "not_checked"
    assert by_id["gemini"]["verification"] == "unreachable"
    assert by_id["deepgram_tts"]["verification"] == "not_checked"
    # Read-only checks only: never a call-creation request.
    assert all(r.method == "GET" for r in provider.requests)
    for secret in (AUTH_ID, AUTH_TOKEN, DG_KEY, GM_KEY):
        assert secret not in resp.text


def test_status_verify_skips_unconfigured(client_factory, provider: MockProvider) -> None:
    resp = client_factory(plivo_auth_id="", plivo_auth_token="").get("/api/providers/status?verify=true")
    assert resp.status_code == 200
    by_id = {p["id"]: p for p in resp.json()["providers"]}
    assert by_id["plivo"]["configured"] is False
    assert by_id["plivo"]["verification"] == "not_checked"
    assert provider.requests == []


def test_plivo_only_verification_checks_one_account_with_no_other_requests(client_factory, provider: MockProvider) -> None:
    provider.handler = lambda _request: httpx.Response(200, json={"account_type": "standard"})
    response = client_factory(gemini_api_key=GM_KEY).get("/api/providers/status?verify=true&plivo_only=true")
    assert response.status_code == 200
    statuses = {record["id"]: record for record in response.json()["providers"]}
    assert statuses["plivo"]["verification"] == "verified"
    assert statuses["gemini"]["verification"] == "not_checked"
    assert [(request.method, request.url.host) for request in provider.requests] == [("GET", "api.plivo.com")]


def test_status_masks_allowlist(client_factory) -> None:
    data = client_factory(test_call_allowlist="+919876543210, bad-number").get("/api/providers/status").json()
    assert data["calling"]["allowlist"] == ["+9198•••••210"]
    assert data["calling"]["invalid_allowlist_entries"] == 1
    assert "+919876543210" not in str(data)


def test_real_network_is_blocked_in_tests() -> None:
    import asyncio

    import pytest

    async def attempt() -> None:
        async with httpx.AsyncClient() as client:
            await client.get("https://api.plivo.com/v1/")

    with pytest.raises(RuntimeError, match="Real network access attempted"):
        asyncio.run(attempt())
