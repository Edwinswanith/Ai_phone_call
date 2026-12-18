"""POST /api/calls/test behaviour. Every provider response is mocked."""

from __future__ import annotations

import asyncio
import base64

import httpx

from app.main import create_app
from tests.conftest import (
    ALLOWED,
    AUTH_ID,
    AUTH_TOKEN,
    FROM,
    MockProvider,
    make_settings,
    new_key,
    plivo_accepted,
    post_call,
)

SAMPLE_ANSWER_URL = "https://s3.amazonaws.com/static.plivo.com/answer.xml"


def assert_no_secret(resp: httpx.Response) -> None:
    assert AUTH_TOKEN not in resp.text
    assert AUTH_ID not in resp.text


# --- Required scenarios ---------------------------------------------------------


def test_successful_call_request(client_factory, provider: MockProvider) -> None:
    provider.handler = plivo_accepted
    resp = post_call(client_factory())

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "request_accepted"
    assert data["provider"] == "plivo"
    assert data["request_id"] == "9834029e-58b6-11e1-b8b7-a5bd0e4e126f"
    assert data["api_id"] == "97ceeb52-58b6-11e1-86da-77300b68f8bb"
    assert data["answer_url"] == SAMPLE_ANSWER_URL
    assert "does not confirm" in data["note"]
    assert data["to"] != ALLOWED  # masked
    assert_no_secret(resp)

    # Exactly one request, to the documented endpoint, with the documented params.
    calls = provider.call_requests()
    assert len(calls) == 1
    req = calls[0]
    assert str(req.url) == f"https://api.plivo.com/v1/Account/{AUTH_ID}/Call/"
    expected_auth = "Basic " + base64.b64encode(f"{AUTH_ID}:{AUTH_TOKEN}".encode()).decode()
    assert req.headers["Authorization"] == expected_auth
    assert provider.json_body() == {
        "from": FROM,
        "to": ALLOWED,
        "answer_url": SAMPLE_ANSWER_URL,
        "answer_method": "GET",
    }


def test_missing_credentials(client_factory, provider: MockProvider) -> None:
    resp = post_call(client_factory(plivo_auth_token="", plivo_from_number=""))
    assert resp.status_code == 503
    err = resp.json()["error"]
    assert err["code"] == "provider_not_configured"
    assert "PLIVO_AUTH_TOKEN" in err["message"]
    assert "PLIVO_FROM_NUMBER" in err["message"]
    assert provider.requests == []


def test_invalid_phone_number(client_factory, provider: MockProvider) -> None:
    client = client_factory()
    for bad in ["9876543210", "+91 98765 43210", "+0919876543210", "+91-9876543210", "abc", "", "+9112"]:
        resp = post_call(client, to=bad)
        assert resp.status_code == 422, bad
        assert resp.json()["error"]["code"] == "invalid_phone_number"
    assert provider.requests == []


def test_unauthorized_recipient(client_factory, provider: MockProvider) -> None:
    resp = post_call(client_factory(), to="+919999999999")
    assert resp.status_code == 403
    err = resp.json()["error"]
    assert err["code"] == "recipient_not_allowlisted"
    assert "+919999999999" not in resp.text  # number is masked in messages
    assert provider.requests == []


def test_empty_allowlist_blocks_everything(client_factory, provider: MockProvider) -> None:
    resp = post_call(client_factory(test_call_allowlist=""))
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "recipient_not_allowlisted"
    assert provider.requests == []


def test_live_calling_disabled(client_factory, provider: MockProvider) -> None:
    resp = post_call(client_factory(live_calls_enabled=False))
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "live_calls_disabled"
    assert provider.requests == []


def test_live_calling_disabled_by_default() -> None:
    from app.config import Settings

    assert Settings(_env_file=None).live_calls_enabled is False  # type: ignore[call-arg]


def test_provider_authentication_failure(client_factory, provider: MockProvider) -> None:
    provider.handler = lambda r: httpx.Response(401, json={"api_id": "x", "error": "authentication failed"})
    client = client_factory()
    resp = post_call(client)
    assert resp.status_code == 502
    err = resp.json()["error"]
    assert err["code"] == "provider_auth_failed"
    assert err["outcome_uncertain"] is False
    assert "authentication failed" in err["message"]
    assert_no_secret(resp)
    assert len(provider.call_requests()) == 1  # not retried

    # A definite failure does not start the per-recipient cooldown.
    provider.handler = plivo_accepted
    assert post_call(client).status_code == 200


def test_provider_timeout_is_uncertain_and_not_retried(client_factory, provider: MockProvider) -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    provider.handler = timeout
    client = client_factory()
    resp = post_call(client)
    assert resp.status_code == 504
    err = resp.json()["error"]
    assert err["code"] == "provider_timeout"
    assert err["outcome_uncertain"] is True
    assert "Do not retry" in err["hint"]
    assert len(provider.call_requests()) == 1  # exactly one attempt

    # The call may have gone through, so an immediate repeat is blocked.
    provider.handler = plivo_accepted
    again = post_call(client)
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "duplicate_request"
    assert len(provider.call_requests()) == 1


def test_duplicate_request_same_idempotency_key(client_factory, provider: MockProvider) -> None:
    provider.handler = plivo_accepted
    client = client_factory(recipient_cooldown_seconds=0)
    key = new_key()
    first = post_call(client, key=key)
    second = post_call(client, key=key)
    assert first.status_code == 200
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "duplicate_request"
    assert len(provider.call_requests()) == 1


def test_duplicate_request_within_cooldown(client_factory, provider: MockProvider) -> None:
    provider.handler = plivo_accepted
    client = client_factory()
    assert post_call(client).status_code == 200
    resp = post_call(client)  # new key, same recipient, immediately after
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "duplicate_request"
    assert resp.headers.get("Retry-After")
    assert len(provider.call_requests()) == 1


def test_duplicate_concurrent_requests_only_one_reaches_provider() -> None:
    """Two simultaneous clicks: the second is rejected while the first is in flight."""
    provider = MockProvider()
    release = asyncio.Event()

    async def slow_accept(request: httpx.Request) -> httpx.Response:
        provider.requests.append(request)
        await release.wait()
        return plivo_accepted(request)

    app = create_app(settings=make_settings(), http_transport=httpx.MockTransport(slow_accept))

    async def scenario() -> tuple[int, int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first = asyncio.create_task(
                client.post("/api/calls/test", json={"to": ALLOWED}, headers={"Idempotency-Key": new_key()})
            )
            while not provider.requests:
                await asyncio.sleep(0.005)
            second = await client.post(
                "/api/calls/test", json={"to": ALLOWED}, headers={"Idempotency-Key": new_key()}
            )
            release.set()
            return (await first).status_code, second.status_code

    first_status, second_status = asyncio.run(scenario())
    assert first_status == 200
    assert second_status == 409
    assert len(provider.requests) == 1


# --- Additional safety coverage ----------------------------------------------------


def test_missing_idempotency_key(client_factory, provider: MockProvider) -> None:
    resp = client_factory().post("/api/calls/test", json={"to": ALLOWED})
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "missing_idempotency_key"
    assert provider.requests == []


def test_rate_limit(client_factory, provider: MockProvider) -> None:
    provider.handler = plivo_accepted
    client = client_factory(
        call_rate_limit_max=2,
        recipient_cooldown_seconds=0,
        test_call_allowlist=f"{ALLOWED},+919876543211,+919876543212",
    )
    assert post_call(client, to=ALLOWED).status_code == 200
    assert post_call(client, to="+919876543211").status_code == 200
    resp = post_call(client, to="+919876543212")
    assert resp.status_code == 429
    assert resp.json()["error"]["code"] == "rate_limited"
    assert len(provider.call_requests()) == 2


def test_provider_server_error_not_retried(client_factory, provider: MockProvider) -> None:
    provider.handler = lambda r: httpx.Response(503, text="unavailable")
    resp = post_call(client_factory())
    assert resp.status_code == 502
    err = resp.json()["error"]
    assert err["code"] == "provider_unavailable"
    assert err["outcome_uncertain"] is True
    assert len(provider.call_requests()) == 1


def test_provider_rejects_request(client_factory, provider: MockProvider) -> None:
    provider.handler = lambda r: httpx.Response(
        400, json={"api_id": "x", "error": "from parameter is invalid"}
    )
    resp = post_call(client_factory())
    assert resp.status_code == 502
    err = resp.json()["error"]
    assert err["code"] == "provider_rejected"
    assert "from parameter is invalid" in err["message"]
    assert err["outcome_uncertain"] is False


def test_connection_failure_is_definite(client_factory, provider: MockProvider) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    provider.handler = refuse
    resp = post_call(client_factory())
    assert resp.status_code == 502
    err = resp.json()["error"]
    assert err["code"] == "provider_unreachable"
    assert err["outcome_uncertain"] is False


def test_single_recipient_only(client_factory, provider: MockProvider) -> None:
    client = client_factory()
    for payload in ({"to": [ALLOWED]}, {"to": f"{ALLOWED}<+919876543211"}):
        resp = client.post("/api/calls/test", json=payload, headers={"Idempotency-Key": new_key()})
        assert resp.status_code == 422
    assert provider.requests == []
