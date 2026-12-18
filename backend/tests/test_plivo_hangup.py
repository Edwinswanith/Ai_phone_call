"""Ending a call: live calls, calls still ringing, and calls that already ended."""

from __future__ import annotations

import asyncio

import httpx

from app.telephony.plivo_provider import PlivoProvider
from tests.conftest import AUTH_ID, AUTH_TOKEN
from tests.test_conversations import (  # noqa: F401 - fixtures are used by name
    CALL_UUID, HEADERS, block_external_dns, conversation_client, phase2, provider_response, start_call,
)

REQUEST_UUID = "9834029e-58b6-11e1-b8b7-a5bd0e4e126f"
CALL_PATH = f"/v1/Account/{AUTH_ID}/Call/{CALL_UUID}/"
REQUEST_PATH = f"/v1/Account/{AUTH_ID}/Request/{REQUEST_UUID}/"


def hang_up(provider, handler, call_uuid: str | None = CALL_UUID, request_id: str | None = REQUEST_UUID) -> bool:
    provider.handler = handler
    plivo = PlivoProvider(AUTH_ID, AUTH_TOKEN, transport=provider.transport())
    return asyncio.run(plivo.hang_up(call_uuid, request_id))


def requested(provider) -> list[tuple[str, str]]:
    return [(request.method, request.url.path) for request in provider.requests]


def test_live_call_is_hung_up_with_one_request(provider):
    assert hang_up(provider, lambda _: httpx.Response(204))
    assert requested(provider) == [("DELETE", CALL_PATH)]


def test_ringing_call_without_uuid_is_cancelled_by_request_id(provider):
    assert hang_up(provider, lambda _: httpx.Response(204), call_uuid=None)
    assert requested(provider) == [("DELETE", REQUEST_PATH)]


def test_ringing_call_with_uuid_falls_back_to_request_cancel(provider):
    def handler(request):
        return httpx.Response(404 if request.url.path == CALL_PATH else 204)

    assert hang_up(provider, handler)
    assert requested(provider) == [("DELETE", CALL_PATH), ("DELETE", REQUEST_PATH)]


def test_already_ended_call_counts_as_hung_up(provider):
    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"call_uuid": CALL_UUID, "end_time": "2026-12-18 06:32:07+00:00",
                                             "hangup_cause_code": 4000, "hangup_cause_name": "Normal Hangup"})
        return httpx.Response(404)

    assert hang_up(provider, handler)
    assert requested(provider)[-1] == ("GET", CALL_PATH)


def test_unknown_call_state_is_not_reported_as_ended(provider):
    assert not hang_up(provider, lambda _: httpx.Response(404))


def test_provider_error_is_not_reported_as_ended(provider):
    assert not hang_up(provider, lambda _: httpx.Response(503))
    assert requested(provider) == [("DELETE", CALL_PATH)]


def test_operator_can_end_a_call_that_is_still_ringing(conversation_client, provider):
    client, app = conversation_client

    def handler(request):
        if request.method == "DELETE" and "/Call/" in request.url.path:
            raise AssertionError("A call without a CallUUID must be cancelled by request id")
        return provider_response(request)

    provider.handler = handler
    session = start_call(client)["id"]
    response = client.post(f"/api/conversations/{session}/end", headers=HEADERS)
    assert response.status_code == 200, response.text
    assert response.json()["disconnect_reason"] == "operator_ended"
    assert ("DELETE", REQUEST_PATH) in requested(provider)
    assert app.state.conversations.active is None


def test_unreadable_provider_reply_does_not_crash_end_call(conversation_client, provider):
    client, _ = conversation_client

    def handler(request):
        if request.method == "DELETE":
            return httpx.Response(404)
        if request.method == "GET" and request.url.path == f"/v1/Account/{AUTH_ID}/Call/{REQUEST_UUID}/":
            return httpx.Response(200, content=b"not json")
        return provider_response(request)

    provider.handler = handler
    session = start_call(client)["id"]
    response = client.post(f"/api/conversations/{session}/end", headers=HEADERS)
    assert response.status_code == 409
