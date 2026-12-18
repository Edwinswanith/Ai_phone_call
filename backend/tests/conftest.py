"""Test fixtures. All provider HTTP traffic is mocked; real network I/O is blocked."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

ALLOWED = "+919876543210"
FROM = "+918000000001"
AUTH_ID = "MAXXXXXXXXXXXXXXXX01"
AUTH_TOKEN = "test-token-should-never-leak"


@pytest.fixture(autouse=True)
def _isolate_recipient_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTHORIZED_RECIPIENTS_DB", str(tmp_path / "authorized-recipients.sqlite3"))
    monkeypatch.setenv("RECORDINGS_DIR", str(tmp_path / "recordings"))


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if anything tries to use a real HTTP transport."""

    async def _blocked(self, request):  # type: ignore[no-untyped-def]
        raise RuntimeError(f"Real network access attempted in tests: {request.method} {request.url.host}")

    def _blocked_sync(self, request):  # type: ignore[no-untyped-def]
        raise RuntimeError(f"Real network access attempted in tests: {request.method} {request.url.host}")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _blocked)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _blocked_sync)


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "app_env": "test",
        "live_calls_enabled": True,
        "test_call_allowlist": ALLOWED,
        "plivo_auth_id": AUTH_ID,
        "plivo_auth_token": AUTH_TOKEN,
        "plivo_from_number": FROM,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


@dataclass
class MockProvider:
    """Records requests and replies with a configurable handler."""

    handler: Callable[[httpx.Request], httpx.Response] | None = None
    requests: list[httpx.Request] = field(default_factory=list)

    def transport(self) -> httpx.MockTransport:
        def _handle(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            if self.handler is None:
                raise AssertionError(f"Unexpected provider request: {request.method} {request.url}")
            return self.handler(request)

        return httpx.MockTransport(_handle)

    def call_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.method == "POST" and r.url.path.endswith("/Call/")]

    def json_body(self, index: int = 0) -> dict:
        return json.loads(self.call_requests()[index].content)


def plivo_accepted(_: httpx.Request) -> httpx.Response:
    # Response shape documented at https://www.plivo.com/docs/voice/api/calls
    return httpx.Response(
        201,
        json={
            "message": "call fired",
            "request_uuid": "9834029e-58b6-11e1-b8b7-a5bd0e4e126f",
            "api_id": "97ceeb52-58b6-11e1-86da-77300b68f8bb",
        },
    )


@pytest.fixture
def provider() -> MockProvider:
    return MockProvider()


@pytest.fixture
def client_factory(provider: MockProvider):  # type: ignore[no-untyped-def]
    def _make(**overrides: object) -> TestClient:
        app = create_app(settings=make_settings(**overrides), http_transport=provider.transport())
        return TestClient(app)

    return _make


_counter = 0


def new_key() -> str:
    global _counter
    _counter += 1
    return f"test-key-{_counter:06d}"


def post_call(client: TestClient, to: str = ALLOWED, key: str | None = None) -> httpx.Response:
    return client.post("/api/calls/test", json={"to": to}, headers={"Idempotency-Key": key or new_key()})
