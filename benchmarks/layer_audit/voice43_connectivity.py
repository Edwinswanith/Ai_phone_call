"""Connectivity and failure evidence for the local voice benchmark."""

import asyncio
import socket
import ssl
from contextlib import suppress
from time import monotonic
from urllib.parse import urlsplit

from app.config import DEEPGRAM_INDIA_WS
from websockets.exceptions import ConnectionClosed, InvalidHandshake


def provider_error(error: BaseException) -> dict:
    """Report safe transport details without exception messages or URLs."""
    cause = error
    seen = {id(error)}
    while cause.__cause__ is not None and id(cause.__cause__) not in seen:
        if isinstance(cause, TimeoutError) and isinstance(cause.__cause__, asyncio.CancelledError):
            # asyncio.timeout cancels the awaited operation to signal the deadline.
            break
        cause = cause.__cause__
        seen.add(id(cause))
    if isinstance(cause, socket.gaierror):
        kind = "dns"
    elif isinstance(cause, ssl.SSLError):
        kind = "tls"
    elif isinstance(cause, TimeoutError) or isinstance(error, TimeoutError):
        kind = "timeout"
    elif isinstance(cause, (ConnectionClosed, InvalidHandshake, OSError)):
        kind = "connection"
    else:
        kind = "provider_error"
    status = getattr(error, "status_code", None) or getattr(error, "http_status", None)
    if status is None:
        status = getattr(error, "code", None) or getattr(getattr(error, "response", None), "status_code", None)
    detail = {"kind": kind, "error_type": type(cause).__name__}
    if isinstance(status, int) and 400 <= status <= 599:
        detail.update(kind="http", http_status=status)
    if isinstance(cause, OSError) and isinstance(cause.errno, int):
        detail["errno"] = cause.errno
    return detail


async def connectivity_preflight(settings, timeout: float = 5) -> list[dict]:
    """Perform DNS and verified TLS only. No auth, WebSocket upgrade or inference."""
    deepgram = urlsplit(settings.deepgram_ws_url).hostname
    flux = urlsplit(DEEPGRAM_INDIA_WS).hostname
    hosts = dict.fromkeys([deepgram, flux, "generativelanguage.googleapis.com"])
    tls = ssl.create_default_context()

    async def endpoint(host: str) -> dict:
        started = monotonic()
        try:
            async with asyncio.timeout(timeout):
                _, writer = await asyncio.open_connection(host, 443, ssl=tls)
                writer.close()
        except (OSError, TimeoutError) as exc:
            return {"host": host, "reachable": False, **provider_error(exc)}
        with suppress(OSError):
            await asyncio.wait_for(writer.wait_closed(), .25)
        return {"host": host, "reachable": True, "tls_ms": round((monotonic() - started) * 1000, 1)}

    return await asyncio.gather(*(endpoint(host) for host in hosts))


def mark_infrastructure(result: dict, evidence: list[dict]) -> None:
    """Keep unavailable sessions separate from observed response mistakes."""
    recovered = {turn["id"] for turn in result.get("performance", {}).get("turns", [])
                 if turn["outcome"] == "completed" and "gemini_retry_started" in turn["marks_ms"]}
    for entry in evidence:
        if (entry.get("provider") == "gemini" and entry.get("attempt") == 1 and entry["kind"] == "timeout"
                and entry.get("turn_id") in recovered):
            entry["recovered"] = True
    result["provider_failures"] = evidence
    stop = result.get("disconnect_reason")
    failure = next((entry for entry in evidence if entry["kind"] != "duplicate_attempt_blocked" and not entry.get("recovered")), None)
    if not failure and stop in {"voice_startup_timeout", "voice_startup_failed", "audio_backpressure", "media_timeout"}:
        failure = {"kind": stop, "stage": "transport"}
    if failure is None and result.get("outcome") in {"scenario_timeout", "runner_timeout", "runner_error", "media_peer_stopped",
                                                      "fixture_incomplete", "insufficient_fixture_time", "simulator_cleanup_timeout"}:
        failure = {"kind": result["outcome"], "stage": "simulator"}
    if failure is not None:
        result["infrastructure_failure"] = failure
        if not result.get("critical"):
            result["status"] = "inconclusive_infrastructure"
