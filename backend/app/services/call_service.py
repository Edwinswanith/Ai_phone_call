"""Test-call business logic: safety gates, then a single provider request.

This module knows nothing about Plivo specifics; it talks to the
``TelephonyProvider`` abstraction only.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from app.config import PLIVO_SAMPLE_ANSWER_URL, Settings
from app.services.phone import is_indian_mobile, is_valid_e164, mask_number
from app.services.safety import CallGuard
from app.telephony import plivo_missing_settings
from app.telephony.base import (
    OutboundCallAccepted,
    OutboundCallRequest,
    TelephonyError,
    TelephonyProvider,
)

logger = logging.getLogger("airalexo.calls")

_IDEMPOTENCY_KEY = re.compile(r"^[A-Za-z0-9_-]{8,128}$")


@dataclass
class ExecutionEvent:
    at: str
    level: str
    message: str


@dataclass
class EventLog:
    events: list[ExecutionEvent] = field(default_factory=list)

    def add(self, level: str, message: str) -> None:
        self.events.append(
            ExecutionEvent(datetime.now(UTC).isoformat(timespec="milliseconds"), level, message)
        )
        getattr(logger, "warning" if level == "warn" else level, logger.info)(message)


class CallServiceError(Exception):
    def __init__(
        self,
        code: str,
        http_status: int,
        message: str,
        *,
        hint: str | None = None,
        outcome_uncertain: bool = False,
        retry_after_seconds: int | None = None,
        events: list[ExecutionEvent] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status
        self.message = message
        self.hint = hint
        self.outcome_uncertain = outcome_uncertain
        self.retry_after_seconds = retry_after_seconds
        self.events = events or []


@dataclass
class TestCallResult:
    accepted: OutboundCallAccepted
    to_masked: str
    events: list[ExecutionEvent]


_PROVIDER_HINTS = {
    "provider_auth_failed": "Check PLIVO_AUTH_ID and PLIVO_AUTH_TOKEN in backend/.env and restart the backend.",
    "provider_rejected": (
        "Read Plivo's message above. For +91 destinations Plivo requires the caller ID "
        "(PLIVO_FROM_NUMBER) to be a Plivo-rented Indian number with an accepted KYC/compliance "
        "application."
    ),
    "provider_unreachable": "Check your internet connection. The call was not placed; you may try again.",
    "provider_timeout": (
        "Do not retry yet. Check the phone and the Plivo console Call Logs first; the call may "
        "already be in progress."
    ),
    "provider_unavailable": (
        "Do not retry yet. Check the phone and the Plivo console Call Logs first; the call may "
        "already be in progress."
    ),
}

_PROVIDER_HTTP_STATUS = {
    "provider_auth_failed": 502,
    "provider_rejected": 502,
    "provider_unreachable": 502,
    "provider_timeout": 504,
    "provider_unavailable": 502,
}


async def place_test_call(
    *,
    to_number: str,
    idempotency_key: str | None,
    settings: Settings,
    guard: CallGuard,
    provider: TelephonyProvider | None,
    recipient_is_authorized: Callable[[str], bool],
    recipient_has_opted_out: Callable[[str], bool],
    outbound: OutboundCallRequest | None = None,
    before_submit: Callable[[Callable[[], None]], Awaitable[None]] | None = None,
) -> TestCallResult:
    log = EventLog()
    to_number = (to_number or "").strip()
    log.add("info", f"Test call requested to {mask_number(to_number) or '(empty)'}.")

    def fail(code: str, status: int, message: str, **kw: object) -> CallServiceError:
        log.add("error" if status >= 500 else "warn", f"Rejected [{code}]: {message}")
        return CallServiceError(code, status, message, events=log.events, **kw)  # type: ignore[arg-type]

    def check_recipient() -> None:
        try:
            if not recipient_is_authorized(to_number):
                raise fail(
                    "recipient_not_allowlisted", 403, f"{mask_number(to_number)} is not on the test-call allowlist.",
                    hint="Add the consenting recipient under Authorized Recipients in AI Conversation.",
                )
            if recipient_has_opted_out(to_number):
                raise fail("recipient_opted_out", 403, "This recipient has opted out of further calls.")
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise fail("recipient_authorization_unavailable", 503, "Could not verify recipient authorization.") from exc

    # 1. Request shape --------------------------------------------------------
    if not idempotency_key or not _IDEMPOTENCY_KEY.fullmatch(idempotency_key):
        raise fail(
            "missing_idempotency_key",
            400,
            "An Idempotency-Key header (8-128 characters: letters, digits, '-' or '_') is required.",
            hint="The dashboard sends this automatically. For curl, pass a fresh UUID per call.",
        )
    if not is_indian_mobile(to_number):
        raise fail(
            "invalid_phone_number",
            422,
            "Enter a valid Indian mobile number in E.164 format (example: +919876543210).",
            hint="Use +91 and a 10-digit mobile number starting with 6, 7, 8 or 9.",
        )

    # 2. Safety gates -----------------------------------------------------------
    if not settings.live_calls_enabled:
        raise fail(
            "live_calls_disabled",
            403,
            "Live calling is disabled (LIVE_CALLS_ENABLED=false).",
            hint="Set LIVE_CALLS_ENABLED=true in backend/.env and restart the backend when you are ready.",
        )
    check_recipient()

    # 3. Provider configuration ------------------------------------------------
    missing = plivo_missing_settings(settings)
    if missing or provider is None:
        raise fail(
            "provider_not_configured",
            503,
            f"Plivo is not configured. Missing: {', '.join(missing) or 'credentials'}.",
            hint="Fill in the Plivo values in backend/.env and restart the backend.",
        )
    if not is_valid_e164(settings.plivo_from_number):
        raise fail(
            "provider_not_configured",
            503,
            "PLIVO_FROM_NUMBER is not valid E.164.",
            hint="Use the Plivo number exactly as shown in the console, prefixed with '+'.",
        )
    if settings.plivo_from_number == to_number:
        raise fail("invalid_phone_number", 422, "The recipient cannot be the caller ID number.")

    # 4. Duplicate / rate limiting ---------------------------------------------
    if guard.key_already_used(idempotency_key):
        raise fail(
            "duplicate_request",
            409,
            "This exact request was already submitted. It was not sent again.",
            hint="Use the dashboard button again to start a new, separate request.",
        )
    if guard.is_in_flight(to_number):
        raise fail(
            "duplicate_request",
            409,
            f"A call to {mask_number(to_number)} is already being requested.",
        )
    cooldown = guard.cooldown_remaining(to_number)
    if cooldown > 0:
        raise fail(
            "duplicate_request",
            409,
            f"A call to {mask_number(to_number)} was requested moments ago. "
            f"Wait {int(cooldown) + 1}s before calling this number again.",
            hint=(
                "If the previous request's outcome was uncertain, check the handset and the Plivo "
                "console Call Logs before trying again."
            ),
            retry_after_seconds=int(cooldown) + 1,
        )
    retry_after = guard.rate_limit_retry_after()
    if retry_after > 0:
        raise fail(
            "rate_limited",
            429,
            f"Test-call rate limit reached ({settings.call_rate_limit_max} per "
            f"{settings.call_rate_limit_window_seconds}s).",
            retry_after_seconds=int(retry_after) + 1,
        )

    # 5. Exactly one provider request, never retried ---------------------------
    guard.remember_key(idempotency_key)
    guard.begin(to_number)
    start_cooldown = True
    try:
        if before_submit is not None:
            await before_submit(check_recipient)
        log.add("info", f"Safety checks passed. Sending one call request to {provider.name}.")
        accepted = await provider.place_call(
            outbound or OutboundCallRequest(
                to_number=to_number,
                from_number=settings.plivo_from_number,
                answer_url=PLIVO_SAMPLE_ANSWER_URL,
                answer_method="GET",
            )
        )
    except CallServiceError:
        start_cooldown = False
        raise
    except TelephonyError as exc:
        start_cooldown = exc.outcome_uncertain
        if exc.outcome_uncertain:
            log.add("warn", "Outcome uncertain. Not retrying automatically.")
        raise fail(
            exc.code,
            _PROVIDER_HTTP_STATUS.get(exc.code, 502),
            exc.message,
            hint=_PROVIDER_HINTS.get(exc.code),
            outcome_uncertain=exc.outcome_uncertain,
        ) from exc
    finally:
        guard.finish(to_number, start_cooldown=start_cooldown)

    log.add(
        "info",
        f"{provider.name} accepted the call request (request_uuid {accepted.request_id}). "
        "This confirms acceptance only, not that the phone rang or was answered.",
    )
    return TestCallResult(accepted=accepted, to_masked=mask_number(to_number), events=log.events)
