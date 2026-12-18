"""Telephony provider adapters."""

from __future__ import annotations

import httpx

from app.config import Settings
from app.telephony.base import TelephonyProvider
from app.telephony.plivo_provider import PlivoProvider


def plivo_missing_settings(settings: Settings) -> list[str]:
    missing = []
    if settings.plivo_auth_id is None:
        missing.append("PLIVO_AUTH_ID")
    if settings.plivo_auth_token is None:
        missing.append("PLIVO_AUTH_TOKEN")
    if not settings.plivo_from_number:
        missing.append("PLIVO_FROM_NUMBER")
    return missing


def build_telephony_provider(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> TelephonyProvider | None:
    """Return the configured provider, or None when credentials are missing."""
    if settings.plivo_auth_id is None or settings.plivo_auth_token is None:
        return None
    return PlivoProvider(
        settings.plivo_auth_id.get_secret_value(),
        settings.plivo_auth_token.get_secret_value(),
        timeout_seconds=settings.provider_timeout_seconds,
        transport=transport,
    )
