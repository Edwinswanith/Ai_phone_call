"""Verify Plivo's V3 signatures against the public URL Plivo actually calls."""

from __future__ import annotations

from urllib.parse import parse_qsl

from fastapi import HTTPException, Request
from starlette.requests import HTTPConnection

from app.config import Settings


def signature_valid(
    connection: HTTPConnection, settings: Settings, method: str, path: str,
    fields: dict[str, str] | None = None, *, public_origin: str | None = None,
) -> bool:
    from plivo.utils.signature_v3 import validate_v3_signature

    nonce = connection.headers.get("x-plivo-signature-v3-nonce", "")
    signature = connection.headers.get("x-plivo-signature-v3", "")
    if not settings.plivo_auth_token or not (0 < len(nonce) <= 128 and 0 < len(signature) <= 512):
        return False
    if connection.scope["query_string"]:
        return False
    origin = public_origin if public_origin is not None else (
        settings.public_ws_url if method == "GET" else settings.public_base_url
    )
    if not origin:
        return False
    try:
        return validate_v3_signature(
            method, origin.rstrip("/") + path, nonce,
            settings.plivo_auth_token.get_secret_value(), signature, fields,
        )
    except (TypeError, ValueError, UnicodeError):
        return False


async def callback_fields(request: Request, settings: Settings, path: str, *,
                          public_origin: str | None = None) -> dict[str, str]:
    if request.headers.get("content-type", "").split(";")[0].lower() != "application/x-www-form-urlencoded":
        raise HTTPException(415, "Use URL-encoded Plivo callback fields.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 16384:
            raise HTTPException(413, "Callback payload is too large.")
        body.extend(chunk)
    try:
        pairs = parse_qsl(body.decode("utf-8"), keep_blank_values=True, max_num_fields=80, errors="strict")
    except (UnicodeError, ValueError) as exc:
        raise HTTPException(400, "Invalid callback fields.") from exc
    fields = dict(pairs)
    if len(fields) != len(pairs) or not signature_valid(
        request, settings, "POST", path, fields, public_origin=public_origin,
    ):
        raise HTTPException(403, "Invalid provider signature.")
    return fields
