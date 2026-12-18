"""Authenticate the local operator and enforce the dashboard's browser boundary."""

from __future__ import annotations

import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from starlette.requests import HTTPConnection

from app.config import DASHBOARD_ORIGINS, Settings, get_settings

router = APIRouter(prefix="/api/operator/session")
SESSION_COOKIE = "__Host-airalexo-operator"
COOKIE_OPTIONS = {"path": "/", "secure": True, "httponly": True, "samesite": "strict"}
PRIVATE_HEADERS = {"Cache-Control": "private, no-store"}


def check_dashboard_origin(request: Request, *, mutation: bool = False) -> None:
    origin = request.headers.get("origin")
    if (
        request.headers.get("sec-fetch-site") == "cross-site"
        or (origin is not None and origin not in DASHBOARD_ORIGINS)
        or (mutation and (origin is None or request.headers.get("x-airalexo-request") != "dashboard"))
    ):
        raise HTTPException(403, "Request must come from the local dashboard.", headers=PRIVATE_HEADERS)


def _operator_secret(settings: Settings) -> bytes | None:
    token = settings.conversation_operator_token
    value = token.get_secret_value() if token else ""
    return value.encode() if len(value) >= 32 else None


def _valid_bearer(authorization: str | None, operator_secret: bytes) -> bool:
    return bool(authorization and secrets.compare_digest(authorization.encode(), b"Bearer " + operator_secret))


def operator_session_expiry(connection: HTTPConnection, settings: Settings) -> int | None:
    secret = _operator_secret(settings)
    session_id = connection.cookies.get(SESSION_COOKIE)
    if secret and session_id:
        return connection.app.state.operator_sessions.expires_at(session_id, secret)
    return None


def operator(
    request: Request, response: Response, settings: Settings = Depends(get_settings),
    authorization: str | None = Header(None),
) -> None:
    check_dashboard_origin(request)
    secret = _operator_secret(settings)
    session_id = request.cookies.get(SESSION_COOKIE)
    if secret and session_id and request.app.state.operator_sessions.expires_at(session_id, secret):
        if request.method not in {"GET", "HEAD"}:
            check_dashboard_origin(request, mutation=True)
    elif not (secret and not session_id and "origin" not in request.headers and _valid_bearer(authorization, secret)):
        # Keep bearer authentication for existing non-browser API clients.
        raise HTTPException(401, "Sign in to the AI Conversation dashboard.", headers=PRIVATE_HEADERS)
    response.headers.update(PRIVATE_HEADERS)


@router.get("")
def status(request: Request, response: Response, settings: Settings = Depends(get_settings)):
    check_dashboard_origin(request)
    expires_at = operator_session_expiry(request, settings)
    response.headers.update(PRIVATE_HEADERS)
    return {"authenticated": expires_at is not None, "expires_at": expires_at}


@router.post("")
def login(
    request: Request, response: Response, settings: Settings = Depends(get_settings),
    authorization: str | None = Header(None),
):
    check_dashboard_origin(request, mutation=True)
    secret = _operator_secret(settings)
    if not secret or not _valid_bearer(authorization, secret):
        raise HTTPException(401, "The operator token was not accepted.", headers=PRIVATE_HEADERS)

    sessions = request.app.state.operator_sessions
    previous = request.cookies.get(SESSION_COOKIE)
    if previous and sessions.expires_at(previous, secret):
        sessions.revoke(previous, secret)
    session_id, expires_at = sessions.create(secret)
    response.set_cookie(SESSION_COOKIE, session_id, max_age=sessions.lifetime_seconds, **COOKIE_OPTIONS)
    response.headers.update(PRIVATE_HEADERS)
    return {"authenticated": True, "expires_at": expires_at}


@router.delete("", status_code=204)
def logout(request: Request, settings: Settings = Depends(get_settings)) -> Response:
    check_dashboard_origin(request, mutation=True)
    secret = _operator_secret(settings)
    session_id = request.cookies.get(SESSION_COOKIE)
    sessions = request.app.state.operator_sessions
    if secret and session_id and sessions.expires_at(session_id, secret):
        sessions.revoke(session_id, secret)
    response = Response(status_code=204, headers=PRIVATE_HEADERS)
    response.delete_cookie(SESSION_COOKIE, **COOKIE_OPTIONS)
    return response
