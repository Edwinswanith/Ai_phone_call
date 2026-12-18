"""HTTP routes. Thin layer: parse input, call services, shape output."""

from __future__ import annotations

import asyncio
from dataclasses import asdict

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import JSONResponse

from app.api.operator_auth import check_dashboard_origin
from app.config import PLIVO_SAMPLE_ANSWER_URL, PLIVO_SAMPLE_GREETING_TEXT, Settings, get_settings
from app.schemas import ErrorResponse, TestCallRequest, TestCallResponse
from app.services.call_service import CallServiceError, place_test_call
from app.services.phone import mask_number
from app.services.provider_status import collect_provider_statuses, status_to_dict
from app.telephony import build_telephony_provider

router = APIRouter(prefix="/api")


@router.get("/health")
async def health(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "status": "ok",
        "app_env": settings.app_env,
        "phase": 1,
        "live_calls_enabled": settings.live_calls_enabled,
    }


@router.get("/providers/status")
async def providers_status(
    request: Request,
    verify: bool = Query(False, description="Make read-only API calls to verify credentials"),
    plivo_only: bool = Query(False, description="Limit verification to the Plivo account"),
    settings: Settings = Depends(get_settings),
) -> dict:
    statuses = await collect_provider_statuses(
        settings, verify=verify, plivo_only=plivo_only, transport=request.app.state.http_transport,
        voice_checks=request.app.state.conversations.provider_checks,
    )
    registry = request.app.state.authorized_recipients
    store = request.app.state.conversations.store
    allowlist = await asyncio.to_thread(lambda: sorted(
        mask_number(entry.number) for entry in registry.list() if not store.is_opted_out(entry.number)
    ))
    return {
        "verified": verify,
        "telephony_provider": "plivo",
        "calling": {
            "app_env": settings.app_env,
            "live_calls_enabled": settings.live_calls_enabled,
            "allowlist": allowlist,
            "invalid_allowlist_entries": len(settings.invalid_allowlist_entries()),
            "rate_limit": {
                "max_calls": settings.call_rate_limit_max,
                "window_seconds": settings.call_rate_limit_window_seconds,
                "recipient_cooldown_seconds": settings.recipient_cooldown_seconds,
            },
            "greeting": {
                "type": "plivo_sample_answer_xml",
                "answer_url": PLIVO_SAMPLE_ANSWER_URL,
                "text": PLIVO_SAMPLE_GREETING_TEXT,
            },
        },
        "providers": [status_to_dict(s) for s in statuses],
    }


@router.post(
    "/calls/test",
    response_model=TestCallResponse,
    responses={
        400: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def test_call(
    body: TestCallRequest,
    request: Request,
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    settings: Settings = Depends(get_settings),
):
    check_dashboard_origin(request)
    provider = build_telephony_provider(settings, transport=request.app.state.http_transport)
    conversations = request.app.state.conversations
    try:
        if conversations.active or conversations.recovering:
            raise CallServiceError("duplicate_request", 409, "An AI conversation is still reserved or active.")
        result = await place_test_call(
            to_number=body.to,
            idempotency_key=idempotency_key,
            settings=settings,
            guard=request.app.state.call_guard,
            provider=provider,
            recipient_is_authorized=request.app.state.authorized_recipients.contains,
            recipient_has_opted_out=conversations.store.is_opted_out,
        )
    except CallServiceError as err:
        headers = (
            {"Retry-After": str(err.retry_after_seconds)} if err.retry_after_seconds else None
        )
        return JSONResponse(
            status_code=err.http_status,
            headers=headers,
            content={
                "error": {
                    "code": err.code,
                    "message": err.message,
                    "hint": err.hint,
                    "outcome_uncertain": err.outcome_uncertain,
                    "retry_after_seconds": err.retry_after_seconds,
                    "events": [asdict(e) for e in err.events],
                }
            },
        )

    return TestCallResponse(
        provider=result.accepted.provider,
        request_id=result.accepted.request_id,
        api_id=result.accepted.api_id,
        provider_message=result.accepted.provider_message,
        to=result.to_masked,
        greeting=PLIVO_SAMPLE_GREETING_TEXT,
        answer_url=PLIVO_SAMPLE_ANSWER_URL,
        note=(
            "The provider accepted the call request. This does not confirm that the phone rang "
            "or that the call was answered: confirm on the handset or in the Plivo console Call Logs."
        ),
        events=[asdict(e) for e in result.events],
    )
