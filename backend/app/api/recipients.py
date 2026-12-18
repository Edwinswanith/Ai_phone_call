"""Operator-only recipient authorization endpoints."""

from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, StrictBool

from app.api.operator_auth import PRIVATE_HEADERS, operator
from app.services.phone import normalize_indian_mobile

router = APIRouter(prefix="/api/authorized-recipients", dependencies=[Depends(operator)])


class RecipientRequest(BaseModel):
    number: str = Field(max_length=40)
    consent_confirmed: StrictBool = False


class RecordingConsentRequest(BaseModel):
    reference: str = Field(min_length=1, max_length=160)
    recording_consent_confirmed: StrictBool = False


@router.get("")
def list_recipients(request: Request) -> list[dict]:
    store = request.app.state.conversations.store
    return [
        asdict(recipient) | {"opted_out": store.is_opted_out(recipient.number)}
        for recipient in request.app.state.authorized_recipients.list()
    ]


@router.post("", status_code=201)
def add_recipient(body: RecipientRequest, request: Request) -> dict:
    number = normalize_indian_mobile(body.number)
    if number is None:
        raise HTTPException(422, "Enter a 10-digit Indian mobile number starting with 6, 7, 8 or 9.")
    if not body.consent_confirmed:
        raise HTTPException(422, "Confirm that the recipient agreed to receive the test call.")
    if request.app.state.conversations.store.is_opted_out(number):
        raise HTTPException(409, "This recipient has opted out of test calls.")
    recipient = request.app.state.authorized_recipients.add(number)
    if recipient is None:
        raise HTTPException(409, "This number is already authorized.")
    return asdict(recipient) | {"opted_out": False}


@router.delete("/{recipient_id}", status_code=204)
def remove_recipient(recipient_id: UUID, request: Request) -> Response:
    request.app.state.authorized_recipients.remove(str(recipient_id))
    return Response(status_code=204, headers=PRIVATE_HEADERS)


@router.post("/{recipient_id}/recording-consent")
def record_recording_consent(recipient_id: UUID, body: RecordingConsentRequest, request: Request) -> dict:
    reference = body.reference.strip()
    if not body.recording_consent_confirmed or not reference or not reference.isprintable():
        raise HTTPException(422, "Confirm documented consent to save audio and transcripts and enter a record reference.")
    registry = request.app.state.authorized_recipients
    recipient = registry.record_prior_consent(str(recipient_id), reference)
    if recipient is None:
        raise HTTPException(404, "This recipient is no longer authorized.")
    return asdict(recipient) | {"opted_out": request.app.state.conversations.store.is_opted_out(recipient.number)}


@router.delete("/{recipient_id}/recording-consent", status_code=204)
def clear_recording_consent(recipient_id: UUID, request: Request) -> Response:
    request.app.state.authorized_recipients.clear_prior_consent(recipient_id=str(recipient_id))
    return Response(status_code=204, headers=PRIVATE_HEADERS)
