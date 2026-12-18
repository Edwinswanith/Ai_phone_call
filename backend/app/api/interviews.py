"""Protected Sana entry points using the existing outbound call manager."""

import asyncio
import sqlite3
from dataclasses import dataclass
from threading import BoundedSemaphore

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from app.api.conversations import call_history, check_voice_providers, live_call, start_outbound_conversation, voice_readiness
from app.api.operator_auth import PRIVATE_HEADERS, operator
from app.services.resume_contacts import (
    ContactSuggestions, ResumeContacts, extract_resume_contacts, normalize_resume_mobile, suggest_resume_contacts,
)
from app.services.resume_extraction import (
    RESUME_FILE_BYTES, RESUME_TEXT_LIMIT, ResumeError, ResumeExtraction, ResumeFormat, extract_resume_in_worker,
)
from app.voice.interview import INTERVIEW_CLOSE_GRACE, INTERVIEWER_NAME, MIN_INTERVIEW_SECONDS, InterviewRequest, InterviewState
from app.voice.session import ConversationRequest
from app.voice.web_call_options import catalog

router = APIRouter(prefix="/api/interviews", dependencies=[Depends(operator)])
_resume_slots = BoundedSemaphore(2)


@dataclass(frozen=True)
class ResumePreview(ResumeExtraction):
    contacts: ResumeContacts


class ResumeContactRequest(BaseModel):
    text: str = Field(min_length=1, max_length=RESUME_TEXT_LIMIT)


@router.get("/config")
def config(request: Request):
    manager = request.app.state.conversations
    settings = manager.settings
    maximum = settings.sana_hard_duration_seconds - INTERVIEW_CLOSE_GRACE
    personal_number = settings.sana_personal_test_number
    blockers = settings.conversation_blockers()
    if personal_number and not settings.recording_enabled:
        blockers.append("Enable the consent-based recorder for the personal test.")
    return {
        "roles": list(settings.sana_roles), "organization": settings.interview_organization(practice=bool(personal_number)),
        "simulation_organization": settings.sana_simulation_organization,
        "interviewer_name": INTERVIEWER_NAME,
        "default_job_descriptions": {
            role: f"Screen for the {role.strip()} role. Discuss relevant experience with {', '.join(topic.strip() for topic in topics)}."
            for role, topics in settings.sana_roles.items()
        },
        "tts_english_model": settings.sana_tts_english_model,
        "stt_provider": "Deepgram", "stt_model": settings.deepgram_model, "llm_model": settings.gemini_model,
        "web_call_options": catalog(settings),
        "default_duration_seconds": min(settings.sana_target_duration_seconds, maximum),
        "minimum_duration_seconds": MIN_INTERVIEW_SECONDS, "maximum_duration_seconds": maximum,
        "resume_file_limit_bytes": RESUME_FILE_BYTES, "resume_text_limit": RESUME_TEXT_LIMIT,
        "live_enabled": settings.sana_live_enabled and not personal_number, "recording_enabled": settings.recording_enabled,
        "personal_test_number": personal_number or None,
        "blockers": blockers, "busy": manager.active_status() is not None,
        "active_interview_id": active["id"] if (active := manager.active_status()) and active.get("interview") else None,
    }


@router.get("")
async def history(request: Request):
    return await call_history(request, interview=True)


@router.get("/verify")
def cached_readiness(request: Request):
    return voice_readiness(request.app.state.conversations.interview_provider_checks)


@router.post("/verify")
async def verify_providers(request: Request):
    return await check_voice_providers(request.app.state.conversations, interview=True)


@router.post("/resume/extract")
async def resume_extract(request: Request, format: ResumeFormat) -> ResumePreview:
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    expected = "application/pdf" if format == "pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if media_type not in {expected, "application/octet-stream"}:
        raise HTTPException(415, "Upload a PDF or DOCX resume.", headers=PRIVATE_HEADERS)
    if not _resume_slots.acquire(blocking=False):
        raise HTTPException(429, "Resume extraction is busy. Try again in a moment.", headers=PRIVATE_HEADERS)
    try:
        try:
            declared = int(request.headers.get("content-length", "0"))
        except ValueError as exc:
            raise ResumeError("Invalid upload size.", 400) from exc
        if declared < 0:
            raise ResumeError("Invalid upload size.", 400)
        if declared > RESUME_FILE_BYTES:
            raise ResumeError("The resume must be 10 MB or smaller.", 413)
        payload = bytearray()
        async with asyncio.timeout(12):
            async for chunk in request.stream():
                if len(payload) + len(chunk) > RESUME_FILE_BYTES:
                    raise ResumeError("The resume must be 10 MB or smaller.", 413)
                payload.extend(chunk)
        result = await run_in_threadpool(extract_resume_in_worker, bytes(payload), format)
        return ResumePreview(result.text, result.format, result.pages, extract_resume_contacts(result.text))
    except ResumeError as exc:
        raise HTTPException(exc.status, str(exc), headers=PRIVATE_HEADERS) from exc
    except TimeoutError as exc:
        raise HTTPException(408, "The resume upload timed out. Try again.", headers=PRIVATE_HEADERS) from exc
    except ClientDisconnect as exc:
        raise HTTPException(400, "The resume upload did not finish.", headers=PRIVATE_HEADERS) from exc
    finally:
        _resume_slots.release()


@router.post("/resume/contacts")
def resume_contacts(body: ResumeContactRequest) -> ResumeContacts:
    return extract_resume_contacts(body.text)


@router.post("/resume/contacts/assist")
async def resume_contact_assistance(body: ResumeContactRequest, request: Request) -> ContactSuggestions:
    manager = request.app.state.conversations
    contacts = extract_resume_contacts(body.text)
    return await suggest_resume_contacts(contacts, manager.settings, request.app.state.http_transport)


@router.get("/{session_id}")
async def detail(session_id: str, request: Request):
    result = await live_call(session_id, request)
    if not result.get("interview"):
        raise HTTPException(404, "Interview session not found.")
    return result


@router.post("", status_code=202)
async def start(body: InterviewRequest, request: Request, idempotency_key: str | None = Header(None, alias="Idempotency-Key")):
    manager = request.app.state.conversations
    settings = manager.settings
    personal_number = settings.sana_personal_test_number
    if not settings.sana_live_enabled and not personal_number:
        raise HTTPException(503, f"{INTERVIEWER_NAME} interview calling is turned off (SANA_LIVE_ENABLED=false).")
    if not idempotency_key:
        raise HTTPException(422, "An idempotency key is required to start an interview.")
    if body.role not in settings.sana_roles:
        raise HTTPException(422, "Select a configured interview role.")
    number = normalize_resume_mobile(body.to)
    if not number:
        raise HTTPException(422, "Enter a valid Indian mobile number.")
    if personal_number and number != personal_number:
        raise HTTPException(403, f"{INTERVIEWER_NAME} is restricted to the configured personal test number.")
    if personal_number and (not settings.recording_enabled or body.recording_mode not in {None, "verbal_consent"}):
        raise HTTPException(422, "The personal test requires the separate verbal recording consent prompt.")
    if not body.phone_confirmed:
        raise HTTPException(422, "Confirm the candidate's destination mobile number.")
    maximum = settings.sana_hard_duration_seconds - INTERVIEW_CLOSE_GRACE
    target = body.target_duration_seconds or min(settings.sana_target_duration_seconds, maximum)
    if target > maximum:
        raise HTTPException(422, f"Set the target duration to {maximum} seconds or less.")
    if not manager.recipients.contains(number) or manager.store.is_opted_out(number):
        raise HTTPException(403, "The recipient must be authorized and eligible to receive calls.")
    # Live interviews use a notice with documented permission. A request
    # from an older client to ask for verbal consent continues unrecorded.
    recording_mode = "disabled"
    if personal_number:
        recording_mode = "verbal_consent"
    elif settings.recording_enabled:
        if body.recording_mode == "prior_consent":
            recording_mode = "prior_consent"  # The reservation verifies the documented permission.
        elif body.recording_mode is None:
            try:
                prior_consent = await asyncio.to_thread(manager.recipients.prior_recording_consent, number)
            except (OSError, sqlite3.Error) as exc:
                raise HTTPException(503, "The recording consent record could not be checked.") from exc
            if prior_consent:
                recording_mode = "prior_consent"
    organization = settings.interview_organization(practice=bool(personal_number))
    profile = InterviewState(body.model_copy(update={"to": number, "recording_mode": recording_mode}), organization,
                             tuple(settings.sana_roles[body.role]), target, personal_test=bool(personal_number),
                             organization_verified=bool(organization))
    call = ConversationRequest(to=number, agent_name=INTERVIEWER_NAME, company_name=organization or "Recruitment screening",
                               language="en", recognition_profile="indian_english", recording_mode=recording_mode)
    return await start_outbound_conversation(call, request, idempotency_key, interview=profile)
