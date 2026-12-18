"""Operator endpoints and authenticated Plivo callbacks for conversational calls."""

from __future__ import annotations

import asyncio
import logging
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from uuid import uuid4
from xml.etree.ElementTree import Element, SubElement, tostring

import httpx
from anyio import CancelScope
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, WebSocket
from fastapi.responses import FileResponse
from plivo.utils.signature_v3 import construct_post_url, get_signature_v3
from starlette.websockets import WebSocketDisconnect, WebSocketState

from app.api.operator_auth import operator
from app.config import BACKEND_DIR, Settings, get_settings
from app.services.authorized_recipients import AuthorizedRecipients
from app.services.call_service import CallServiceError, place_test_call
from app.telephony import build_telephony_provider, plivo_missing_settings
from app.telephony.base import ConnectionCheck, OutboundCallRequest, VerificationState
from app.telephony.plivo_provider import PlivoHangup
from app.voice.diagnostics import record_failure
from app.voice.extraction import check_model, extract
from app.voice.preflight import verify_deepgram, verify_gemini
from app.voice.interview import InterviewState, interview_report
from app.voice.prompts import prompt_configuration
from app.voice.recognition import Recognition
from app.voice.session import DEFAULT_GREETING, DEFAULT_PROMPT, Conversation, ConversationRequest, now
from app.voice.storage import ConversationStore
from app.voice.webhooks import callback_fields, signature_valid

logger = logging.getLogger(__name__)
router = APIRouter()
CALLS = "/api/conversations"
PLIVO = "/api/telephony/plivo"
MEDIA = "/ws/telephony/plivo"
PROVIDER_ID = re.compile(r"^[A-Za-z0-9-]{8,128}$")
INITIALIZATION_TIMEOUT = 120
STATUS_POLL_SECONDS = 5


class Conversations:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None):
        self.settings = settings
        self.transport = transport
        self.store = ConversationStore(settings)
        self.recipients = AuthorizedRecipients(BACKEND_DIR / settings.authorized_recipients_db, settings.valid_allowlist())
        self.active: Conversation | None = None
        self.recovering = self.store.pending()
        self.recent: dict[str, Conversation] = {}
        self.provider_checks: dict[str, ConnectionCheck] = {}
        self.provider_checks_at: float | None = None
        self.interview_provider_checks: dict[str, ConnectionCheck] = {}
        self.interview_provider_checks_at: float | None = None
        self.provider_lock = asyncio.Lock()

    def get(self, session_id: str) -> Conversation | None:
        return self.recent.get(session_id)

    def active_status(self) -> dict | None:
        if self.active:
            return self.active.public(live=True) | {"reservation_pending": True}
        if self.recovering:
            return self.recovering["call"] | {"reservation_pending": True}
        return None

    def checkpoint(self, call: Conversation, *, required: bool = False) -> None:
        if self.active is call:
            try:
                self.store.save_pending({
                    "submitted_to_provider": call.submitted_to_provider,
                    "record_audio": call.record_audio,
                    "retain_transcript": call.retain_transcript,
                    "call": call.public() | {"events": call.events, "reservation_pending": True},
                })
            except OSError:
                if required:
                    raise
                logger.warning("Could not update the reservation for %s", call.id)

    def reserve(self, body: ConversationRequest, interview: InterviewState | None = None) -> Conversation:
        if active := self.active_status():
            raise HTTPException(409, {"message": "A conversational call is already reserved or active.",
                                      "call_id": active["id"]})
        settings = self.settings
        max_seconds = (interview.hard_seconds if interview else
                       min(body.max_duration_seconds or settings.max_call_duration_seconds, settings.max_call_duration_seconds))
        record_audio = settings.recording_enabled and (
            body.recording if body.recording_mode is None else body.recording_mode != "disabled"
        )
        retain_transcript = record_audio or (body.recording_mode is None and settings.transcript_retention_enabled)
        mode = body.recording_mode or ("verbal_consent" if record_audio or retain_transcript else "disabled")
        prior_consent = None
        if mode == "prior_consent":
            try:
                prior_consent = self.recipients.prior_recording_consent(body.to)
            except (OSError, sqlite3.Error) as exc:
                raise HTTPException(503, "The recording consent record could not be checked.") from exc
            if not prior_consent:
                raise HTTPException(422, "This recipient has no documented recording consent. Choose verbal consent.")
        call = Conversation(body, max_seconds, record_audio, retain_transcript,
                            recording_mode=mode, prior_consent_at=prior_consent, interview=interview)
        call.recognition = Recognition(body.recognition_profile or settings.stt_default_profile,
                                       body.vocabulary_group or settings.stt_default_vocabulary).public(settings)
        if call.record_audio or call.retain_transcript:
            call.consent = "pending"
        if call.record_audio:
            call.recording_status = "awaiting_authorization"
        if call.retain_transcript:
            call.transcript_status = "awaiting_authorization"
        call.events.append({"status": call.status, "at": call.created_at})
        self.active = call
        try:
            if interview:
                self.store.save_interview_application(call)
            self.checkpoint(call, required=True)
        except OSError as exc:
            self.active = None
            logger.warning("Could not persist reservation for %s", call.id)
            raise HTTPException(503, "Could not save the call reservation. No call was placed.") from exc
        self.recent[call.id] = call
        for session_id in list(self.recent)[:-30]:
            del self.recent[session_id]
        return call

    async def finalize(self, call: Conversation, reason: str, error: str | None = None) -> None:
        call.end(reason, error)
        if call.finalization_task is None:
            call.finalization_task = asyncio.create_task(self._finalize(call))
        await asyncio.shield(call.finalization_task)

    async def _finalize(self, call: Conversation) -> None:
        try:
            if call.interview:
                call.interview_report = interview_report(call)
            if self.active is call:
                self.store.save_attempt(call.public() | {"events": call.events})
                self.store.release_pending()
                self.active = None
            folder = await self.store.save_async(call)
            if call.transcript_status == "available" and call.interview is None:
                call.extraction = await extract(call, self.settings, self.transport)
                await asyncio.to_thread(self.store.save_metadata, folder, call)
            await asyncio.to_thread(self.store.prune)
        except (OSError, ValueError):
            call.error = call.error or "Could not save all call results."
            logger.warning("Could not save call results for %s", call.id)
        finally:
            call.audio.clear()
            if call.transcript_status != "available":
                call.transcript.clear()

    async def hangup(self, call: Conversation) -> bool:
        if call.provider_finished:
            return True
        provider = build_telephony_provider(self.settings, transport=self.transport)
        if provider is None or not (call.call_uuid or call.request_id):
            return False
        try:
            if await provider.hang_up(call.call_uuid, call.request_id):
                call.provider_finished = True
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Plivo hang-up for %s failed (%s)", call.id, type(exc).__name__)
        return call.provider_finished

    async def check_answer_url(self, call: Conversation, url: str) -> None:
        token = self.settings.plivo_auth_token
        if not token:
            raise CallServiceError("callback_unreachable", 503, "Plivo callback authentication is unavailable.")
        data = {"AiraLexoProbe": call.id}
        nonce = uuid4().hex
        signature = get_signature_v3(token.get_secret_value(), construct_post_url(url, data).decode(), nonce).decode()
        headers = {"X-Plivo-Signature-V3": signature, "X-Plivo-Signature-V3-Nonce": nonce}
        try:
            async with httpx.AsyncClient(transport=self.transport, timeout=6) as client:
                response = await client.post(url, data=data, headers=headers)
            if response.status_code == 204 and response.headers.get("x-airalexo-callback-probe") == call.id:
                return
            logger.warning("Public answer callback probe for %s returned HTTP %d", call.id, response.status_code)
        except httpx.HTTPError as exc:
            logger.warning("Public answer callback probe for %s failed (%s)", call.id, type(exc).__name__)
        raise CallServiceError("callback_unreachable", 503, "The public Plivo answer callback is unavailable. Check Cloudflare and Caddy.")

    async def completed_call(self, call_uuid: str | None, request_id: str | None, *, allow_empty: bool) -> PlivoHangup | None:
        provider = build_telephony_provider(self.settings, transport=self.transport)
        if provider is None:
            return None
        # The accepted outbound request UUID can also be the call UUID when no callback arrived.
        identity = call_uuid or request_id
        if identity and PROVIDER_ID.fullmatch(identity):
            try:
                if record := await provider.completed_call(identity):
                    return record
            except (httpx.HTTPError, ValueError):
                pass
        if allow_empty:
            try:
                if not await provider.has_live_or_queued_calls():
                    return PlivoHangup()
            except (httpx.HTTPError, ValueError):
                pass
        return None

    def note_hangup(self, call: Conversation, result: PlivoHangup) -> None:
        call.provider_finished = True
        call.call_uuid = call.call_uuid or result.call_uuid
        call.provider_hangup_code = result.code or call.provider_hangup_code
        call.provider_hangup_name = result.name or call.provider_hangup_name

    async def recover_pending(self) -> None:
        while pending := self.recovering:
            attempt = pending["call"]
            age = (datetime.now(UTC) - datetime.fromisoformat(attempt["created_at"])).total_seconds()
            result = (await self.completed_call(attempt["call_uuid"], attempt["request_id"],
                                                allow_empty=age >= INITIALIZATION_TIMEOUT)
                      if pending["submitted_to_provider"] else PlivoHangup())
            if result is not None:
                ended_at = now()
                recovered = attempt | {
                    "status": "failed", "ended_at": ended_at, "disconnect_reason": "backend_restarted",
                    "error_component": "Plivo" if result.code else "Call recovery",
                    "error": (result.failure_message() if result.code and not attempt["started_at"]
                              else "The backend restarted before the call results could be finalized."),
                    "call_uuid": attempt["call_uuid"] or result.call_uuid,
                    "provider_hangup_code": result.code, "provider_hangup_name": result.name,
                    "recording_consent": "unanswered" if attempt["recording_consent"] == "pending" else attempt["recording_consent"],
                    "recording_status": (("discarded" if attempt["recording_consent"] == "withdrawn" else
                                          "no_audio" if attempt["recording_consent"] == "granted" else "not_authorized")
                                         if pending["record_audio"] else "not_requested"),
                    "transcript_status": (("discarded" if attempt["recording_consent"] == "withdrawn" else
                                           "no_transcript" if attempt["recording_consent"] == "granted" else "not_authorized")
                                          if pending["retain_transcript"] else "not_requested"),
                    "reservation_pending": False,
                    "events": [*attempt["events"], {"status": "failed", "at": ended_at}],
                }
                if interview := attempt.get("interview"):
                    recovered["interview"] = {**interview, "phase": "ended", "topics_discussed": [], "pending_follow_ups": []}
                    recovered["interview_report"] = None
                try:
                    saved = self.store.attempt(attempt["id"])
                    if not saved or not saved.get("ended_at"):
                        self.store.save_attempt(recovered)
                    self.store.release_pending()
                except (OSError, ValueError):
                    logger.warning("Could not complete reservation recovery for %s", attempt["id"])
                else:
                    self.recovering = None
                    logger.info("Recovered the reservation for %s after confirming no call remained active", attempt["id"])
                    return
            await asyncio.sleep(STATUS_POLL_SECONDS)

    async def deadline(self, call: Conversation) -> None:
        next_check = 0.0
        while self.active is call:
            current = time.monotonic()
            age = current - call.created_monotonic
            media_active = call.started_monotonic is not None and not call.stop.is_set()
            if media_active and current - call.started_monotonic >= call.max_seconds:
                await self.hangup(call)
                call.end("maximum_duration")
            elif not media_active and not call.provider_finished and current >= next_check:
                next_check = current + STATUS_POLL_SECONDS
                result = await self.completed_call(call.call_uuid, call.request_id, allow_empty=age >= INITIALIZATION_TIMEOUT)
                if self.active is not call:
                    return
                if result is not None:
                    self.note_hangup(call, result)
                    logger.info("Plivo call %s confirmed ended (cause %s)", call.id, result.code or "unavailable")
                    if not call.started_at and not call.ended_at:
                        call.error_component = "Plivo" if result.code else "Plivo media stream"
                        call.end("provider_hangup" if result.code else "no_media_timeout", result.failure_message())
                elif not call.started_at and age >= INITIALIZATION_TIMEOUT and not call.ended_at:
                    if await self.hangup(call) or call.call_uuid:
                        call.end("no_media_timeout", "No media stream connected before the initialization deadline.")
                    elif call.status != "outcome_uncertain":
                        call.error = "No media stream connected. Waiting for Plivo to confirm the call is no longer active."
                        call.stamp("outcome_uncertain")
                    self.checkpoint(call)
            if call.provider_finished and (not call.stream_claimed or call.stream_closed):
                await self.finalize(call, call.disconnect_reason or "provider_hangup")
                return
            await asyncio.sleep(1)


@router.get(f"{CALLS}/config")
async def conversation_config(settings: Settings = Depends(get_settings)):
    blockers = settings.conversation_blockers()
    if not settings.live_calls_enabled:
        blockers.append("Live calls are disabled.")
    if plivo_missing_settings(settings):
        blockers.append("Configure the Plivo credentials and caller ID.")
    level, thinking_source = settings.gemini_thinking()
    if thinking_source == "provider_default" and settings.gemini_model in {"gemini-3.5-flash", "gemini-3.8-flash"}:
        level = "medium"
    return {
        "ready": not blockers, "blockers": blockers, "system_prompt": DEFAULT_PROMPT, "welcome_message": DEFAULT_GREETING,
        "prompts": prompt_configuration(),
        "stt_model": settings.deepgram_model, "llm_model": settings.gemini_model,
        "llm_thinking_level": level, "llm_thinking_source": thinking_source,
        "tts_english_model": settings.deepgram_tts_english_model if settings.deepgram_tts_models_configured() else None,
        "tts_tamil_model": settings.deepgram_tts_tamil_model if settings.deepgram_tts_models_configured() else None,
        "recording_enabled": settings.recording_enabled, "transcript_retention_enabled": settings.transcript_retention_enabled,
        "max_duration_seconds": settings.max_call_duration_seconds,
        "recognition": Recognition(settings.stt_default_profile, settings.stt_default_vocabulary).public(settings),
    }


@router.get(f"{CALLS}/model", dependencies=[Depends(operator)])
async def verified_model(request: Request):
    manager: Conversations = request.app.state.conversations
    return {"model": manager.settings.gemini_model, "verified": await check_model(manager.settings, manager.transport)}


@router.post(f"{CALLS}/verify", dependencies=[Depends(operator)])
async def verify_conversation_providers(request: Request):
    return await check_voice_providers(request.app.state.conversations)


async def check_voice_providers(manager: Conversations, *, interview: bool = False):
    async with manager.provider_lock:
        checked_at = manager.interview_provider_checks_at if interview else manager.provider_checks_at
        if checked_at is None or time.monotonic() - checked_at >= 30:
            deepgram = (verify_deepgram(manager.settings, interview=True) if interview
                        else verify_deepgram(manager.settings))
            (stt, tts), gemini = await asyncio.gather(
                deepgram, verify_gemini(manager.settings, manager.transport),
            )
            checks = {"deepgram_stt": stt, "deepgram_tts": tts, "gemini": gemini}
            if interview:
                manager.interview_provider_checks = checks
                manager.interview_provider_checks_at = time.monotonic()
            else:
                manager.provider_checks = checks
                manager.provider_checks_at = time.monotonic()
        return voice_readiness(manager.interview_provider_checks if interview else manager.provider_checks)


@router.get(f"{CALLS}/verify", dependencies=[Depends(operator)])
def cached_voice_readiness(request: Request):
    return voice_readiness(request.app.state.conversations.provider_checks)


def voice_readiness(checks: dict[str, ConnectionCheck]):
    if not checks:
        return None
    return {
        "ready": all(check.state == VerificationState.VERIFIED for check in checks.values()),
        "providers": {key: {"verification": check.state, "detail": check.detail,
                            **({"model_version": check.info["model_version"]} if "model_version" in check.info else {})}
                      for key, check in checks.items()},
    }


@router.post("/api/calls/conversation", status_code=202, dependencies=[Depends(operator)])
async def start_conversation(
    body: ConversationRequest, request: Request,
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
):
    return await start_outbound_conversation(body, request, idempotency_key)


async def start_outbound_conversation(
    body: ConversationRequest, request: Request, idempotency_key: str | None,
    *, interview: InterviewState | None = None,
):
    manager: Conversations = request.app.state.conversations
    settings = manager.settings
    if blockers := settings.conversation_blockers():
        raise HTTPException(503, blockers[0])
    recording_requested = body.recording if body.recording_mode is None else body.recording_mode != "disabled"
    if recording_requested and not settings.recording_enabled:
        raise HTTPException(422, "Recording is disabled by server configuration.")
    checks = manager.interview_provider_checks if interview else manager.provider_checks
    for key, label in (("deepgram_stt", "Deepgram STT"), ("deepgram_tts", "Deepgram TTS"), ("gemini", "Gemini")):
        check = checks.get(key)
        if check is None or check.state != VerificationState.VERIFIED:
            raise HTTPException(409, f"Verify {label} before starting an AI call.")
    prepared = body.model_copy(update={"to": body.to.strip()})
    call = manager.reserve(prepared, interview=interview) if interview else manager.reserve(prepared)
    public = settings.public_base_url.rstrip("/")
    outbound = OutboundCallRequest(
        call.request.to, settings.plivo_from_number, f"{public}{PLIVO}/answer/{call.id}", "POST",
        ring_url=f"{public}{PLIVO}/ring/{call.id}", hangup_url=f"{public}{PLIVO}/hangup/{call.id}",
        time_limit=call.max_seconds, ring_timeout=45,
    )

    async def before_submit(check_recipient: Callable[[], None]) -> None:
        await manager.check_answer_url(call, outbound.answer_url)
        check_recipient()
        call.submitted_to_provider = True
        try:
            manager.checkpoint(call, required=True)
        except OSError:
            call.submitted_to_provider = False
            raise

    try:
        result = await place_test_call(
            to_number=call.request.to, idempotency_key=idempotency_key, settings=settings,
            guard=request.app.state.call_guard, outbound=outbound,
            provider=build_telephony_provider(settings, transport=manager.transport),
            recipient_is_authorized=request.app.state.authorized_recipients.contains,
            recipient_has_opted_out=manager.store.is_opted_out,
            before_submit=before_submit,
        )
    except CallServiceError as exc:
        if exc.outcome_uncertain:
            if call.status == "submitted":
                call.error = "Provider outcome uncertain. Check your handset and Plivo Call Logs."
                call.stamp("outcome_uncertain")
            if manager.active is call:
                call.deadline_task = asyncio.create_task(manager.deadline(call))
                manager.checkpoint(call)
        else:
            if exc.code == "recipient_authorization_unavailable":
                component, detail = "Call safety checks", str(exc)
            elif exc.code == "callback_unreachable":
                component, detail = "Plivo answer callback", str(exc)
            elif exc.http_status >= 500:
                component, detail = "Plivo", "Plivo did not accept the conversational call."
            else:
                component, detail = "Call safety checks", str(exc)
            call.error_component = component
            await manager.finalize(call, exc.code, detail)
        raise HTTPException(exc.http_status, {"message": call.error or "Call outcome uncertain. Check Plivo Call Logs.",
                                              "call_id": call.id}) from exc
    except (Exception, asyncio.CancelledError) as exc:
        with CancelScope(shield=True):
            logger.warning("Call initialization for %s interrupted (%s)", call.id, type(exc).__name__)
            if call.submitted_to_provider:
                call.error = "Provider outcome uncertain. Check your handset and Plivo Call Logs."
                call.stamp("outcome_uncertain")
                if manager.active is call:
                    call.deadline_task = asyncio.create_task(manager.deadline(call))
            else:
                call.error_component = "Call initialization"
                await manager.finalize(call, "initialization_failed", "Call initialization failed before dialing.")
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise HTTPException(503, {"message": call.error, "call_id": call.id}) from exc
    call.request_id = result.accepted.request_id
    if call.status == "submitted":
        call.stamp("accepted")
    if manager.active is call:
        call.deadline_task = asyncio.create_task(manager.deadline(call))
        manager.checkpoint(call)
    return call.public(live=True)


@router.post(f"{PLIVO}/{{kind}}/{{session_id}}", include_in_schema=False)
async def plivo_callback(kind: str, session_id: str, request: Request):
    if kind not in {"ring", "answer", "hangup", "stream-status"}:
        raise HTTPException(404)
    manager: Conversations = request.app.state.conversations
    settings = manager.settings
    fields = await callback_fields(request, settings, f"{PLIVO}/{kind}/{session_id}")
    call = manager.get(session_id)
    if call is None:
        raise HTTPException(404)
    if kind == "answer" and fields == {"AiraLexoProbe": session_id} and manager.active is call:
        return Response(status_code=204, headers={"X-AiraLexo-Callback-Probe": session_id})
    logger.info("Authenticated Plivo %s callback for %s", kind, call.id)
    uuid = fields.get("CallUUID") or fields.get("CallUuid") or ""
    request_uuid = fields.get("RequestUUID")
    if request_uuid and call.request_id and request_uuid != call.request_id:
        raise HTTPException(409, "Call request identifier mismatch.")
    if not PROVIDER_ID.fullmatch(uuid) or not call.bind_call(uuid):
        raise HTTPException(409, "Call identifier mismatch.")
    if not call.request_id and request_uuid and PROVIDER_ID.fullmatch(request_uuid):
        call.request_id = request_uuid
    if kind == "answer":
        if manager.active is not call or call.ended_at or call.stream_claimed or settings.conversation_blockers():
            raise HTTPException(409, "This conversation is unavailable.")
        if call.status == "outcome_uncertain":
            call.error = None
        if call.answered_monotonic is None:
            call.answered_monotonic = time.monotonic()
        call.stamp("answered")
        manager.checkpoint(call)
        xml = Element("Response")
        stream = SubElement(xml, "Stream", {
            "bidirectional": "true", "keepCallAlive": "true", "audioTrack": "inbound",
            "streamTimeout": str(call.max_seconds), "contentType": "audio/x-mulaw;rate=8000",
            "statusCallbackUrl": f"{settings.public_base_url.rstrip('/')}{PLIVO}/stream-status/{call.id}",
            "statusCallbackMethod": "POST",
        })
        stream.text = f"{settings.public_ws_url.rstrip('/')}{MEDIA}/{call.id}"
        SubElement(xml, "Hangup")
        return Response(tostring(xml, encoding="utf-8", xml_declaration=True), media_type="application/xml")
    if kind == "ring" and call.status in {"submitted", "accepted", "outcome_uncertain"}:
        call.stamp("ringing")
        manager.checkpoint(call)
    if kind == "hangup":
        result = PlivoHangup.from_fields(uuid, fields.get("HangupCauseCode"), fields.get("HangupCauseName"))
        manager.note_hangup(call, result)
        error = result.failure_message() if not call.started_at else None
        if error and not call.ended_at:
            call.error_component = "Plivo"
        call.end("provider_hangup", error)
        if not call.stream_claimed or call.stream_closed:
            await manager.finalize(call, "provider_hangup", error)
    if kind == "stream-status" and fields.get("Event", "").lower() == "failed":
        if not call.ended_at:
            call.error_component = "Plivo media stream"
        call.end("stream_failed", "Plivo reported a media stream failure.")
        if not call.stream_claimed and await manager.hangup(call):
            await manager.finalize(call, "stream_failed")
    return Response(status_code=204)


@router.websocket(f"{MEDIA}/{{session_id}}")
async def plivo_media(websocket: WebSocket, session_id: str):
    manager: Conversations = websocket.app.state.conversations
    settings = manager.settings
    if not signature_valid(websocket, settings, "GET", f"{MEDIA}/{session_id}"):
        await websocket.close(1008)
        return
    call = manager.get(session_id)
    if call is None or call.status != "answered" or call.stream_claimed or settings.conversation_blockers():
        await websocket.close(1008)
        return
    call.stream_claimed = True
    try:
        await websocket.accept()
        async with asyncio.timeout(8):
            start = await websocket.receive_json()
            if isinstance(start, dict) and start.get("event") == "connected":
                start = await websocket.receive_json()
        start_fields = start.get("start") if isinstance(start, dict) and start.get("event") == "start" else None
        if not isinstance(start_fields, dict):
            raise ValueError("No start event")
        stream_id, call_uuid = start_fields.get("streamId"), start_fields.get("callId")
        media_format = start_fields.get("mediaFormat") or {}
        if (
            not isinstance(stream_id, str) or not PROVIDER_ID.fullmatch(stream_id)
            or call_uuid != call.call_uuid or not isinstance(media_format, dict)
            or start_fields.get("tracks", ["inbound"]) != ["inbound"]
            or media_format.get("encoding") != "audio/x-mulaw" or str(media_format.get("sampleRate")) != "8000"
        ):
            raise ValueError("Invalid stream identifiers or codec")
        call.start(stream_id)
        logger.info("Plivo WebSocket start confirmed for %s", call.id)
        manager.checkpoint(call)
        pipeline = getattr(websocket.app.state, "conversation_pipeline", None)
        if pipeline is None:
            from app.voice.pipeline import run_pipeline

            pipeline = run_pipeline
        await pipeline(websocket, manager, call)
    except WebSocketDisconnect:
        if not call.started_at:
            record_failure(call, "Plivo media stream", "The media stream disconnected before it was ready.")
            call.end("stream_setup_failed")
    except Exception as exc:
        if not call.started_at:
            record_failure(call, "Plivo media stream", "Media stream did not establish a valid session.", exception=exc)
            call.end("stream_setup_failed")
        else:
            record_failure(call, "Voice pipeline", "The conversation pipeline stopped unexpectedly.", exception=exc)
            call.end("pipeline_failure")
    finally:
        with CancelScope(shield=True):
            if websocket.application_state == WebSocketState.CONNECTED:
                with suppress(RuntimeError, OSError, WebSocketDisconnect):
                    await websocket.close()
            call.stream_closed = True
            if not call.provider_finished:
                await manager.hangup(call)
            call.end("media_disconnected")
            if call.provider_finished:
                await manager.finalize(call, "media_disconnected")
            else:
                manager.checkpoint(call)


@router.get(CALLS, dependencies=[Depends(operator)])
async def history(request: Request):
    return await call_history(request, interview=False)


async def call_history(request: Request, *, interview: bool):
    manager: Conversations = request.app.state.conversations
    entries = await asyncio.to_thread(manager.store.history)
    for entry in entries:
        call = manager.get(entry["id"])
        if call and call.finalization_task and not call.finalization_task.done():
            entry["artifacts_pending"] = True
    return [entry for entry in entries if bool(entry.get("interview")) == interview]


@router.get(f"{CALLS}/active", dependencies=[Depends(operator)])
async def active_call(request: Request):
    manager: Conversations = request.app.state.conversations
    active = manager.active_status()
    return active if active and not active.get("interview") else None


@router.get(f"{CALLS}/{{session_id}}", dependencies=[Depends(operator)])
async def live_call(session_id: str, request: Request):
    manager: Conversations = request.app.state.conversations
    if active := manager.active_status():
        if active["id"] == session_id:
            return active
    if call := manager.get(session_id):
        return call.public(live=True) | {"artifacts_pending": bool(call.finalization_task and not call.finalization_task.done())}
    if attempt := await asyncio.to_thread(manager.store.attempt, session_id):
        return attempt
    raise HTTPException(404, "No current session.")


@router.post(f"{CALLS}/{{session_id}}/end", dependencies=[Depends(operator)])
async def end_call(session_id: str, request: Request):
    manager: Conversations = request.app.state.conversations
    call = manager.get(session_id)
    if call is None or call.ended_at:
        raise HTTPException(404, "No active call.")
    if not await manager.hangup(call):
        raise HTTPException(409, "Plivo did not confirm termination. Check the handset or Plivo console.")
    call.end("operator_ended")
    if not call.stream_claimed:
        await manager.finalize(call, "operator_ended")
    return call.public(live=True)


@router.get(f"{CALLS}/{{session_id}}/files/{{name}}", dependencies=[Depends(operator)])
async def download(session_id: str, name: str, request: Request):
    manager: Conversations = request.app.state.conversations
    path = manager.store.file(session_id, name)
    if path is None:
        raise HTTPException(404, "Artifact is unavailable.")
    return FileResponse(path, headers={"Cache-Control": "private, no-store"}, filename=path.name)


@router.delete(f"{CALLS}/{{session_id}}", status_code=204, dependencies=[Depends(operator)])
async def delete(session_id: str, request: Request):
    manager: Conversations = request.app.state.conversations
    if (active := manager.active_status()) and active["id"] == session_id:
        raise HTTPException(409, "The active call reservation has not been released.")
    call = manager.get(session_id)
    if call and (not call.finalization_task or not call.finalization_task.done()):
        raise HTTPException(409, "Call is still in progress or finalizing.")
    await asyncio.to_thread(manager.store.delete, session_id)
    manager.recent.pop(session_id, None)
    return Response(status_code=204)
