"""Operator-only browser media for a short, in-memory Sana interview."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from contextlib import suppress
from collections import deque
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.requests import HTTPConnection
from starlette.websockets import WebSocketState

from app.api.operator_auth import PRIVATE_HEADERS, operator, operator_session_expiry
from app.config import DASHBOARD_ORIGINS, TELEPHONY_SAMPLE_RATE, Settings, get_settings
from app.voice.sana_audio_upload import FORMATS, MAX_UPLOAD_BYTES, UploadAudioError, convert_upload
from app.voice.interview import (
    INTERVIEW_CLOSE_GRACE, INTERVIEWER_NAME, InterviewRequest, InterviewState, interview_report,
)
from app.voice.recognition import Recognition
from app.voice.session import Conversation, ConversationRequest
from app.voice.storage import WEB_CALL_AUDIT, ConversationStore, write_json
from app.voice.web_call_options import resolve

router = APIRouter(prefix="/api/voice-lab")
logger = logging.getLogger(__name__)
TEST_NUMBER = "+919000000001"
TARGET_SECONDS = 120
PACKET_BYTES = TELEPHONY_SAMPLE_RATE // 50
PACKET_BURST = 30.0
PACKET_RATE = 55
WEB_CALL_FIELDS = ("candidate_name", "role", "job_description", "resume_text", "priority_requirements",
                   "target_duration_seconds")
WEB_CALL_START_LIMIT = 64_000
AUDIT_EVENTS = 2000
AUDIT_EVENTS_LIVE = 80


class InMemoryInterview:
    """Pipeline hooks without a telephony provider, recipient registry, or file store."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = self
        self.recipients = self
        self.opted_out = False

    def checkpoint(self, call: Conversation) -> None:
        pass

    def clear_prior_consent(self, *, number: str) -> None:
        pass

    def opt_out(self, number: str) -> None:
        self.opted_out = True

    async def hangup(self, call: Conversation) -> bool:
        call.stop.set()
        return True


def snapshot(call: Conversation, *, finished: bool = False) -> dict:
    result = {
        "event": "interviewStatus",
        "status": call.status,
        "finished": finished,
        "consent": call.consent,
        "phase": call.interview.phase if call.interview else None,
        "error": call.error,
        "interruptions": call.interruptions,
        "transcript": call.transcript[-40:] if call.can_retain_transcript else [],
        "interim": call.interim if call.can_retain_transcript else None,
    }
    if call.interview and call.interview.web_call:
        result |= {
            "call_id": call.id, "identity": call.interview.identity, "participation": call.interview.agreement,
            "questions_asked": call.interview.questions_asked, "recording_status": call.recording_status,
            "transcript_status": call.transcript_status,
        }
    if call.speech_audit is not None:
        result["speech_audit"] = list(call.speech_audit)[-AUDIT_EVENTS_LIVE:]
        result["latency"] = call.performance.public()["latency"]
    return result


class BrowserInterviewMedia:
    """Adapt browser μ-law packets to the existing telephone media serializer."""

    def __init__(self, websocket: WebSocket, call: Conversation):
        self.websocket = websocket
        self.call = call
        self.write_lock = asyncio.Lock()
        self.packet_credit = PACKET_BURST
        self.credit_cap = PACKET_BURST
        self.last_packet = time.monotonic()
        self.reading = False
        # A web call stays open until its results are saved, so the final status reports them.
        self.hold_close = bool(call.interview and call.interview.web_call)

    def __getattr__(self, name: str):
        return getattr(self.websocket, name)

    async def receive(self):
        message = await self.websocket.receive()
        if message["type"] == "websocket.disconnect":
            return message
        if (data := message.get("bytes")) is not None:
            now = time.monotonic()
            if not self.reading:
                # The browser streams while the voice models load. Allow that backlog once, then return to the steady limit.
                self.reading = True
                self.credit_cap = PACKET_BURST + (now - self.last_packet) * PACKET_RATE
                self.packet_credit = self.credit_cap
            self.packet_credit = min(self.credit_cap, self.packet_credit + (now - self.last_packet) * PACKET_RATE) - 1
            self.credit_cap = max(PACKET_BURST, self.credit_cap - 1)
            self.last_packet = now
            if len(data) == PACKET_BYTES and self.packet_credit >= 0:
                return {"type": "websocket.receive", "text": json.dumps({
                    "event": "media", "streamId": self.call.stream_id,
                    "media": {"track": "inbound", "payload": base64.b64encode(data).decode("ascii")},
                })}
        elif (text := message.get("text")) and len(text) <= 384:
            try:
                reply = json.loads(text)
            except ValueError:
                reply = None
            if isinstance(reply, dict) and reply.get("streamId") == self.call.stream_id:
                name = reply.get("name")
                sequence = reply.get("sequenceNumber")
                if reply.get("event") == "endCall":
                    self.call.end("operator_ended")
                    return {"type": "websocket.disconnect", "code": 1000}
                if ((reply.get("event") == "playedStream" and isinstance(name, str) and len(name) <= 64)
                        or (reply.get("event") == "clearedAudio" and type(sequence) is int and sequence >= 0)):
                    return {"type": "websocket.receive", "text": text}
        self.call.end("invalid_browser_media", "The browser sent invalid or over-rate audio.")
        return {"type": "websocket.disconnect", "code": 1008}

    async def send_text(self, value: str):
        async with self.write_lock:
            await self.websocket.send_text(value)

    async def send_json(self, value: dict):
        async with self.write_lock:
            await self.websocket.send_json(value)

    async def close(self, code: int = 1000):
        if self.hold_close:
            return
        async with self.write_lock:
            if self.websocket.application_state != WebSocketState.CONNECTED:
                return
            if self.websocket.client_state == WebSocketState.CONNECTED:
                with suppress(OSError, RuntimeError, WebSocketDisconnect):
                    await self.websocket.send_json(snapshot(self.call, finished=True))
            with suppress(OSError, RuntimeError, WebSocketDisconnect):
                await self.websocket.close(code)


def local_call(settings: Settings) -> Conversation:
    from benchmarks.voice_lab.sana_corpus import cases

    sample = next(row for row in cases() if row["id"] == "sana-backend")
    application = InterviewRequest(**(sample["interview"] | {"target_duration_seconds": TARGET_SECONDS}),
                                   to=TEST_NUMBER, contact_authorized=True, recording_mode="verbal_consent")
    organization = settings.interview_organization(practice=True)
    interview = InterviewState(application, organization, tuple(sample["role_topics"]), TARGET_SECONDS,
                               local_microphone=True, organization_verified=bool(organization))
    request = ConversationRequest(to=TEST_NUMBER, agent_name=INTERVIEWER_NAME, company_name=organization or "Practice interview",
                                  recognition_profile="indian_english", vocabulary_group="none",
                                  recording_mode="verbal_consent")
    call = Conversation(request, interview.hard_seconds, False, True, recording_mode="verbal_consent",
                        interview=interview, provider_finished=True, consent="pending",
                        transcript_status="awaiting_authorization")
    call.start(str(uuid4()))
    return call


def web_call(settings: Settings, payload: dict, engine: object = None) -> Conversation:
    """Build an interview from the operator's own form, using the telephone wording over browser audio."""
    voice_options = resolve(settings, engine)
    application = InterviewRequest(
        **{key: payload[key] for key in WEB_CALL_FIELDS if key in payload},
        to=TEST_NUMBER, contact_authorized=True, phone_confirmed=True, recording_mode="verbal_consent",
    )
    if application.role not in settings.sana_roles:
        raise ValueError("Select a configured interview role.")
    maximum = settings.sana_hard_duration_seconds - INTERVIEW_CLOSE_GRACE
    target = min(application.target_duration_seconds or settings.sana_target_duration_seconds, maximum)
    organization = settings.interview_organization(practice=bool(settings.sana_personal_test_number))
    interview = InterviewState(application, organization, tuple(settings.sana_roles[application.role]), target,
                               web_call=True, organization_verified=bool(organization))
    request = ConversationRequest(to=TEST_NUMBER, agent_name=INTERVIEWER_NAME,
                                  company_name=organization or "Recruitment screening", language="en",
                                  recognition_profile="indian_english", recording_mode="verbal_consent")
    call = Conversation(request, interview.hard_seconds, settings.recording_enabled, True,
                        recording_mode="verbal_consent", interview=interview, provider_finished=True,
                        consent="pending", transcript_status="awaiting_authorization",
                        recording_status="awaiting_authorization" if settings.recording_enabled else "not_requested")
    call.recognition = Recognition("indian_english", settings.stt_default_vocabulary).public(settings)
    call.speech_audit = deque(maxlen=AUDIT_EVENTS)
    call.voice_options = voice_options
    call.start(str(uuid4()))
    return call


def parse_web_call(settings: Settings, start: str) -> Conversation:
    """Raise ValueError with an operator-readable message when the start request is unusable."""
    try:
        payload = json.loads(start)
    except ValueError as exc:
        raise ValueError("The web call request was not valid JSON.") from exc
    application = payload.get("application") if isinstance(payload, dict) else None
    if not isinstance(payload, dict) or payload.get("mode") != "web_call" or not isinstance(application, dict):
        raise ValueError("The web call request is missing the interview details.")
    try:
        return web_call(settings, application, payload.get("engine"))
    except ValidationError as exc:
        fields = ", ".join(sorted({str(error["loc"][0]) for error in exc.errors() if error.get("loc")}))
        raise ValueError(f"Check the interview details ({fields or 'application'}).") from exc


async def save_web_call(store: ConversationStore, call: Conversation) -> None:
    """Keep the consented recording and transcript, plus the operator's debug timeline, in interview history."""
    call.end("web_call_ended")
    call.interview_report = interview_report(call)
    await asyncio.to_thread(store.save_interview_application, call)
    folder = await store.save_async(call)
    await asyncio.to_thread(write_json, folder / WEB_CALL_AUDIT, {
        "call_id": call.id, "events": list(call.speech_audit or ()),
        "latency": call.performance.public()["latency"], "opening_evidence": call.opening_evidence,
        "interruptions": call.interruptions, "error": call.error, "voice_options": call.voice_options,
    })


def local_dashboard(connection: HTTPConnection) -> bool:
    origin = connection.headers.get("origin")
    return bool(connection.client and connection.client.host in {"127.0.0.1", "::1"}
                and origin in DASHBOARD_ORIGINS and origin == f"http://{connection.headers.get('host')}"
                and connection.headers.get("sec-fetch-site") != "cross-site")


@router.post("/sana/speech-audio", dependencies=[Depends(operator)])
async def prepare_speech_audio(request: Request, format: str, settings: Settings = Depends(get_settings)):
    if not local_dashboard(request):
        raise HTTPException(403, "Open the local Voice AI Lab to prepare audio.", headers=PRIVATE_HEADERS)
    if format not in FORMATS or request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "Choose an MP3, WAV, M4A, OGG, or WebM recording.", headers=PRIVATE_HEADERS)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Choose an audio file no larger than 25 MiB.", headers=PRIVATE_HEADERS)
        data.extend(chunk)
    if not data:
        raise HTTPException(422, "Choose a recording containing audio.", headers=PRIVATE_HEADERS)
    try:
        rate, audio = await asyncio.to_thread(convert_upload, settings, bytes(data), format)
    except UploadAudioError as exc:
        return JSONResponse({"detail": str(exc), "browser_decode_rate": exc.browser_decode_rate},
                            status_code=422, headers=PRIVATE_HEADERS)
    return Response(audio, media_type="application/octet-stream", headers=PRIVATE_HEADERS | {
        "X-Sana-Original-Rate": str(rate), "X-Sana-Telephone-Rate": str(TELEPHONY_SAMPLE_RATE),
    })


async def speech_baseline(websocket: WebSocket, settings: Settings) -> None:
    from app.voice.pipeline import build_stt
    from app.voice.sana_stt_probe import ESTIMATED_USD, MAX_BATCH_SECONDS, MAX_SECONDS, MAX_TAKES, recognize_clip

    if not settings.deepgram_api_key or not settings.deepgram_model.startswith("nova-3"):
        await websocket.send_json({"event": "error", "message": "This test requires the configured Nova-3 STT."})
        return
    await websocket.send_json({"event": "quote", "estimated_usd": ESTIMATED_USD, "max_takes": MAX_TAKES,
                               "max_seconds": MAX_SECONDS, "max_total_seconds": MAX_BATCH_SECONDS,
                               "model": settings.deepgram_model})
    async with asyncio.timeout(10):
        approval = await websocket.receive_text()
    if approval != f"approve-deepgram-{ESTIMATED_USD}":
        await websocket.close(1008)
        return
    await websocket.send_json({"event": "approved"})

    audio_budget = MAX_BATCH_SECONDS * TELEPHONY_SAMPLE_RATE
    for take in range(1, MAX_TAKES + 1):
        async with asyncio.timeout(300):
            clip = await websocket.receive_bytes()
        if not await asyncio.to_thread(operator_session_expiry, websocket, settings):
            await websocket.send_json({"event": "error", "message": "Sign in again to use speech diagnostics."})
            return
        if not 0 < len(clip) <= MAX_SECONDS * TELEPHONY_SAMPLE_RATE:
            await websocket.close(1008)
            return
        if len(clip) > audio_budget:
            await websocket.send_json({"event": "error", "message": "This clip exceeds the remaining approved audio time. Approve a new batch to continue."})
            return
        audio_budget -= len(clip)
        stt = build_stt(settings, local_call(settings))
        job = asyncio.create_task(recognize_clip(stt, clip, websocket.send_json))
        disconnect = asyncio.create_task(websocket.receive())
        try:
            async with asyncio.timeout(len(clip) / TELEPHONY_SAMPLE_RATE + 10):
                await asyncio.wait((job, disconnect), return_when=asyncio.FIRST_COMPLETED)
                if disconnect.done():
                    if disconnect.result()["type"] != "websocket.disconnect":
                        await websocket.close(1008)
                    return
                pcm, summary = job.result()
        except Exception as exc:
            logger.warning("Sana STT diagnostic could not finish (%s)", type(exc).__name__)
            await websocket.send_json({"event": "error", "message": "The Deepgram replay did not finish. Check the connection before trying again."})
            return
        finally:
            for task in (disconnect, job):
                if not task.done():
                    task.cancel()
            await asyncio.gather(disconnect, job, return_exceptions=True)
        await websocket.send_bytes(pcm)
        await websocket.send_json(summary | {"takes_remaining": MAX_TAKES - take,
                                              "audio_samples_remaining": audio_budget})
        del clip, pcm, job
        if not audio_budget:
            return


@router.websocket("/sana/microphone")
async def microphone(websocket: WebSocket, settings: Settings = Depends(get_settings)):
    if not local_dashboard(websocket) or not await asyncio.to_thread(operator_session_expiry, websocket, settings):
        await websocket.close(1008)
        return
    await websocket.accept()
    state = websocket.app.state
    if getattr(state, "sana_microphone_active", False):
        await websocket.send_json({"event": "error", "message": f"A local {INTERVIEWER_NAME} microphone test is already active."})
        await websocket.close(1013)
        return
    state.sana_microphone_active = True
    call = None
    media = None
    worker = None
    try:
        async with asyncio.timeout(5):
            start = await websocket.receive_text()
        if start == "speech-baseline":
            await speech_baseline(websocket, settings)
            return
        recorded = start.startswith("{")
        if not recorded and start not in {"start", "diagnostics"}:
            await websocket.close(1008)
            return
        if not settings.deepgram_api_key or not settings.gemini_api_key:
            await websocket.send_json({"event": "error", "message": "Configure the existing Deepgram and Gemini keys."})
            return
        if recorded:
            try:
                if len(start) > WEB_CALL_START_LIMIT:
                    raise ValueError("The interview details are too large.")
                call = parse_web_call(settings, start)
            except ValueError as exc:
                await websocket.send_json({"event": "error", "message": str(exc)})
                return
        else:
            call = local_call(settings)
        if start == "diagnostics":
            call.speech_audit = deque(maxlen=40)
        media = BrowserInterviewMedia(websocket, call)
        await media.send_json({"event": "ready", "streamId": call.stream_id})
        from app.voice.pipeline import run_pipeline

        pipeline = getattr(state, "conversation_pipeline", run_pipeline)
        worker = asyncio.create_task(pipeline(media, InMemoryInterview(settings), call))
        last = None
        next_auth = time.monotonic() + 5
        async with asyncio.timeout(call.max_seconds + 12):
            while not worker.done():
                if time.monotonic() >= next_auth:
                    if not await asyncio.to_thread(operator_session_expiry, websocket, settings):
                        call.transcript.clear()
                        call.interim = None
                        if call.speech_audit is not None:
                            call.speech_audit.clear()
                        call.end("operator_session_expired", "Sign in again to use the microphone test.")
                        break
                    next_auth = time.monotonic() + 5
                status = snapshot(call)
                if status != last and websocket.application_state == WebSocketState.CONNECTED:
                    await media.send_json(status)
                    last = status
                await asyncio.wait({worker}, timeout=.25)
            if worker.done():
                worker.result()
    except WebSocketDisconnect:
        pass
    except TimeoutError:
        if call:
            call.end("microphone_timeout", "The local microphone test reached its time limit.")
    except Exception as exc:
        logger.warning("Local Sana microphone pipeline failed (%s)", type(exc).__name__)
        if call:
            call.end("microphone_pipeline_failure", "The local voice pipeline could not complete the test.")
    finally:
        try:
            if call:
                call.stop.set()
            if worker and not worker.done():
                try:
                    await asyncio.wait_for(asyncio.shield(worker), timeout=12)
                except TimeoutError:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                except Exception as exc:
                    logger.warning("Local Sana microphone shutdown failed (%s)", type(exc).__name__)
            if call and call.interview and call.interview.web_call:
                try:
                    await save_web_call(state.conversations.store, call)
                except (OSError, ValueError) as exc:
                    logger.warning("Could not save the web call %s (%s)", call.id, type(exc).__name__)
                    call.error = call.error or "Could not save the web call results."
            if media:
                media.hold_close = False
                await media.close()
            elif websocket.application_state == WebSocketState.CONNECTED:
                with suppress(WebSocketDisconnect, RuntimeError, OSError):
                    await websocket.close()
            if call:
                call.transcript.clear()
                call.interim = None
                if call.speech_audit is not None:
                    call.speech_audit.clear()
        finally:
            state.sana_microphone_active = False
