"""Signed Plivo callbacks and media adapter for inbound Mira calls."""

import asyncio
import base64
import binascii
import json
import logging
import re
import time
from collections.abc import Callable
from contextlib import AsyncExitStack, suppress
from dataclasses import replace
from time import perf_counter
from urllib.parse import urlsplit
from xml.etree.ElementTree import Element, SubElement, tostring

from fastapi import APIRouter, Depends, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from pipecat.audio.g711 import pcm_to_ulaw, ulaw_to_pcm
from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection

from app.config import Settings, get_settings
from app.services.mira_appointments import MiraError
from app.services.mira_gemini import MiraTurn
from app.services.mira_phone_store import CallRepository, MiraPhoneRepository
from app.services.mira_transfer_settings import INDIAN_PHONE
from app.services.phone import is_valid_e164
from app.voice.deepgram_speech import DeepgramSpeechError, FluxSpeech
from app.voice.mira_hearing import HEALTH_TERMS
from app.voice.mira_phone_identity import EMERGENCY_GUIDANCE, PhoneGemini, agrees
from app.voice.mira_providers import (
    LiveGemini, LiveSpeech, MiraProviderError, NovaStream, ProviderUsage, gemini_client, readiness,
)
from app.voice.mira_recording import NOTICE, CallRecorder, LiveCall, refuses_recording, save_call, save_hangup
from app.voice.mira_voice import FRAME_BYTES, MiraVoiceSession, Utterance, VoiceEvent
from app.voice.webhooks import callback_fields, signature_valid

CALLBACK = "/api/telephony/plivo/mira"
MEDIA = "/ws/telephony/plivo/mira"
SESSION_ID = re.compile(r"^[a-f0-9]{32}$")
PROVIDER_ID = re.compile(r"^[A-Za-z0-9-]{8,128}$")
FALLBACK = "I'm sorry, I'm having trouble with the appointment system. I'll connect you to hospital reception."
logger = logging.getLogger(__name__)
router = APIRouter()


def _public_origin(url: str, scheme: str) -> bool:
    try:
        parsed = urlsplit(url)
        return (parsed.scheme == scheme and bool(parsed.hostname) and parsed.hostname not in
                {"localhost", "127.0.0.1", "::1"} and not parsed.username and not parsed.password
                and parsed.path in ("", "/") and not parsed.query and not parsed.fragment)
    except ValueError:
        return False


def enabled(settings: Settings) -> bool:
    return bool(settings.mira_inbound_enabled and settings.mira_inbound_routing_approved
                and settings.plivo_auth_token and settings.deepgram_stt_configured() and readiness(settings)["gemini"]
                and _public_origin(_https(settings), "https") and _public_origin(_wss(settings), "wss")
                and INDIAN_PHONE.fullmatch(settings.mira_inbound_number))


def _https(settings: Settings) -> str:
    return (settings.mira_public_base_url or settings.public_base_url).rstrip("/")


def _wss(settings: Settings) -> str:
    return (settings.mira_public_ws_url or settings.public_ws_url).rstrip("/")


def _store(connection: HTTPConnection, settings: Settings) -> MiraPhoneRepository:
    if not enabled(settings):
        raise HTTPException(404)
    repo = connection.app.state.mira_phone_repository
    if repo is None:
        raise HTTPException(503, "The separate hospital telephone database is unavailable.")
    return repo


def _xml(root: Element) -> Response:
    return Response(tostring(root, encoding="utf-8", xml_declaration=True), media_type="application/xml",
                    headers={"Cache-Control": "no-store"})


def _speak(root: Element, message: str) -> None:
    SubElement(root, "Speak", {"language": "en-GB"}).text = message


def _end(message: str | None = None) -> Response:
    root = Element("Response")
    if message:
        _speak(root, message)
    SubElement(root, "Hangup")
    return _xml(root)


def _call_uuid(fields: dict[str, str], key: str = "CallUUID") -> str:
    value = fields.get(key, "")
    if not PROVIDER_ID.fullmatch(value):
        raise HTTPException(400, "Invalid provider call identifier.")
    return value


def _number(value: str) -> str:
    value = value.strip()
    if re.fullmatch(r"[1-9][0-9]{9}", value):
        value = "+91" + value
    elif value.startswith("91") and len(value) == 12:
        value = "+" + value
    return value if is_valid_e164(value) else ""


@router.post(CALLBACK + "/answer")
async def answer(request: Request, settings: Settings = Depends(get_settings)) -> Response:
    repo = _store(request, settings)
    fields = await callback_fields(request, settings, CALLBACK + "/answer", public_origin=_https(settings))
    if (_number(fields.get("To", "")) != settings.mira_inbound_number
            or fields.get("Direction", "inbound").lower() != "inbound"):
        raise HTTPException(403, "The destination is not configured for Mira.")
    call_uuid = _call_uuid(fields)
    try:
        call, created = await run_in_threadpool(repo.reserve, call_uuid, _number(fields.get("From", "")),
                                               settings.mira_inbound_seconds)
    except MiraError as error:
        if error.code == "database_busy":
            raise HTTPException(503, "The hospital line is busy.") from None
        return _end("The appointment service is unavailable. Please call hospital reception.")
    if call is None:
        return _end("Mira is helping another caller. Please try again shortly or call hospital reception.")
    if not created and (call.get("closed_at") is not None or call["stream_deadline"] < repo.clock()):
        return _end()
    identifier = call["id"]
    root = Element("Response")
    stream = SubElement(root, "Stream", {"bidirectional": "true", "keepCallAlive": "true",
                                         "streamTimeout": str(settings.mira_inbound_seconds + 5),
                                         "contentType": "audio/x-mulaw;rate=8000"})
    stream.text = _wss(settings) + MEDIA + "/" + identifier
    SubElement(root, "Redirect", {"method": "POST"}).text = (
        _https(settings) + CALLBACK + "/continue/" + identifier
    )
    return _xml(root)


@router.post(CALLBACK + "/hangup")
async def hangup(request: Request, settings: Settings = Depends(get_settings)) -> Response:
    repo = _store(request, settings)
    fields = await callback_fields(request, settings, CALLBACK + "/hangup", public_origin=_https(settings))
    call_uuid = _call_uuid(fields)
    await run_in_threadpool(repo.finish, call_uuid)
    if settings.mira_recording_enabled:
        await run_in_threadpool(_save_files, repo, call_uuid, lambda call: save_hangup(settings, call, fields))
    return Response(status_code=204)


@router.post(CALLBACK + "/{stage}/{identifier}")
async def after_stream(stage: str, identifier: str, request: Request,
                       settings: Settings = Depends(get_settings)) -> Response:
    if stage not in {"continue", "dial-result"} or not SESSION_ID.fullmatch(identifier):
        raise HTTPException(404)
    repo = _store(request, settings)
    fields = await callback_fields(request, settings, f"{CALLBACK}/{stage}/{identifier}",
                                   public_origin=_https(settings))
    if stage == "dial-result":
        call_uuid = _call_uuid(fields, "DialALegUUID")
        status = fields.get("DialStatus", "")
        if status not in {"completed", "busy", "failed", "cancel", "timeout", "no-answer"}:
            raise HTTPException(400, "Unknown provider dial result.")
        if status == "completed":
            await run_in_threadpool(repo.dial_result, identifier, call_uuid, "reception_connected", missed=False)
            return _end()
        recorded = await run_in_threadpool(repo.dial_result, identifier, call_uuid, f"reception_{status}", missed=True)
        message = ("Reception did not answer. I've requested a callback." if recorded else
                   "Reception is unavailable. Please call hospital reception later.")
        return _end(message)
    call_uuid = _call_uuid(fields)
    transfer_store = request.app.state.mira_transfer_settings

    def select_destination() -> str | None:
        if transfer_store is not None:
            with suppress(MiraError):
                return transfer_store.destination()
        return None

    call = await run_in_threadpool(repo.continue_call, identifier, call_uuid, select_destination)
    if not call:
        return _end()
    if call["handoff_reason"] == "emergency":
        return _end(EMERGENCY_GUIDANCE)
    if call["handoff_reason"] == "callback_requested":
        return _end("I've requested a callback from hospital reception. Thank you for calling.")
    if call.get("phone_booking_completed"):
        return _end(None if call.get("phone_booking_announced") else "Your appointment is confirmed. Thank you.")
    if not call.get("transfer_number"):
        return _end("I can't transfer this call. I've requested a callback from reception." if call.get("callback_requested")
                    else "I can't transfer this call. Please contact hospital reception directly.")
    root = Element("Response")
    _speak(root, FALLBACK if call["handoff_reason"] in {"provider_unavailable", "session_limit"}
           else "I'll connect you to hospital reception.")
    action = _https(settings) + CALLBACK + "/dial-result/" + identifier
    dial = SubElement(root, "Dial", {"action": action, "method": "POST", "timeout": "20",
                                    "timeLimit": "600", "callerId": settings.mira_inbound_number})
    SubElement(dial, "Number").text = call["transfer_number"]
    return _xml(root)


def _save_files(repo: MiraPhoneRepository, call_uuid: str, save: Callable[[dict], object]) -> None:
    """Call files must never change how a call behaves, and their contents must never reach the log."""
    try:
        if call := repo.call_record(call_uuid):
            save(call)
    except Exception as error:  # noqa: BLE001 - a failed copy must not fail a patient's call
        logger.error("Mira call files were not saved: %s", type(error).__name__)


MAX_LOST_CHUNKS = 50  # About a second of audio. More than this means that the line is broken.
PHONE_GEMINI_REQUESTS = 50  # An eight-minute call, with every sentence answered by the model.


class PhoneVoice(MiraVoiceSession):
    """Mira's voice session with the spoken recording notice."""

    recorder: CallRecorder | None = None
    plan_all_speech = True
    quick_settle = .25
    silence_seconds = 9.0
    stt_reconnects = 2
    speech_attempts = 2
    database_retried = False
    silent_checks = 0
    silence_task: asyncio.Task | None = None
    last_turn: MiraTurn | None = None
    unheard = 0

    async def _unheard(self, current: Utterance, origin_at: float) -> None:
        self.unheard += 1
        if not self.last_turn or self.unheard > 2:
            await self._waiting_for_caller()
            return  # Keep listening. Answering every noise would talk over the caller.
        reply = self.last_turn.reply
        if not current.barged_in:  # Mira had finished, so the caller may have said something.
            reply = f"Sorry, I didn't catch that. {reply}"
        last = self.last_turn
        await self._speak(replace(last, reply=reply, result=None, metrics={}, tool_calls=[]), origin_at)
        self.last_turn = last

    def _agrees(self, text: str, pending: dict) -> bool:
        return agrees(text, pending, self.engine.repo.clock())

    async def on_playback(self, message: VoiceEvent) -> None:
        playback = self.playback
        await super().on_playback(message)
        if playback and playback.pending and self.completed_playback_id == playback.id:
            self.engine.heard_readback = playback.pending["readback"]

    async def _waiting_for_caller(self) -> None:
        self._stop_waiting()
        self.silence_task = asyncio.create_task(self._notice_silence())

    def _stop_waiting(self) -> None:
        if self.silence_task and self.silence_task is not asyncio.current_task():
            self.silence_task.cancel()
        self.silence_task = None

    async def _notice_silence(self) -> None:
        """Check on a quiet caller twice, then say goodbye instead of holding an empty line."""
        await asyncio.sleep(self.silence_seconds)
        if self.input or self.playback or self.answering or (self.pending_task and not self.pending_task.done()):
            return
        last, self.silent_checks = self.last_turn, self.silent_checks + 1
        if self.silent_checks > 2:
            await self._speak(MiraTurn("I still can't hear you, so I'll end the call here. Please call us again any time. Goodbye.",
                                       "phone_goodbye"), perf_counter())
            return
        pending = self.engine.snapshot()["pending"]
        if pending:
            turn = self.engine.repeat(pending)
            turn = replace(turn, reply=f"Are you still there? {turn.reply}")
        else:
            turn = MiraTurn("Are you still there?" if self.silent_checks == 1
                            else "I can't hear you at the moment. Please speak when you're ready.", "silence")
        await self._speak(turn, perf_counter())
        if not pending:
            self.last_turn, self.engine.last_reply = last, last.reply if last else ""

    async def speech_start(self) -> None:
        self._stop_waiting()
        await super().speech_start()

    async def stop(self) -> None:
        self._stop_waiting()
        await super().stop()

    async def _trace(self, current: Utterance, heard: str, *args) -> None:
        if heard:
            self.unheard = self.silent_checks = 0
        await super()._trace(current, heard, *args)

    async def _speak(self, result: MiraTurn, origin_at: float) -> None:
        if result.intent == "database_busy" and not self.database_retried:
            # MongoDB rolled the change back, so nothing was saved and the caller can simply try again.
            self.database_retried = True
            result = replace(result, intent="database_retry",
                             reply="Sorry, that didn't go through, and nothing was changed. Could you say it once more?")
        # Nobody says "2026", "IST" or "09:00" on the telephone.
        result = replace(result, reply=re.sub(r"\b0(\d:\d\d [AP]M)", r"\1", re.sub(
            r"(?<=[a-z]) 20\d\d(?= at )| IST\b", "", result.reply)))
        self.last_turn = result
        self.engine.last_reply = result.reply
        if (self.recorder and self.recorder.needs_notice and NOTICE not in result.reply
                and result.intent not in {"phone_handoff", "phone_emergency", "transfer_to_receptionist"}):
            # The caller talked over the notice, so say it again before anything is saved.
            result = replace(result, reply=f"{NOTICE} {result.reply}")
        await super()._speak(result, origin_at)


class PhoneMedia:
    def __init__(self, websocket: WebSocket, stream_id: str, recorder: CallRecorder | None = None):
        self.websocket, self.stream_id, self.recorder = websocket, stream_id, recorder
        self.live: LiveCall | None = None
        self.playback: int | None = None
        self.booking_playback: int | None = None
        self.booking_acknowledged = False
        self.goodbye_playback: int | None = None
        self.checkpoint: str | None = None
        self.stop_reason: str | None = None
        self.done = asyncio.Event()
        self.lock = asyncio.Lock()
        self.last_chunk: int | None = None
        self.remainder = b""

    async def send(self, event: str, **data) -> None:
        if event != "playAudio":
            data["streamId"] = self.stream_id
        await self.websocket.send_json({"event": event, **data})

    async def emit(self, message: dict) -> None:
        event = message["event"]
        async with self.lock:
            if event == "speak":
                self.playback, self.checkpoint = message["id"], None
                if self.recorder:
                    self.recorder.speak(message["id"], message.get("text", ""))
                if self.live and (change := message.get("result")):
                    self.live.appointment = {"operation": change["operation"]} | {
                        key: change["appointment"][key] for key in ("id", "doctor_id", "doctor", "starts_at")}
                if (message.get("result") or {}).get("operation") == "book":
                    self.booking_playback = self.playback
                    self.booking_acknowledged = False
                if message["intent"] == "phone_goodbye":
                    self.goodbye_playback = self.playback
                if message["intent"] in {"phone_handoff", "phone_emergency", "transfer_to_receptionist"}:
                    self.stop_reason = "handoff"
                elif message["intent"] in {"provider_recovery", "mira_database_unavailable", "database_busy"}:
                    self.stop_reason = "provider_unavailable"
            elif event == "audio" and message["id"] == self.playback and not self.stop_reason:
                pcm = base64.b64decode(message["pcm"], validate=True)
                audio = pcm_to_ulaw(pcm)
                await self.send("playAudio", media={"contentType": "audio/x-mulaw", "sampleRate": 8000,
                                                    "payload": base64.b64encode(audio).decode("ascii")})
                if self.recorder:
                    self.recorder.mira_audio(self.playback, pcm)
            elif event == "audio_end" and message["id"] == self.playback and not self.stop_reason:
                self.checkpoint = f"mira-{self.playback}"
                await self.send("checkpoint", name=self.checkpoint)
            elif event == "clear":
                if message["playback_id"] == self.playback:
                    self.playback, self.checkpoint = None, None
                    if self.recorder:
                        self.recorder.interrupted(message["playback_id"])
                    await self.send("clearAudio")
                    if message["playback_id"] == self.booking_playback:
                        self.stop_reason = "booking_interrupted"
                    if message["playback_id"] == self.goodbye_playback:
                        self.goodbye_playback = None
            elif event == "status" and message.get("utterance_id") and self.recorder:
                self.recorder.caller_started()
            elif event == "interim" and self.recorder:
                self.recorder.hearing(message["text"])
            elif event == "turn_trace":
                # Stages and timings only. The words stay in the private call files.
                logger.warning("Mira turn %s: words=%s model=%s intent=%s audio_note=%s reply_ms=%s model_ms=%s",
                               message["turn"], bool(message["heard"]), bool(message["sent_to_model"]), message["intent"],
                               message["audio_note"], message["speech_end_to_reply_ms"], message["model_ms"])
                if self.recorder:
                    self.recorder.trace_stage(message)
            elif event == "recognition_diagnostic" and message["decision"] == "rejected" and message["phase"] == "final":
                logger.warning("Mira speech result dropped: %s", message["reason"])
                if self.recorder:
                    self.recorder.trace_stage({key: message[key] for key in ("event", "reason", "text")})
            elif event == "status" and message["status"] == "stt_reconnecting":
                logger.warning("Mira speech recognition dropped and is reconnecting.")
            elif event == "final" and self.recorder:
                self.recorder.caller(message["text"], message["uncertain"])
            elif event == "status" and message["status"] in {
                "stt_unavailable", "tts_unavailable", "playback_timeout", "playback_failed",
            }:
                self.stop_reason = "provider_unavailable"
                if self.recorder:
                    self.recorder.errors.append(message["status"])
            if self.stop_reason:
                self.done.set()

    async def receive(self, voice: MiraVoiceSession, message: dict) -> bool:
        if message.get("streamId") != self.stream_id:
            return True
        event = message.get("event")
        if event == "stop":
            return False
        if event == "playedStream":
            async with self.lock:
                if not self.checkpoint or message.get("name") != self.checkpoint:
                    return True
                identifier, self.checkpoint = self.playback, None
                if self.recorder:
                    self.recorder.played(identifier)
            for marker in ("playback_started", "playback_voiced", "playback_finished"):
                await voice.event(VoiceEvent(event=marker, playback_id=identifier, audio_kind="live_pcm"))
            if identifier == self.booking_playback and voice.completed_playback_id == identifier:
                self.booking_acknowledged = True
                self.booking_playback = None
            if identifier == self.goodbye_playback and voice.completed_playback_id == identifier:
                self.stop_reason = "goodbye"
                self.done.set()
        elif event == "media":
            media = message.get("media")
            if not isinstance(media, dict) or media.get("track", "inbound") != "inbound":
                return True
            chunk = media.get("chunk")
            if not isinstance(chunk, (str, int)) or not str(chunk).isdecimal() or len(str(chunk)) > 12:
                raise ValueError("Missing media chunk number")
            index = int(chunk)
            if self.last_chunk is not None:
                if index <= self.last_chunk:
                    return True
                if index > self.last_chunk + MAX_LOST_CHUNKS:
                    raise ValueError("Media chunk gap")
                if index != self.last_chunk + 1 and voice.input:
                    voice.input.block_confirmation = True  # A lost packet could hide a word such as "don't".
            self.last_chunk = index
            payload = base64.b64decode(media.get("payload", ""), validate=True)
            if not payload or len(payload) > 3200:
                raise ValueError("Invalid media size")
            if self.recorder:
                self.recorder.caller_audio(ulaw_to_pcm(payload))
            data = self.remainder + payload
            length = len(data) // FRAME_BYTES * FRAME_BYTES
            self.remainder = data[length:]
            for offset in range(0, length, FRAME_BYTES):
                await voice.audio(data[offset:offset + FRAME_BYTES])
        return True


async def _read_event(websocket: WebSocket) -> dict:
    raw = await websocket.receive_text()
    if len(raw) > 8192:
        raise ValueError("Oversized stream event")
    message = json.loads(raw)
    if not isinstance(message, dict):
        raise ValueError("Invalid stream event")
    return message


def _stream_start(message: dict) -> tuple[str, str]:
    start = message.get("start")
    if message.get("event") != "start" or not isinstance(start, dict):
        raise ValueError("Missing stream start")
    stream, uuid = start.get("streamId"), start.get("callId")
    codec = start.get("mediaFormat")
    if (not isinstance(stream, str) or not PROVIDER_ID.fullmatch(stream)
            or not isinstance(uuid, str) or not PROVIDER_ID.fullmatch(uuid) or not isinstance(codec, dict)
            or codec.get("encoding") != "audio/x-mulaw" or str(codec.get("sampleRate")) != "8000"):
        raise ValueError("Invalid stream start")
    return stream, uuid


async def _listen(websocket: WebSocket, media: PhoneMedia, voice: MiraVoiceSession) -> None:
    while await media.receive(voice, await _read_event(websocket)):
        if media.done.is_set():
            break


@router.websocket(MEDIA + "/{identifier}")
async def media(websocket: WebSocket, identifier: str, settings: Settings = Depends(get_settings)) -> None:
    try:
        repo = _store(websocket, settings)
    except HTTPException:
        await websocket.close(1008)
        return
    if not SESSION_ID.fullmatch(identifier) or not signature_valid(
        websocket, settings, "GET", MEDIA + "/" + identifier, public_origin=_wss(settings),
    ):
        await websocket.close(1008)
        return
    await websocket.accept()
    call = session = adapter = live = engine = call_repo = None
    recorder = CallRecorder() if settings.mira_recording_enabled else None
    reason = None
    try:
        async with asyncio.timeout(8):
            stream_id, call_uuid = _stream_start(await _read_event(websocket))
            call = await run_in_threadpool(repo.claim, identifier, call_uuid)
        if call is None:
            return
        async with AsyncExitStack() as resources:
            adapter = PhoneMedia(websocket, stream_id, recorder)
            usage = ProviderUsage()
            call_repo = CallRepository(repo)
            engine = PhoneGemini(call_repo, call)
            engine.hospital = settings.mira_hospital_name
            engine.ends_at = time.monotonic() + settings.mira_inbound_seconds
            await run_in_threadpool(engine.recognise)
            if recorder:
                live = adapter.live = LiveCall(call, recorder, lambda: engine.name or engine.known)
                websocket.app.state.mira_live_call = live
            client = await resources.enter_async_context(gemini_client(settings))
            engine.generate = LiveGemini(settings, usage, client.models, requests=PHONE_GEMINI_REQUESTS)
            flux = await resources.enter_async_context(FluxSpeech(settings))
            directory = await run_in_threadpool(call_repo.directory)
            terms = [row["name"].removeprefix("Dr ") for row in directory] + sorted({row["department"] for row in directory})
            terms += HEALTH_TERMS

            def pre_turn(text: str, trusted: bool) -> MiraTurn | None:
                if recorder and not recorder.refused and refuses_recording(text):
                    recorder.refuse()
                    return engine.recording_stopped(text, trusted)
                return engine.identity_turn(text, trusted)

            session = PhoneVoice(engine, adapter.emit, stt=NovaStream(settings, terms, usage, seconds=settings.mira_inbound_seconds + 10),
                                 tts=LiveSpeech(flux, settings.mira_voice, usage), pre_turn=pre_turn)
            session.recorder = recorder
            try:
                async with asyncio.timeout(settings.mira_inbound_seconds):
                    await session.start(engine.opening(recorded=bool(recorder)))
                    listener = asyncio.create_task(_listen(websocket, adapter, session))
                    stopping = asyncio.create_task(adapter.done.wait())
                    tasks = {listener, stopping}
                    try:
                        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        if listener.done():
                            listener.result()
                    finally:
                        for task in tasks:
                            task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                reason = adapter.stop_reason
            finally:
                await session.stop()
    except TimeoutError:
        reason = "session_limit"
    except WebSocketDisconnect:
        # Only a continuation or hangup callback can identify what happened to the caller leg.
        pass
    except (ValueError, TypeError, OSError, RuntimeError, MiraError, MiraProviderError, DeepgramSpeechError,
            binascii.Error):
        reason = "provider_unavailable"
    finally:
        ended = time.monotonic_ns()
        if live:
            live.ended_at = repo.clock()
        if call_repo:
            await run_in_threadpool(call_repo.flush, identifier)
        if call and engine and engine.contact:
            with suppress(MiraError):
                await run_in_threadpool(repo.save_contact, identifier, call["provider_call_uuid"], engine.contact)
        if call:
            with suppress(MiraError):
                if adapter and adapter.booking_acknowledged:
                    await run_in_threadpool(repo.booking_announced, identifier, call["provider_call_uuid"])
                if reason in {"provider_unavailable", "session_limit"}:
                    await run_in_threadpool(repo.mark_handoff, call["owner"], identifier, reason)
                elif reason != "handoff":
                    await run_in_threadpool(repo.end_media, identifier, call["provider_call_uuid"])
        with suppress(RuntimeError, WebSocketDisconnect):
            await websocket.close()
        if call and recorder:
            if reason in {"provider_unavailable", "session_limit"}:
                recorder.errors.append(reason)
            await run_in_threadpool(_save_files, repo, call["provider_call_uuid"],
                                    lambda record: save_call(settings, record, recorder, ended))
