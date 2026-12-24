"""The localhost-only, cookie-authenticated Mira voice simulator."""

import asyncio
from contextlib import AsyncExitStack, suppress
from time import time

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.api.mira_simulation import is_local_simulator, owner
from app.api.operator_auth import operator_session_expiry
from app.config import DASHBOARD_ORIGINS, Settings, get_settings
from app.services.mira_appointments import MiraError
from app.services.mira_gemini import MiraGemini
from app.voice.deepgram_speech import FluxSpeech
from app.voice.mira_providers import (
    LIVE_SECONDS, LiveGemini, LiveSpeech, NovaStream, ProviderSelection, ProviderUsage, gemini_client, readiness,
)
from app.voice.mira_voice import MiraVoiceSession, VoiceEvent

router = APIRouter()


@router.websocket("/api/mira/simulation/voice")
async def voice(websocket: WebSocket, settings: Settings = Depends(get_settings)):
    if not is_local_simulator(websocket, settings) or websocket.headers.get("origin") not in DASHBOARD_ORIGINS:
        await websocket.close(1008)
        return
    expires = operator_session_expiry(websocket, settings)
    if not expires:
        await websocket.close(1008)
        return
    await websocket.accept()
    try:
        selection = ProviderSelection.model_validate(dict(websocket.query_params))
    except ValidationError:
        await websocket.send_json({"event": "status", "status": "invalid_provider_selection"})
        await websocket.close(1008)
        return
    configured = readiness(settings)
    if selection.live and (
        not selection.activate or not configured["enabled"]
        or any(getattr(selection, item) == "live" and not configured[item] for item in ("stt", "gemini", "tts"))
    ):
        await websocket.send_json({"event": "status", "status": "provider_activation_required"})
        await websocket.close(1008)
        return
    repo = websocket.app.state.mira_repository
    actor = owner(websocket)
    session_id = repo.start(actor, mode="voice")
    engine = MiraGemini(repo, actor, session_id)
    usage = ProviderUsage()
    session = None
    resources = AsyncExitStack()
    try:
        stt = None
        if selection.stt == "live":
            terms = [row["name"].removeprefix("Dr ") for row in repo.directory()]
            stt = NovaStream(settings, terms, usage)
        if selection.gemini == "live":
            client = await resources.enter_async_context(gemini_client(settings))
            engine.generate = LiveGemini(settings, usage, client.models)
        tts = None
        if selection.tts == "live":
            flux = await resources.enter_async_context(FluxSpeech(settings))
            tts = LiveSpeech(flux, selection.voice, usage)
        session = MiraVoiceSession(
            engine, websocket.send_json, stt=stt, tts=tts,
            provider_status={"stt": selection.stt, "gemini": selection.gemini, "tts": selection.tts,
                             "voice": selection.voice if tts else None, "language": "en-IN",
                             "recognition_target": "nova-3", "audio_format": "8 kHz mono mu-law"},
            usage=lambda: usage.public(settings.gemini_model),
        )
        async with asyncio.timeout(min(LIVE_SECONDS if selection.live else 1200, max(0, expires - time()))):
            await session.start()
            while True:
                packet = await websocket.receive()
                if packet["type"] == "websocket.disconnect":
                    break
                data = packet.get("bytes")
                if data is not None:
                    await session.audio(data)
                    continue
                raw = packet.get("text") or ""
                try:
                    if len(raw) > 4096:
                        raise ValueError
                    event = VoiceEvent.model_validate_json(raw)
                except (ValidationError, ValueError):
                    await websocket.send_json({"event": "status", "status": "invalid_event"})
                    continue
                if event.event == "end":
                    break
                if not operator_session_expiry(websocket, settings):
                    break
                await session.event(event)
    except TimeoutError:
        with suppress(WebSocketDisconnect, RuntimeError):
            await websocket.send_json({"event": "status", "status": "session_limit",
                                       "usage": usage.public(settings.gemini_model)})
    except WebSocketDisconnect:
        pass
    finally:
        try:
            if session:
                await session.stop()
        finally:
            try:
                await resources.aclose()
            finally:
                with suppress(MiraError):
                    repo.close(actor, session_id)
                with suppress(WebSocketDisconnect, RuntimeError):
                    await websocket.close()
