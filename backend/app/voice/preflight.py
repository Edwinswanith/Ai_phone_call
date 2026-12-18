"""Run short synthetic provider tests after the operator authenticates."""

import asyncio
import json
import re
from urllib.parse import urlencode

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus

from app.config import TELEPHONY_SAMPLE_RATE, Settings
from app.telephony.base import ConnectionCheck, VerificationState
from app.voice.deepgram_speech import DeepgramSpeechError, FluxSpeech
from app.voice.extraction import GEMINI_API
from app.voice.recognition import Recognition


def failure(detail: str, *, status: int | None = None, unreachable: bool = False) -> ConnectionCheck:
    if status in (401, 403):
        state = VerificationState.AUTH_FAILED
    elif unreachable:
        state = VerificationState.UNREACHABLE
    else:
        state = VerificationState.ERROR
    return ConnectionCheck(state, detail)


async def verify_deepgram(settings: Settings, *, interview: bool = False) -> tuple[ConnectionCheck, ConnectionCheck]:
    if not settings.deepgram_api_key:
        return (failure("Deepgram STT needs a key and synthetic test audio."),
                failure("Configure the Deepgram key."))
    if not interview and not settings.deepgram_tts_models_configured():
        return (failure("Deepgram STT needs a key and synthetic test audio."),
                failure("Configure the Deepgram key and both Flux voices."))

    english_model = settings.sana_tts_english_model if interview else settings.deepgram_tts_english_model
    async with FluxSpeech(settings) as flux:
        probe_inputs = [(english_model, "Hello, this is a voice test.")]
        if not interview:
            probe_inputs.append((settings.deepgram_tts_tamil_model, "வணக்கம். இது ஒரு குரல் சோதனை."))

        async def probe(model: str, text: str) -> bytes | DeepgramSpeechError:
            try:
                audio = b"".join([packet async for packet in flux.stream(model, text)])
                if len(audio) < TELEPHONY_SAMPLE_RATE // 2 or not any(audio):
                    return DeepgramSpeechError("The test returned no usable PCM audio.")
                return audio
            except DeepgramSpeechError as exc:
                return exc

        english, *additional = await asyncio.gather(*(probe(model, text) for model, text in probe_inputs))
        tamil = additional[0] if additional else None

    if isinstance(english, DeepgramSpeechError):
        tts = failure(f"English Flux voice ({english_model}). {english}",
                      status=english.http_status, unreachable=english.unreachable)
    elif isinstance(tamil, DeepgramSpeechError):
        tts = failure(f"Tamil Flux voice. {tamil}", status=tamil.http_status, unreachable=tamil.unreachable)
    elif interview:
        tts = ConnectionCheck(VerificationState.VERIFIED, f"{english_model} generated 8 kHz PCM on Deepgram India.")
    else:
        tts = ConnectionCheck(VerificationState.VERIFIED, "English and Tamil voices generated 8 kHz PCM on Deepgram India.")

    profile = "indian_english" if interview else settings.stt_default_profile
    if profile == "indian_english":
        test_audio = english
    elif profile == "tamil":
        test_audio = tamil
    else:
        test_audio = english if isinstance(english, bytes) else tamil
    if not isinstance(test_audio, bytes) or not settings.deepgram_stt_configured():
        return failure("Deepgram STT needs Nova-3 on the India endpoint and synthetic test audio."), tts
    recognition = Recognition(profile, "none" if interview else settings.stt_default_vocabulary)
    return await verify_transcription(settings, test_audio, recognition), tts


async def verify_transcription(settings: Settings, audio: bytes, recognition: Recognition) -> ConnectionCheck:
    assert settings.deepgram_api_key
    options = recognition.provider_options(settings)
    query = urlencode({key: str(value).lower() if isinstance(value, bool) else value for key, value in options.items()}
                      | {"encoding": "linear16", "sample_rate": TELEPHONY_SAMPLE_RATE,
                         "channels": 1, "mip_opt_out": "true"}, doseq=True)
    try:
        async with asyncio.timeout(settings.provider_timeout_seconds):
            async with connect(f"{settings.deepgram_ws_url}?{query}", close_timeout=1,
                               additional_headers={"Authorization": f"Token {settings.deepgram_api_key.get_secret_value()}"}) as ws:
                for start in range(0, len(audio), 3200):
                    await ws.send(audio[start:start + 3200])
                await ws.send('{"type":"CloseStream"}')
                async for packet in ws:
                    message = json.loads(packet)
                    if message.get("type") == "Results" and any(
                        result.get("transcript", "").strip() for result in message["channel"]["alternatives"]
                    ):
                        return ConnectionCheck(VerificationState.VERIFIED, "Nova-3 transcribed synthetic audio on Deepgram India.")
    except InvalidStatus as exc:
        status = exc.response.status_code
        return failure(f"Deepgram rejected the STT connection (HTTP {status}).", status=status)
    except ConnectionClosed as exc:
        code = exc.rcvd.code if exc.rcvd else 1006
        return failure(f"Deepgram STT closed before transcription completed (WebSocket {code}).", unreachable=True)
    except (OSError, TimeoutError, InvalidHandshake):
        return failure("Could not complete the Deepgram STT connection.", unreachable=True)
    except (ValueError, TypeError, KeyError, AttributeError):
        return failure("Deepgram returned invalid transcription data.")
    return failure("Deepgram returned no transcript for the synthetic audio.")


async def verify_gemini(settings: Settings, transport: httpx.AsyncBaseTransport | None) -> ConnectionCheck:
    if not settings.gemini_api_key or not settings.gemini_model:
        return failure("Configure the Gemini API key and model.")
    try:
        generation = {"temperature": settings.gemini_temperature, "maxOutputTokens": settings.gemini_max_output_tokens}
        thinking, _ = settings.gemini_thinking()
        if thinking:
            generation["thinkingConfig"] = {"thinkingLevel": thinking.upper()}
        async with httpx.AsyncClient(transport=transport, timeout=settings.provider_timeout_seconds) as client:
            response = await client.post(
                f"{GEMINI_API}/{settings.gemini_model}:generateContent",
                headers={"x-goog-api-key": settings.gemini_api_key.get_secret_value()},
                json={"contents": [{"parts": [{"text": "Reply with exactly: ready."}]}],
                      "generationConfig": generation},
            )
        if not response.is_success:
            return failure(f"Gemini rejected generation (HTTP {response.status_code}).", status=response.status_code)
        payload = response.json()
        parts = payload["candidates"][0]["content"]["parts"]
        if any(part.get("text", "").strip() and not part.get("thought") for part in parts):
            version = payload.get("modelVersion")
            info = {"model_version": version} if isinstance(version, str) and re.fullmatch(r"[a-zA-Z0-9._-]{1,100}", version) else {}
            return ConnectionCheck(VerificationState.VERIFIED, "The configured Gemini model generated a test response.", info)
    except httpx.HTTPError:
        return failure("Could not complete the Gemini generation request.", unreachable=True)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return failure("Gemini returned invalid generation data.")
    return failure("Gemini returned no text for the synthetic prompt.")
