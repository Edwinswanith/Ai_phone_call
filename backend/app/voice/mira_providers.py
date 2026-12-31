"""Live Mira provider adapters and limits. The local route owns activation."""

import asyncio
import json
import logging
import math
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, suppress
from dataclasses import dataclass, replace
from datetime import datetime
from time import perf_counter
from typing import Literal
from urllib.parse import urlencode

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ConfigDict
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidHandshake, WebSocketException
from websockets.protocol import State

from app.config import DEEPGRAM_INDIA_WS, TELEPHONY_SAMPLE_RATE, Settings
from app.services.mira_dataset import KOLKATA
from app.voice.deepgram_speech import FluxSpeech, render_speech

logger = logging.getLogger(__name__)
VOICES = {"flux-meena-en": "Meena", "flux-priya-en": "Priya"}
LIVE_SECONDS = 180
GEMINI_REQUESTS = 20
TTS_CHARACTERS = 6000
FLASH_RATES = {"gemini-3-flash-preview": (.50, 3), "gemini-3.5-flash-lite": (.30, 2.50),
               "gemini-2.5-flash": (.30, 2.50)}
# US dollars for a million text tokens and audio tokens: in 2026, and from 1 January 2027.
SPEECH_RATES = {"gemini-3.1-flash-tts-preview": ((1, 20), (1, 20)), "gemini-3.8-flash-tts": ((.50, 9), (1, 18)),
                "gemini-3.8-flash-lite-tts": ((.50, 6), (1, 12))}


def speech_rates(model: str, year: int | None = None) -> tuple[float, float]:
    return SPEECH_RATES[model][(year or datetime.now(KOLKATA).year) > 2026]



class ProviderSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stt: Literal["mock", "live"] = "mock"
    gemini: Literal["mock", "live"] = "mock"
    tts: Literal["mock", "live"] = "mock"
    voice: Literal["flux-meena-en", "flux-priya-en"] = "flux-meena-en"
    activate: bool = False

    @property
    def live(self) -> bool:
        return "live" in (self.stt, self.gemini, self.tts)


class MiraProviderError(RuntimeError):
    pass


def readiness(settings: Settings) -> dict:
    regional = settings.deepgram_ws_url == f"{DEEPGRAM_INDIA_WS}/v1/listen"
    flash = bool(re.fullmatch(r"gemini-[a-z0-9.-]*flash[a-z0-9.-]*", settings.gemini_model))
    return {"enabled": settings.mira_live_providers_enabled,
            "stt": bool(settings.deepgram_api_key and regional),
            "gemini": bool(settings.gemini_api_key and flash), "tts": bool(settings.deepgram_api_key),
            "gemini_model": settings.gemini_model if flash else None, "voices": VOICES,
            "limits": {"seconds": LIVE_SECONDS, "requests": GEMINI_REQUESTS, "characters": TTS_CHARACTERS}}


@dataclass
class ProviderUsage:
    stt_bytes: int = 0
    gemini_requests: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    tts_characters: int = 0
    unmetered_requests: int = 0
    gemini_tts_characters: int = 0  # Part of tts_characters. Google charges for tokens, not for these.
    speech_prompt_tokens: int = 0
    speech_audio_tokens: int = 0
    speech_model: str = "gemini-3.1-flash-tts-preview"

    def public(self, model: str) -> dict:
        seconds = self.stt_bytes / 8000
        rates = FLASH_RATES.get(model)
        if model in {"gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.8-flash"}:
            rates = (.75, 3.75) if datetime.now(KOLKATA).year <= 2026 else (1.50, 7.50)
        partial = bool(self.unmetered_requests or (self.gemini_requests and not rates))
        llm = (self.prompt_tokens * rates[0] + self.output_tokens * rates[1]) / 1_000_000 if rates else 0
        text_rate, audio_rate = speech_rates(self.speech_model)
        speech = (self.speech_prompt_tokens * text_rate + self.speech_audio_tokens * audio_rate) / 1_000_000
        speech += (self.tts_characters - self.gemini_tts_characters) * .045 / 1000
        return {"audio_seconds": round(seconds, 2), "gemini_requests": self.gemini_requests,
                "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
                "tts_characters": self.tts_characters, "estimate_partial": partial,
                "estimated_usd": round(seconds * .29 / 3600 + llm + speech, 6)}


@dataclass(frozen=True)
class RecognitionWord:
    text: str
    confidence: float
    start: float | None = None
    end: float | None = None


@dataclass(frozen=True)
class RecognitionResult:
    start: float
    end: float
    text: str
    confidence: float
    final: bool
    settled: bool
    words_end: float | None = None
    words: tuple[RecognitionWord, ...] = ()
    window_start: float | None = None
    stream_generation: int | None = None
    raw_offsets: tuple[float, float, float, float] | None = None


def recognition_result(packet: str) -> RecognitionResult | None:
    try:
        event = json.loads(packet)
        if event["type"] == "Error":
            raise MiraProviderError("Deepgram recognition reported an error.")
        if event["type"] != "Results":
            return None
        start, duration = float(event["start"]), float(event["duration"])
        if not (math.isfinite(start) and math.isfinite(duration) and start >= 0 and duration >= 0):
            return None
        alternative = (event["channel"]["alternatives"] or [{}])[0]
        words = alternative.get("words") or []
        if any(not (math.isfinite(float(word["start"])) and math.isfinite(float(word["end"]))
                    and 0 <= float(word["start"]) <= float(word["end"])) for word in words):
            return None
        confidences = [float(alternative.get("confidence", 0))]
        confidences.extend(float(word.get("confidence", 0)) for word in words)
        confidence = min(confidences) if all(0 <= value <= 1 for value in confidences) else 0
        word_details = tuple(RecognitionWord(str(word.get("punctuated_word") or word.get("word", ""))[:80],
                                             score if 0 <= score <= 1 else 0,
                                             float(word["start"]), float(word["end"]))
                             for word, score in zip(words[:100], confidences[1:101]))
        word_start = min((float(word["start"]) for word in words), default=start)
        word_end = max((float(word["end"]) for word in words), default=None)
        if not math.isfinite(word_start) or (word_end is not None and not math.isfinite(word_end)):
            return None
        final = event.get("is_final") is True
        return RecognitionResult(word_start, start + duration, str(alternative.get("transcript", ""))[:500],
                                 confidence if words else 0, final, final and (event.get("speech_final") is True
                                 or event.get("from_finalize") is True), word_end, word_details, start)
    except (ValueError, KeyError, IndexError, AttributeError, TypeError):
        return None


class NovaStream:
    """Nova /v1/listen on the existing India endpoint and browser mu-law format."""

    def __init__(self, settings: Settings, terms: list[str], usage: ProviderUsage, *, connector=connect,
                 seconds: int = LIVE_SECONDS):
        self.seconds = seconds
        query = {"model": "nova-3", "language": "en-IN", "encoding": "mulaw", "sample_rate": 8000,
                 "channels": 1, "interim_results": "true", "smart_format": "true",
                 "endpointing": settings.stt_endpointing_ms, "keyterm": terms[:50],
                 "mip_opt_out": "true", "redact_usage": "true"}
        self.url = f"{settings.deepgram_ws_url}?{urlencode(query, doseq=True)}"
        self.settings, self.usage, self.connector = settings, usage, connector
        self.socket = None
        self.tasks: list[asyncio.Task] = []
        self.last_audio = 0.0
        self.generation = 0
        self.written_bytes = 0

    async def start(self, receive: Callable[[RecognitionResult], Awaitable[None]],
                    failed: Callable[[], Awaitable[None]]) -> None:
        if self.tasks:  # Reopening after a dropped connection.
            await self.close()
            self.tasks = []
        try:
            self.socket = await self.connector(
                self.url, additional_headers={"Authorization": f"Token {self.settings.deepgram_api_key.get_secret_value()}"},
                open_timeout=self.settings.provider_timeout_seconds, close_timeout=.4, max_size=128_000, max_queue=8,
            )
        except (WebSocketException, OSError, TimeoutError) as exc:
            raise MiraProviderError("Could not open Deepgram recognition.") from exc
        self.last_audio = perf_counter()
        self.generation += 1
        self.written_bytes = 0
        generation = self.generation
        socket = self.socket

        async def read() -> None:
            try:
                async for packet in socket:
                    result = recognition_result(packet) if isinstance(packet, str) else None
                    if result:
                        await receive(replace(result, stream_generation=generation))
                await failed()
            except (WebSocketException, OSError, MiraProviderError):
                await failed()

        async def heartbeat() -> None:
            try:
                while True:
                    await asyncio.sleep(3)
                    if perf_counter() - self.last_audio >= 3:
                        await socket.send('{"type":"KeepAlive"}')
            except (WebSocketException, OSError):
                await failed()

        self.tasks = [asyncio.create_task(read()), asyncio.create_task(heartbeat())]

    async def send(self, packet: bytes) -> int:
        if self.usage.stt_bytes + len(packet) > self.seconds * 8000:
            raise MiraProviderError("The recognition usage limit was reached.")
        try:
            # Count submitted audio even if the connection fails before delivery is confirmed.
            self.usage.stt_bytes += len(packet)
            await self.socket.send(packet)
            self.written_bytes += len(packet)
            self.last_audio = perf_counter()
            return len(packet)
        except (WebSocketException, OSError) as exc:
            raise MiraProviderError("Deepgram recognition disconnected.") from exc

    async def finalize(self) -> None:
        with suppress(WebSocketException, OSError):
            await self.socket.send('{"type":"Finalize"}')

    async def close(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        if self.socket:
            with suppress(WebSocketException, OSError):
                await self.socket.close()


class LiveGemini:
    def __init__(self, settings: Settings, usage: ProviderUsage, models, *, requests: int = GEMINI_REQUESTS):
        self.settings, self.usage, self.models, self.requests = settings, usage, models, requests
        self.timings: dict[str, float] = {}

    async def __call__(self, contents, config) -> types.GenerateContentResponse:
        if self.usage.gemini_requests >= self.requests:
            raise MiraProviderError("The Gemini request limit was reached.")
        self.usage.gemini_requests += 1
        self.usage.unmetered_requests += 1
        self.timings = {}
        start = perf_counter()
        parts = []
        usage = blocked = finish = None
        try:
            date = datetime.now(KOLKATA).date().isoformat()
            config = config.model_copy(update=self._thinking(config) | {
                "max_output_tokens": 512,
                "system_instruction": f"{config.system_instruction} Today in India is {date}. "
                                      "Quote clinic time in IST. Resolve relative dates only when unambiguous.",
            })
            stream = await self.models.generate_content_stream(
                model=self.settings.gemini_model, contents=contents, config=config,
            )
            async with aclosing(stream):
                async for response in stream:
                    if response.usage_metadata:
                        usage = response.usage_metadata
                    blocked = response.prompt_feedback or blocked
                    for candidate in (response.candidates or [])[:1]:
                        if finish in {None, types.FinishReason.STOP}:  # A later chunk must not hide that something went wrong.
                            finish = candidate.finish_reason or finish
                        if candidate.content:
                            received = candidate.content.parts or []
                            if received:
                                self.timings.setdefault("gemini_first_part_ms", (perf_counter() - start) * 1000)
                                parts.extend(received)
        except (errors.APIError, OSError, TimeoutError) as exc:
            raise MiraProviderError("Gemini could not complete this turn.") from exc
        finally:
            if usage:
                self.usage.unmetered_requests -= 1
                self.usage.prompt_tokens += usage.prompt_token_count or 0
                self.usage.output_tokens += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
        if any(part.function_call for part in parts):
            self.timings["gemini_function_complete_ms"] = (perf_counter() - start) * 1000
        return types.GenerateContentResponse(candidates=[
            types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=finish),
        ], prompt_feedback=blocked)

    def _thinking(self, config) -> dict:
        """The operator's thinking level for this model. A model without a known level keeps what the request asks for."""
        level, source = self.settings.gemini_thinking()
        level = level or self.settings.gemini_thinking_level
        if config.thinking_config is None or not level:
            return {}
        return {"thinking_config": None if source == "provider_default" else types.ThinkingConfig(thinking_level=level.upper())}


def gemini_client(settings: Settings):
    return genai.Client(api_key=settings.gemini_api_key.get_secret_value(), http_options=types.HttpOptions(
        timeout=int(settings.provider_timeout_seconds * 1000),
        retry_options=types.HttpRetryOptions(attempts=1),
    )).aio


class MiraFlux(FluxSpeech):
    """The shared Flux client with Mira's own delivery settings. Without any, it is exactly the shared client."""

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self._delivery = {key: value for key, value, usual in (
            ("expressivity", settings.mira_voice_expressivity, 0), ("speed", settings.mira_voice_speed, 1.0)) if value != usual}

    async def stream(self, model: str, text: str) -> AsyncIterator[bytes]:
        socket = self._sockets.get(model)
        if self._delivery and (socket is None or socket.state != State.OPEN):
            params = urlencode({"model": model, "encoding": "linear16", "sample_rate": TELEPHONY_SAMPLE_RATE,
                                "mip_opt_out": "true", **self._delivery})
            try:
                self._sockets[model] = await connect(
                    f"{DEEPGRAM_INDIA_WS}/v2/speak?{params}", additional_headers=self._headers, open_timeout=self._timeout,
                    close_timeout=.35, max_size=262_144, max_queue=8)
            except (InvalidHandshake, OSError, TimeoutError) as error:
                # A patient must always hear Mira, so speak in the normal way for the rest of this call.
                logger.warning("Mira's delivery settings were not accepted: %s", type(error).__name__)
                self._delivery = {}
        async with aclosing(super().stream(model, text)) as audio:
            async for chunk in audio:
                yield chunk


class LiveSpeech:
    def __init__(self, speech: FluxSpeech, voice: str, usage: ProviderUsage):
        self.speech, self.voice, self.usage = speech, voice, usage

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        spoken = render_speech(text)
        if self.usage.tts_characters + len(spoken) > TTS_CHARACTERS:
            raise MiraProviderError("The synthesis character limit was reached.")
        self.usage.tts_characters += len(spoken)
        async with aclosing(self.speech.stream(self.voice, spoken)) as stream:
            async for chunk in stream:
                yield chunk
