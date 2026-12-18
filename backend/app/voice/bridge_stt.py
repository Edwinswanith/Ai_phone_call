"""Run another live transcription provider behind the interview pipeline's Deepgram interface.

The opening questions, interruption handling and transcripts all read Deepgram-shaped results with word
timings. A bridge turns each provider's text events into that shape, timed against the audio actually sent,
so the rest of the pipeline is unchanged whichever provider is chosen.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from array import array
from collections.abc import Awaitable, Callable
from contextlib import suppress
from sys import byteorder
from typing import Protocol
from urllib.parse import urlencode

from deepgram.listen.v1.types import ListenV1Results
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from app.config import TELEPHONY_SAMPLE_RATE, Settings
from app.voice.audio_quality import ACTIVE_RMS_THRESHOLD
from app.voice.interview import SUSTAINED_VOICE_PACKETS, spoken_candidate_name
from app.voice.pipeline import ConversationDeepgramSTT
from app.voice.session import Conversation
from app.voice.web_call_options import ELEVENLABS_STT_PREFIX, GEMINI_STT_PREFIX

logger = logging.getLogger(__name__)
TextHandler = Callable[[str, bool], Awaitable[None]]
BYTES_PER_SECOND = 2 * TELEPHONY_SAMPLE_RATE
CONNECT_TIMEOUT_SECONDS = 8
# Without an explicit end from the provider, treat text that stops changing as finished.
IDLE_FINAL_SECONDS = 1.2
DUPLICATE_FINAL_SECONDS = 3.0
ONSET_EXPIRY_SECONDS = 2.0
RESULT_METADATA = {"request_id": "bridge", "model_uuid": "bridge",
                   "model_info": {"name": "bridge", "version": "1", "arch": "bridge"}}


class LiveTranscriber(Protocol):
    name: str

    async def open(self, on_text: TextHandler, on_failure: Callable[[str], None]) -> None: ...
    async def send(self, pcm: bytes) -> None: ...
    async def commit(self) -> None: ...
    async def close(self) -> None: ...


class ElevenLabsTranscriber:
    """ElevenLabs realtime speech to text. Its own voice detection commits each utterance."""

    def __init__(self, api_key: str, model: str, keyterms: tuple[str, ...] = ()):
        self.name = f"ElevenLabs {model}"
        self._api_key, self._model, self._keyterms = api_key, model, keyterms
        self._socket = None
        self._reader: asyncio.Task | None = None

    async def open(self, on_text: TextHandler, on_failure: Callable[[str], None]) -> None:
        query = [("model_id", self._model), ("language_code", "en"), ("audio_format", f"pcm_{TELEPHONY_SAMPLE_RATE}"),
                 ("commit_strategy", "vad"), ("vad_silence_threshold_secs", "0.4"),
                 *(("keyterms", term) for term in self._keyterms)]
        async with asyncio.timeout(CONNECT_TIMEOUT_SECONDS):
            self._socket = await connect(f"wss://api.elevenlabs.io/v1/speech-to-text/realtime?{urlencode(query)}",
                                         additional_headers={"xi-api-key": self._api_key})
        self._reader = asyncio.create_task(self._read(on_text, on_failure))

    async def _read(self, on_text: TextHandler, on_failure: Callable[[str], None]) -> None:
        try:
            async for raw in self._socket:
                message = json.loads(raw)
                kind = message.get("message_type", "")
                text = (message.get("text") or "").strip()
                if kind == "partial_transcript" and text:
                    await on_text(text, False)
                elif kind == "committed_transcript" and text:
                    await on_text(text, True)
                elif "error" in kind:
                    on_failure(f"{self.name} reported {kind}.")
                    return
        except (WebSocketException, OSError, ValueError) as exc:
            on_failure(f"{self.name} stopped ({type(exc).__name__}).")

    async def send(self, pcm: bytes) -> None:
        await self._socket.send(json.dumps({
            "message_type": "input_audio_chunk", "audio_base_64": base64.b64encode(pcm).decode("ascii"),
            "commit": False, "sample_rate": TELEPHONY_SAMPLE_RATE}))

    async def commit(self) -> None:
        await self._socket.send(json.dumps({
            "message_type": "input_audio_chunk", "audio_base_64": "", "commit": True,
            "sample_rate": TELEPHONY_SAMPLE_RATE}))

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._reader
        if self._socket:
            with suppress(WebSocketException, OSError):
                await self._socket.close()


class GeminiTranscriber:
    """Gemini Live in transcription-only mode. Text arrives once the speaker pauses."""

    def __init__(self, api_key: str, model: str):
        self.name = f"Gemini {model}"
        self._api_key, self._model = api_key, model
        self._session = None
        self._runner: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._failure: str | None = None
        self._heard = ""

    def flush(self) -> None:
        """The bridge finalized the text so far. Later words start a new utterance."""
        self._heard = ""

    async def open(self, on_text: TextHandler, on_failure: Callable[[str], None]) -> None:
        self._runner = asyncio.create_task(self._run(on_text, on_failure))
        async with asyncio.timeout(CONNECT_TIMEOUT_SECONDS):
            await self._ready.wait()
        if self._failure:
            raise ConnectionError(self._failure)

    async def _run(self, on_text: TextHandler, on_failure: Callable[[str], None]) -> None:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self._api_key, http_options={"api_version": "v1beta"})
        config = types.LiveConnectConfig(response_modalities=["TEXT"],
                                         input_audio_transcription=types.AudioTranscriptionConfig())
        try:
            async with client.aio.live.connect(model=self._model, config=config) as session:
                self._session = session
                self._ready.set()
                while True:
                    async for message in session.receive():
                        content = message.server_content
                        transcript = content.input_transcription if content else None
                        if transcript and transcript.text:
                            self._heard += transcript.text
                            await on_text(self._heard.strip(), False)
                        finished = (transcript and transcript.finished) or (content and content.turn_complete)
                        if finished and self._heard.strip():
                            heard, self._heard = self._heard.strip(), ""
                            await on_text(heard, True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # The SDK raises its own and transport errors. Either way the provider is gone.
            self._failure = f"{self.name} stopped ({type(exc).__name__})."
            self._ready.set()
            on_failure(self._failure)
        finally:
            self._session = None

    async def send(self, pcm: bytes) -> None:
        from google.genai import types

        if self._session:
            await self._session.send_realtime_input(
                audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={TELEPHONY_SAMPLE_RATE}"))

    async def commit(self) -> None:
        """Gemini decides the end of speech itself."""

    async def close(self) -> None:
        if self._runner:
            self._runner.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._runner


class BridgeConnection:
    """Stands in for the Deepgram socket: forwards audio and keeps the audio clock the timings are based on."""

    def __init__(self, transcriber: LiveTranscriber):
        self.transcriber = transcriber
        self.audio_seconds = 0.0
        self.voice_started_at: float | None = None
        self.last_voice_at = 0.0
        self._audible_run = 0

    async def send_media(self, audio: bytes) -> None:
        samples = array("h", audio)
        if byteorder != "little":
            samples.byteswap()
        audible = bool(samples) and sum(sample * sample for sample in samples) >= ACTIVE_RMS_THRESHOLD ** 2 * len(samples)
        self._audible_run = self._audible_run + 1 if audible else 0
        duration = len(audio) / BYTES_PER_SECOND
        if self._audible_run >= SUSTAINED_VOICE_PACKETS:
            if self.voice_started_at is None:
                self.voice_started_at = max(0.0, self.audio_seconds - duration * (SUSTAINED_VOICE_PACKETS - 1))
            self.last_voice_at = self.audio_seconds + duration
        elif self.voice_started_at is not None and self.audio_seconds - self.last_voice_at > ONSET_EXPIRY_SECONDS:
            self.voice_started_at = None  # Noise that never became words.
        self.audio_seconds += duration
        await self.transcriber.send(audio)

    async def send_finalize(self, _message: object) -> None:
        await self.transcriber.commit()

    async def send_close_stream(self, _message: object) -> None:
        await self.transcriber.close()

    async def send_keep_alive(self, _message: object) -> None:
        """The audio stream keeps these connections open."""


class BridgeSTT(ConversationDeepgramSTT):
    """The interview's speech-to-text service, fed by another provider's live transcripts."""

    def __init__(self, call: Conversation, transcriber: LiveTranscriber, **kwargs):
        super().__init__(call, **kwargs)
        self._transcriber = transcriber
        self._bridge: BridgeConnection | None = None
        self._segment_start: float | None = None
        self._last_end = 0.0
        self._idle_final: asyncio.Task | None = None
        self._pending_text = ""
        self._last_final = ("", -DUPLICATE_FINAL_SECONDS)

    async def _connect(self) -> None:
        bridge = BridgeConnection(self._transcriber)
        try:
            await self._transcriber.open(self._on_text, self._on_failure)
        except (TimeoutError, OSError, WebSocketException, ConnectionError) as exc:
            self._on_failure(f"Could not connect to {self._transcriber.name} ({type(exc).__name__}).")
            return
        self._bridge = bridge
        self._connection = bridge

    async def _disconnect(self) -> None:
        self._connection = None
        if self._idle_final:
            self._idle_final.cancel()
        await self._transcriber.close()

    def _on_failure(self, detail: str) -> None:
        logger.warning("Web call speech-to-text bridge failed: %s", detail)
        self._call.count("stt_bridge_failures")
        self._call.error_component = "Speech to text"
        self._call.end("stt_provider_failure", detail)

    def _result(self, text: str, final: bool) -> ListenV1Results:
        bridge = self._bridge
        assert bridge is not None
        end = max(bridge.audio_seconds, self._last_end + .05)
        if self._segment_start is None:
            onset = bridge.voice_started_at if bridge.voice_started_at is not None else end - 1.0
            self._segment_start = min(max(onset, self._last_end), end - .05)
        start = self._segment_start
        words = text.split()
        step = (end - start) / max(1, len(words))
        timed = [{"word": word.strip(".,!?").lower() or word, "punctuated_word": word, "confidence": 1.0,
                  "start": round(start + index * step, 3), "end": round(start + (index + 1) * step, 3)}
                 for index, word in enumerate(words)]
        return ListenV1Results.model_validate({
            "type": "Results", "channel_index": [0, 1], "start": round(start, 3), "duration": round(end - start, 3),
            "is_final": final, "speech_final": final, "from_finalize": False, "metadata": RESULT_METADATA,
            "channel": {"alternatives": [{"transcript": text, "confidence": 1.0, "languages": [], "words": timed}]},
        })

    async def _on_text(self, text: str, final: bool) -> None:
        if not self._bridge or not text:
            return
        if self._idle_final:
            self._idle_final.cancel()
            self._idle_final = None
        if final and self._last_final[0] == text and self._bridge.audio_seconds - self._last_final[1] < DUPLICATE_FINAL_SECONDS:
            return  # The provider confirmed text the bridge already finalized.
        result = self._result(text, final)
        if final:
            self._last_final = (text, self._bridge.audio_seconds)
            self._last_end = result.start + result.duration
            self._segment_start = None
            self._bridge.voice_started_at = None
            self._pending_text = ""
        else:
            self._pending_text = text
            self._idle_final = asyncio.create_task(self._finish_when_idle(text))
        await self._on_message(result)

    async def _finish_when_idle(self, text: str) -> None:
        await asyncio.sleep(IDLE_FINAL_SECONDS)
        bridge = self._bridge
        if (bridge and self._pending_text == text
                and bridge.audio_seconds - bridge.last_voice_at >= IDLE_FINAL_SECONDS):
            self._idle_final = None
            if flush := getattr(self._transcriber, "flush", None):
                flush()
            await self._on_text(text, True)


def build_bridge_stt(settings: Settings, call: Conversation, choice: str, service: dict | None = None) -> BridgeSTT:
    """Create the bridge for a validated speech-to-text choice from ``web_call_options``."""
    if choice.startswith(GEMINI_STT_PREFIX) and settings.gemini_api_key:
        transcriber: LiveTranscriber = GeminiTranscriber(settings.gemini_api_key.get_secret_value(),
                                                         choice.removeprefix(GEMINI_STT_PREFIX))
    elif choice.startswith(ELEVENLABS_STT_PREFIX) and settings.elevenlabs_api_key:
        names: tuple[str, ...] = ()
        if call.interview and settings.sana_name_keyterm:
            names = tuple(part for part in spoken_candidate_name(call.interview.application.candidate_name).split()
                          if len(part) >= 3)
        transcriber = ElevenLabsTranscriber(settings.elevenlabs_api_key.get_secret_value(),
                                            choice.removeprefix(ELEVENLABS_STT_PREFIX), names)
    else:
        raise ValueError("That speech-to-text option is not available.")
    return BridgeSTT(call, transcriber, **(service or {}))
