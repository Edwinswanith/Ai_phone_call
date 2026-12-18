"""Regional Deepgram streaming synthesis shared by calls and provider checks."""

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from urllib.parse import urlencode

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus
from websockets.protocol import State

from app.config import DEEPGRAM_INDIA_WS, TELEPHONY_SAMPLE_RATE, Settings

FLUX_ERRORS = {
    "DATA-0002": "Deepgram rejected the synthesis input (DATA-0002).",
    "RATE_LIMIT_EXCEEDED": "Deepgram reached its synthesis rate limit.",
    "InternalServerError": "Deepgram reported an internal synthesis error.",
}


class DeepgramSpeechError(Exception):
    """A safe operator-facing error built from protocol fields."""

    def __init__(self, message: str, *, http_status: int | None = None, unreachable: bool = False):
        super().__init__(message)
        self.http_status = http_status
        self.unreachable = unreachable


def synthesis_model(settings: Settings, text: str) -> str:
    if re.search(r"[\u0b80-\u0bff]", text):
        return settings.deepgram_tts_tamil_model
    return settings.deepgram_tts_english_model


def render_speech(text: str) -> str:
    """Provide pronunciation hints for a few known terms without editing transcript text."""
    text = re.sub(r"(?<![A-Za-z])AiraLexo(?![A-Za-z])", "Aira Lexo", text, flags=re.IGNORECASE)
    return re.sub(r"(?<![A-Za-z])(?:AI|CRM|UPI|OTP)(?![A-Za-z])", lambda term: " ".join(term[0]), text)


class FluxSpeech:
    def __init__(self, settings: Settings, *, count: Callable[[str], None] | None = None):
        assert settings.deepgram_api_key
        self._headers = {"Authorization": f"Token {settings.deepgram_api_key.get_secret_value()}"}
        self._timeout = settings.provider_timeout_seconds
        self._count = count
        self._sockets: dict[str, ClientConnection] = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        await asyncio.gather(*(socket.close() for socket in self._sockets.values()))
        self._sockets.clear()

    async def stream(self, model: str, text: str) -> AsyncIterator[bytes]:
        params = urlencode({"model": model, "encoding": "linear16", "sample_rate": TELEPHONY_SAMPLE_RATE,
                            "mip_opt_out": "true"})
        socket = self._sockets.get(model)
        complete = False
        received_audio = False
        tail = b""
        try:
            if socket is None or socket.state != State.OPEN:
                socket = await connect(f"{DEEPGRAM_INDIA_WS}/v2/speak?{params}", additional_headers=self._headers,
                                       open_timeout=self._timeout, close_timeout=.35, max_size=262_144, max_queue=8)
                self._sockets[model] = socket
                if self._count:
                    self._count("flux_connections_opened")
            elif self._count:
                self._count("flux_connections_reused")
            await socket.send(json.dumps({"type": "Speak", "text": text}, ensure_ascii=False))
            await socket.send('{"type":"Flush"}')
            loop = asyncio.get_running_loop()
            first_audio_deadline = loop.time() + self._timeout
            while True:
                deadline = loop.time() + self._timeout if received_audio else first_audio_deadline
                async with asyncio.timeout_at(deadline):
                    packet = await socket.recv()
                if isinstance(packet, bytes):
                    audio = tail + packet
                    end = len(audio) & ~1
                    tail = audio[end:]
                    if end:
                        received_audio = True
                        yield audio[:end]
                    continue
                event = json.loads(packet)
                if not isinstance(event, dict):
                    raise DeepgramSpeechError("Deepgram returned an invalid synthesis event.")
                if event.get("type") == "Error":
                    code = event.get("code")
                    message = FLUX_ERRORS.get(code) if isinstance(code, str) else None
                    raise DeepgramSpeechError(message or "Deepgram reported a synthesis error.")
                # Flushed acknowledges the input. SpeechMetadata follows the final audio bytes.
                if event.get("type") == "SpeechMetadata":
                    if tail:
                        raise DeepgramSpeechError("Deepgram returned an incomplete PCM sample.")
                    if not received_audio:
                        raise DeepgramSpeechError("Deepgram returned no synthesized audio.")
                    complete = True
                    return
        except InvalidStatus as exc:
            status = exc.response.status_code
            raise DeepgramSpeechError(f"Deepgram rejected the synthesis connection (HTTP {status}).",
                                      http_status=status) from exc
        except ConnectionClosed as exc:
            code = exc.rcvd.code if exc.rcvd else 1006
            raise DeepgramSpeechError(f"Deepgram synthesis closed before playback completed (WebSocket {code}).",
                                      unreachable=True) from exc
        except TimeoutError as exc:
            stage = "audio stream stopped responding" if received_audio else "first audio did not arrive in time"
            raise DeepgramSpeechError(f"Deepgram synthesis {stage}.", unreachable=True) from exc
        except (InvalidHandshake, OSError) as exc:
            raise DeepgramSpeechError("Could not complete the Deepgram synthesis connection.",
                                      unreachable=True) from exc
        except ValueError as exc:
            raise DeepgramSpeechError("Deepgram returned invalid synthesis data.") from exc
        finally:
            if not complete and socket is not None:
                self._sockets.pop(model, None)
                if self._count:
                    self._count("flux_connections_discarded")
                with suppress(ConnectionClosed):
                    await socket.close()
