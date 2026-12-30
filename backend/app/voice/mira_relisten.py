"""Listen once more to a few seconds of the call, when live recognition lost or doubted what the caller said.

Live recognition is given a word list, so that it knows the doctors' names. On 24 December 2026 that list hid the caller's
own name: "My name is Kishore" came out as "My name is" and then as "My name is Isha", a doctor on the list. The same
seconds without the list gave Kishore twice.
"""

import asyncio
import io
import logging
import wave

import httpx
import numpy as np
from pipecat.audio.g711 import ulaw_to_pcm

from app.config import DEEPGRAM_INDIA_WS, Settings
from app.voice.mira_providers import RecognitionWord

RATE = 8000
URL = DEEPGRAM_INDIA_WS.replace("wss://", "https://") + "/v1/listen"
TIMEOUT = 1.5  # The caller is waiting in silence.
MAX_SECONDS = 12  # Of one clip.
MUFFLED = .008  # Share of the sound above 2000 Hz. In 17 saved calls, four muffled ones had .0032 or less and the others .0118 or more.
CALL_SECONDS = 90  # Of all clips in one call.
logger = logging.getLogger(__name__)
Heard = tuple[str, tuple[RecognitionWord, ...]]


def clearer(pcm: bytes) -> bytes:
    """Lift the high sounds, such as f, v and s, when a phone sends hardly any of them.

    On 28 December 2026 a muffled phone turned "My name is Kishore" into "Tisha". The same clip with this lift gave Kishore.
    """
    sound = np.frombuffer(pcm, dtype="<i2").astype(float)
    if len(sound) < 1600:
        return pcm
    spectrum = np.fft.rfft(sound)
    pitch = np.fft.rfftfreq(len(sound), 1 / RATE)
    power = np.abs(spectrum) ** 2
    if power[pitch >= 2000].sum() > MUFFLED * power[pitch >= 80].sum():
        return pcm
    lifted = np.fft.irfft(spectrum * np.interp(pitch, [0, 700, 1200, 2000, 3400, 4000], [1, 1, 2, 3.5, 5, 5]), len(sound))
    return (lifted * min(1, 30000 / max(1, np.abs(lifted).max()))).astype("<i2").tobytes()


class SecondHearing:
    def __init__(self, settings: Settings, terms: list[str], transport: httpx.AsyncBaseTransport | None = None):
        self.terms, self.left = terms[:50], CALL_SECONDS * RATE
        self.client = httpx.AsyncClient(timeout=TIMEOUT, transport=transport, headers={
            "Authorization": f"Token {settings.deepgram_api_key.get_secret_value() if settings.deepgram_api_key else ''}"})

    async def __aenter__(self) -> "SecondHearing":
        return self

    async def __aexit__(self, *_) -> None:
        await self.client.aclose()

    async def __call__(self, audio: bytes, *, names: bool, expected: tuple[str, ...] = ()) -> Heard | None:
        """The words in this mu-law audio, or None without an answer. For a person's name the word list is left out.
        `expected` are the times that were just offered."""
        audio = audio[-MAX_SECONDS * RATE:]
        if not audio or len(audio) > self.left:
            return None
        self.left -= len(audio)
        clip = io.BytesIO()
        with wave.open(clip, "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes(clearer(ulaw_to_pcm(audio)))
        params = [("model", "nova-3"), ("language", "en-IN"), ("smart_format", "true"), ("mip_opt_out", "true"),
                  *(("keyterm", term) for term in ([] if names else expected or self.terms))]
        try:
            async with asyncio.timeout(TIMEOUT):
                response = await self.client.post(URL, params=params, content=clip.getvalue(), headers={"Content-Type": "audio/wav"})
            response.raise_for_status()
            best = response.json()["results"]["channels"][0]["alternatives"][0]
            words = tuple(RecognitionWord(str(word.get("punctuated_word") or word["word"])[:80], float(word["confidence"]))
                          for word in best.get("words", [])[:100])
            return str(best["transcript"])[:500].strip(), words
        except (httpx.HTTPError, TimeoutError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as error:
            logger.warning("Mira could not listen again: %s", type(error).__name__)  # The call goes on with the first words.
            return None
