"""Mira's expressive voice: ElevenLabs performs each reply with the feeling that the model chose for it.

The feeling travels beside the words, never inside them. So it cannot be read aloud by another voice, reach the
fact checks, or colour the recording notice, a readback or an emergency message.
"""

import asyncio
import base64
import json
import logging
import re
from collections.abc import AsyncIterator
from contextlib import aclosing, suppress
from urllib.parse import urlencode

from pipecat.audio.g711 import ulaw_to_pcm
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException
from websockets.protocol import State

from app.config import Settings
from app.voice.deepgram_speech import render_speech
from app.voice.mira_providers import TTS_CHARACTERS, LiveSpeech, MiraProviderError, ProviderUsage

logger = logging.getLogger(__name__)
URL = "wss://api.elevenlabs.io/v1/text-to-dialogue/stream-input"
FIRST_AUDIO_SECONDS = 2.5  # It usually needs 0.2 seconds. The caller must not wait for a voice that is down.
KEEP_ALIVE_SECONDS = 8  # The provider closes a connection after 20 quiet seconds.
_NOTE = re.compile(r"[{\[]([^{}\[\]]*)[}\]]")
_BRACKET = re.compile(r"[{}\[\]]")
_FACT = re.compile(r"\b\d{1,2}(?::\d\d)? ?[ap]\.?m\b|\b\d{1,2}:\d\d\b|\bdr\b|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b", re.I)  # "Is [9:30 AM] okay?" has words in brackets.
_HIDDEN = {code: " " for code in range(32)} | {127: " ", 0x200B: None, 0xFEFF: None}  # Characters that nobody can see or say.
_ENDS = (".", "?", "!", "\u0964")
_GONE = "\x01"  # Where a note was, until the marks around it are tidy.
_AROUND = re.compile(rf"(?: ?{_GONE})+ ?")
_LEFT_ALONE = re.compile(rf"(?:^|(?<=[.?!])){_GONE}[ .,;:!?\u2026\u2013\u2014-]+")
_BEFORE_MARK = re.compile(rf"{_GONE}(?=[.,;:!?])")


def feeling_note(value: str | None) -> str:
    """The model's own few words for how a reply sounds, or nothing if it wrote something else."""
    note = " ".join(re.sub(r"[{}\[\]]", " ", value or "").split()).strip(" ,.").lower()
    return note if len(note) <= 40 and re.fullmatch(r"[a-z]+(?:[ ,-]+[a-z]+){0,4}", note) else ""


def split_notes(text: str) -> tuple[str, str]:
    """The words to speak without any notes in brackets, and the first note. This alone decides whether a reply can be spoken: no words, no speech."""
    words, note = " ".join(text.translate(_HIDDEN).split()), ""
    if _BRACKET.search(words):
        for _ in range(4):  # A note inside a note is still a note. Deeper than that, nobody knows what was meant.
            pairs = _NOTE.findall(words)
            if not pairs:
                break
            note = note or next(filter(None, map(feeling_note, pairs)), "")
            words = _NOTE.sub(lambda match: match[1] if _FACT.search(match[1]) else _GONE, words)
        words = _AROUND.sub(_GONE, words)
        words = _LEFT_ALONE.sub(" ", words)  # "[softly] ... When did it start?"
        words = " ".join(_BEFORE_MARK.sub("", words).replace(_GONE, " ").split())
        if match := re.search(r"[\[{]", words):  # It never closes, so only whole sentences before it are safe.
            head, tail = words[:match.start()].rstrip(), words[match.end():]
            words = head if head.endswith(_ENDS) and (feeling_note(tail) or not tail.strip()) else ""
        if match := re.search(r"[\]}]", words):
            head, tail = words[:match.start()].rstrip(), words[match.end():].strip()
            words = tail if head.islower() and feeling_note(head) else head if head.endswith(_ENDS) and not tail else ""
        if _BRACKET.search(words):
            words = ""
    return words if any(map(str.isalnum, words)) else "", note


class ExpressiveSpeech:
    """One open connection for the whole call. If it fails, Mira's usual voice takes over until the call ends."""

    def __init__(self, settings: Settings, usage: ProviderUsage, usual: LiveSpeech, *, connector=connect):
        assert settings.elevenlabs_api_key and settings.mira_elevenlabs_voice_id
        self.voice, self.usage, self.usual, self.connector = settings.mira_elevenlabs_voice_id, usage, usual, connector
        self.style, self.timeout = settings.mira_elevenlabs_style, settings.provider_timeout_seconds
        self._headers = {"xi-api-key": settings.elevenlabs_api_key.get_secret_value()}
        self.feeling = ""  # For the reply that is about to be spoken.
        self.failed = False
        self._socket = None
        self._spoken = False  # A later reply on the same connection is a new turn.
        self._opening: asyncio.Task | None = None
        self._keeping: asyncio.Task | None = None

    async def __aenter__(self):
        self._opening = asyncio.create_task(self._open())  # The connection is ready before the first word.
        self._keeping = asyncio.create_task(self._keep_alive())
        return self

    async def __aexit__(self, *_args):
        tasks = [task for task in (self._opening, self._keeping) if task]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._drop()

    async def _open(self) -> None:
        query = urlencode({"model_id": "eleven_v4_turbo", "output_format": "ulaw_8000"})
        socket = await self.connector(f"{URL}?{query}", additional_headers=self._headers, open_timeout=self.timeout,
                                      close_timeout=.35, max_size=2_000_000, max_queue=8)
        await socket.send(json.dumps({"voices": [self.voice]}))
        self._socket, self._spoken = socket, False

    async def _drop(self) -> None:
        socket, self._socket = self._socket, None
        if socket:
            with suppress(WebSocketException, OSError):
                await socket.close()

    async def _keep_alive(self) -> None:
        while True:
            await asyncio.sleep(KEEP_ALIVE_SECONDS)
            if socket := self._socket:
                with suppress(WebSocketException, OSError):
                    await socket.send('{"keep_alive":true}')

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        if not self.failed:
            started = False
            try:
                async with aclosing(self._perform(text)) as audio:
                    async for chunk in audio:
                        started = True
                        yield chunk
                return
            except (WebSocketException, OSError, TimeoutError, ValueError, KeyError, TypeError, MiraProviderError) as error:
                self.failed = True  # One voice for the rest of the call, not a voice that keeps changing.
                logger.warning("Mira's expressive voice failed, so her usual voice takes over: %s", type(error).__name__)
                if started:
                    raise MiraProviderError("The expressive voice stopped in the middle of a reply.") from error
        async with aclosing(self.usual.stream(text)) as audio:
            async for chunk in audio:
                yield chunk

    async def _perform(self, text: str) -> AsyncIterator[bytes]:
        spoken = render_speech(split_notes(text)[0])
        if self.usage.tts_characters + len(spoken) > TTS_CHARACTERS:
            raise MiraProviderError("The synthesis character limit was reached.")
        note = ", ".join(filter(None, (self.style, self.feeling)))  # "[Indian accent, normal phone call, caring and soft] Oh no..."
        loop = asyncio.get_running_loop()
        complete, deadline = False, loop.time() + FIRST_AUDIO_SECONDS
        try:
            async with asyncio.timeout_at(deadline):
                if self._opening:
                    opening, self._opening = self._opening, None
                    await opening
                if self._socket is None or self._socket.state != State.OPEN:
                    await self._open()
                await self._socket.send(json.dumps({"inputs": [{
                    "text": f"[{note}] {spoken}" if note else spoken,
                    "voice_id": self.voice, "new_turn": self._spoken}]}, ensure_ascii=False))
                await self._socket.send('{"flush":true}')
            self.usage.tts_characters += len(spoken)
            self._spoken = True
            while True:
                async with asyncio.timeout_at(deadline):
                    event = json.loads(await self._socket.recv())
                if event.get("error"):
                    raise MiraProviderError("ElevenLabs reported a synthesis error.")
                if event.get("audio"):
                    deadline = loop.time() + self.timeout
                    yield ulaw_to_pcm(base64.b64decode(event["audio"]))
                if event.get("is_final_audio_for_turn"):
                    complete = True
                    return
        finally:
            if not complete:  # The caller interrupted, or it failed. Leftover audio must not reach the next reply.
                await self._drop()
                if not self.failed and self._opening is None:
                    self._opening = asyncio.create_task(self._open())
