"""Generation-aware media writes for the existing Pipecat Plivo transport."""

from __future__ import annotations

import asyncio
import base64
import json
from array import array
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic, perf_counter_ns
from typing import TYPE_CHECKING

from fastapi import WebSocket
from pipecat.audio import g711
from pipecat.frames.frames import Frame, OutputAudioRawFrame, TTSStartedFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.websocket.fastapi import FastAPIWebsocketOutputTransport, FastAPIWebsocketTransport

from app.voice.diagnostics import record_failure
from app.voice.audio_quality import ACTIVE_RMS_THRESHOLD
from app.voice.phase_audit import AUDIT_RESPONSE_ID

if TYPE_CHECKING:
    from app.voice.pipeline import TrackedPlivoSerializer

PLAYBACK_GENERATION = "playback_generation"


@dataclass
class MediaWrite:
    generation: int
    turn_id: int | None = None
    sent: bool = False
    audit_response_id: int | None = None
    sent_at_ns: int | None = None


MEDIA_WRITE: ContextVar[MediaWrite | None] = ContextVar("plivo_media_write", default=None)


class PlivoWrites:
    def __init__(self, websocket: WebSocket, serializer: TrackedPlivoSerializer):
        self.websocket = websocket
        self.serializer = serializer
        self.call = serializer.call
        self.lock = asyncio.Lock()
        self.last_audio_ns = 0
        self.last_audio_generation = -1
        self.generation = 0
        self.output_pending = False
        self.writing_audio = False
        self.pending_clear: dict[str, int] | None = None
        self.interrupting_write: dict[str, int] | None = None
        self.clear_task: asyncio.Task | None = None
        self.unacknowledged_clears = deque(maxlen=64)
        self.last_clear_sequence = -1
        self.acknowledgements_ambiguous = False
        self.recent_audio: deque[tuple[int, float]] = deque(maxlen=64)
        serializer.writer = self

    def __getattr__(self, name: str):
        return getattr(self.websocket, name)

    def has_output(self) -> bool:
        return bool(self.call.performance.active or self.output_pending or self.writing_audio or self.serializer.has_queued_audio)

    def interrupt(self) -> bool:
        if self.call.stop.is_set() or not self.has_output():
            return False
        opening = bool(self.call.interview and self.call.interview.opening_gate)
        if self.call.consent == "pending" and not self.serializer.closing_after_playback and not opening:
            return False
        marks = self.call.performance.interrupt(self.generation)
        if self.last_audio_generation == self.generation and self.serializer.has_queued_audio:
            marks["last_old_audio_write"] = self.last_audio_ns
        self.call.performance.finish("cancelled", "interrupted")
        if self.call.opening_playback == "queued":
            self.call.opening_playback = "interrupted"
        self.call.interruptions += 1
        self.call.stamp("interrupted")
        self.generation += 1
        self.output_pending = False
        self.serializer.pending.clear()
        if self.writing_audio or self.serializer.has_queued_audio:
            self.interrupting_write = marks if self.writing_audio else None
            if self.pending_clear is None:
                marks["clear_enqueued"] = perf_counter_ns()
                self.pending_clear = marks
                self.clear_task = asyncio.create_task(self._write_pending_clear())
            self.serializer.has_queued_audio = False
        return True

    async def _flush_clear(self):
        if (marks := self.pending_clear) is None:
            return
        self.pending_clear = None
        if self.unacknowledged_clears:
            self.acknowledgements_ambiguous = True
        self.unacknowledged_clears.append(marks)
        await self.websocket.send_json({"event": "clearAudio", "streamId": self.call.stream_id})
        marks["clear_written"] = perf_counter_ns()
        self.call.count("playback_cleared")
        self.call.trace_opening("playback_clear_sent", generation=marks["generation"])

    async def _write_pending_clear(self):
        try:
            async with asyncio.timeout(2), self.lock:
                await self._flush_clear()
        except (TimeoutError, OSError, RuntimeError) as exc:
            self._write_failure(exc)

    def acknowledge_clear(self, sequence: object):
        if type(sequence) is not int or sequence <= self.last_clear_sequence or not self.unacknowledged_clears:
            self.call.count("ignored_clear_acknowledgements")
            return
        self.last_clear_sequence = sequence
        marks = self.unacknowledged_clears.popleft()
        self.call.count("playback_clear_acknowledged")
        if not self.acknowledgements_ambiguous:
            marks["clear_ack_observed"] = perf_counter_ns()
            self.call.trace_opening("playback_clear_acknowledged", generation=marks["generation"])

    def is_exact_echo(self, payload: str) -> bool:
        cutoff = monotonic() - 1.2
        fingerprint = hash(payload)
        return any(key == fingerprint and sent >= cutoff for key, sent in self.recent_audio)

    async def send_text(self, data: str):
        is_audio = data.startswith('{"event": "playAudio"')
        attempt = MEDIA_WRITE.get() if is_audio else None
        generation = attempt.generation if attempt else self.generation
        try:
            async with asyncio.timeout(2), self.lock:
                await self._flush_clear()
                if is_audio and generation != self.generation:
                    self.call.count("stale_audio_discarded")
                    return
                self.writing_audio = is_audio
                try:
                    await self.websocket.send_text(data)
                finally:
                    self.writing_audio = False
                if is_audio:
                    timestamp = perf_counter_ns()
                    payload = json.loads(data)["media"]["payload"]
                    if attempt:
                        attempt.sent = True
                        attempt.sent_at_ns = timestamp
                        turn = self.call.performance.turns.get(attempt.turn_id)
                        observer = self.call.performance.phase_audit
                        response = observer.application_responses.get(attempt.audit_response_id) if observer else None
                        if generation == self.generation:
                            voiced = False
                            if self.call.interview and (
                                (turn and "voiced_audio_sent" not in turn.marks)
                                or (response and "first_voiced_outbound_audio" not in response.marks)
                            ):
                                samples = array("h", g711.ulaw_to_pcm(base64.b64decode(payload)))
                                voiced = bool(samples) and sum(sample * sample for sample in samples) >= ACTIVE_RMS_THRESHOLD ** 2 * len(samples)
                            self.call.performance.audio_written(turn, generation, timestamp, voiced=voiced)
                            if response:
                                response.mark("first_outbound_audio", timestamp, False)
                                response.mark("last_outbound_audio", timestamp, True)
                                if voiced:
                                    response.mark("first_voiced_outbound_audio", timestamp, False)
                    self.last_audio_ns = timestamp
                    self.last_audio_generation = generation
                    self.call.count("outbound_audio_frames")
                    self.recent_audio.append((hash(payload), monotonic()))
                    if generation == self.generation:
                        self.serializer.has_queued_audio = True
                    elif self.interrupting_write is not None:
                        self.interrupting_write["last_old_audio_write"] = timestamp
                        self.interrupting_write = None
        except TimeoutError as exc:
            self._write_failure(exc)
            raise

    async def send_json(self, data: dict, *, generation: int | None = None) -> bool:
        async with asyncio.timeout(2), self.lock:
            await self._flush_clear()
            if generation is not None and generation != self.generation:
                return False
            await self.websocket.send_json(data)
            return True

    async def settle_clear(self):
        if self.clear_task and not self.clear_task.done():
            self.clear_task.cancel()
            await asyncio.gather(self.clear_task, return_exceptions=True)

    def _write_failure(self, exc: Exception):
        record_failure(self.call, "Plivo media stream", "The Plivo WebSocket stopped accepting outbound audio.", exception=exc)
        self.call.end("playback_write_timeout")


class PlivoOutput(FastAPIWebsocketOutputTransport):
    def __init__(self, *args, writer: PlivoWrites, **kwargs):
        super().__init__(*args, **kwargs)
        self.writer = writer
        self.audio_generation = writer.generation
        self.audio_turn_id: int | None = None
        self.audit_response_id: int | None = None

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        if direction is FrameDirection.DOWNSTREAM and isinstance(frame, TTSStartedFrame):
            # The installed MediaSender re-chunks PCM, losing individual frame metadata. Its
            # audio task dispatches TTSStarted in order before the chunks of that speech context.
            self.audio_generation = frame.metadata.get(PLAYBACK_GENERATION, self.writer.generation)
            self.audio_turn_id = frame.metadata.get("turn_id")
            self.audit_response_id = frame.metadata.get(AUDIT_RESPONSE_ID)
        await super().push_frame(frame, direction)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        attempt = MediaWrite(self.audio_generation, self.audio_turn_id, audit_response_id=self.audit_response_id)
        frame.metadata[PLAYBACK_GENERATION] = attempt.generation
        token = MEDIA_WRITE.set(attempt)
        try:
            sent = await super().write_audio_frame(frame) and attempt.sent
            if sent:
                frame.metadata["outbound_sent_ns"] = attempt.sent_at_ns
            return sent
        finally:
            MEDIA_WRITE.reset(token)


class PlivoTransport(FastAPIWebsocketTransport):
    def __init__(self, writer: PlivoWrites, params):
        super().__init__(writer, params)
        self._output = PlivoOutput(self, self._client, params, writer=writer, name=self._output_name)
