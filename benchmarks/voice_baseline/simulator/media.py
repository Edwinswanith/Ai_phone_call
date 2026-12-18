"""In-process Plivo media peer with independently clocked caller and playout."""

from __future__ import annotations

import asyncio
import base64
import json
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

from pipecat.audio.g711 import pcm_to_ulaw, ulaw_to_pcm

from .fixtures import FRAME, RATE


@dataclass(frozen=True)
class Network:
    delay_ms: int
    jitter_ms: int
    playout_ms: int


NETWORKS = {"normal": Network(5, 0, 0), "jitter": Network(35, 20, 60), "buffered": Network(55, 25, 180)}


@dataclass
class Packet:
    kind: str
    arrives: float
    generation: int | None
    turn: int | None
    data: bytes | str


class MediaPeer:
    scheduled_playback = False

    def __init__(self, stream: str, epoch: int, network: Network, seed: int, consented: Callable[[], bool]):
        self.stream = stream
        self.epoch = epoch
        self.network = network
        self.inbound_random = random.Random(seed)
        self.outbound_random = random.Random(seed + 1)
        self.consented = consented
        self.inbox: asyncio.Queue = asyncio.Queue(maxsize=512)
        self.wire: deque[Packet] = deque()
        self.buffer: deque[Packet] = deque()
        self.opened = asyncio.Event()
        self.closed = asyncio.Event()
        self.changed = asyncio.Event()
        self.events: list[dict] = []
        self.first_played: dict[int, float] = {}
        self.clear_times: list[dict] = []
        self.checkpoints: set[str] = set()
        self.stale_after_clear = 0
        self.network_drops = 0
        self.last_turn_played: int | None = None
        self.active_play_until = 0.0
        self.audio_cursor = 0.0
        self.sequence = 0
        self.cut_generation = -1
        self.last_generation = -1
        self.last_arrival = 0.0
        self.source_packets: deque[bytes] = deque()
        self.next_source = 0.0
        self.played_audio: list[tuple[int, bytes]] = []

    def ms(self) -> float:
        return (time.perf_counter_ns() - self.epoch) / 1e6

    def log(self, event: str, **detail) -> dict:
        item = {"event": event, "ms": self.ms(), **detail}
        self.events.append(item)
        return item

    async def event(self, data: dict) -> None:
        await self.inbox.put({"type": "websocket.receive", "text": json.dumps(data)})

    async def send(self, message: dict) -> None:
        from app.voice.playback import MEDIA_WRITE

        kind = message["type"]
        if kind == "websocket.accept":
            self.opened.set()
            return
        if kind == "websocket.close":
            self.closed.set()
            self.changed.set()
            return
        packet = json.loads(message["text"])
        event = packet["event"]
        if event not in {"playAudio", "checkpoint", "clearAudio"}:
            return
        attempt = MEDIA_WRITE.get() if event == "playAudio" else None
        if event == "playAudio":
            media = packet["media"]
            if media["contentType"] != "audio/x-mulaw" or int(media["sampleRate"]) != RATE:
                raise ValueError("Unexpected application audio format")
            payload = base64.b64decode(media["payload"], validate=True)
        else:
            payload = packet.get("name", "")
        now = self.ms()
        jitter = self.outbound_random.uniform(-self.network.jitter_ms, self.network.jitter_ms)
        arrives = max(self.last_arrival, now + self.network.delay_ms + jitter)
        self.last_arrival = arrives
        generation = attempt.generation if attempt else None
        turn = attempt.turn_id if attempt else None
        if generation is not None:
            self.last_generation = max(self.last_generation, generation)
        if event == "clearAudio":
            generation = self.last_generation
            self.log("clear_sent", generation=generation)
        self.wire.append(Packet(event, arrives, generation, turn, payload))
        self.changed.set()

    async def playout(self) -> None:
        while not self.closed.is_set():
            await self.advance_playout()
            # Short polling interval keeps acknowledgement delivery independent of caller pacing.
            self.changed.clear()
            try:
                await asyncio.wait_for(self.changed.wait(), .005)
            except TimeoutError:
                pass

    async def advance_playout(self) -> None:
        now = self.ms()
        while self.wire and self.wire[0].arrives <= now:
            packet = self.wire.popleft()
            if self.scheduled_playback:
                await self._play_ready(packet.arrives)
            if packet.kind == "clearAudio":
                assert packet.generation is not None
                self.cut_generation = max(self.cut_generation, packet.generation)
                self.buffer.clear()
                frame_stop = max(packet.arrives if self.scheduled_playback else now, self.active_play_until)
                self.audio_cursor = frame_stop
                # A frame already delivered to the simulated speaker cannot be retracted.
                self.clear_times.append(self.log("clear_received", generation=packet.generation,
                                                 simulated_arrival_ms=packet.arrives, simulated_stop_ms=frame_stop))
                self.sequence += 1
                await self.event({"event": "clearedAudio", "streamId": self.stream, "sequenceNumber": self.sequence})
                continue
            self.buffer.append(packet)
        await self._play_ready(now)

    async def _play_ready(self, now: float) -> None:
        while self.buffer:
            packet = self.buffer[0]
            earliest = packet.arrives + (self.network.playout_ms if packet.kind == "playAudio" else 0)
            scheduled = max(self.audio_cursor, earliest)
            if scheduled > now:
                return
            self.buffer.popleft()
            if packet.kind == "checkpoint":
                name = str(packet.data)
                self.checkpoints.add(name)
                self.log("checkpoint_played", checkpoint=name)
                await self.event({"event": "playedStream", "streamId": self.stream, "name": name})
                continue
            assert isinstance(packet.data, bytes)
            if packet.generation is not None and packet.generation <= self.cut_generation:
                self.stale_after_clear += 1
                self.log("stale_playback", generation=packet.generation, turn=packet.turn)
            duration = len(packet.data) * 1000 / RATE
            start = scheduled if self.scheduled_playback else now
            self.audio_cursor = start + duration
            self.active_play_until = self.audio_cursor
            self.last_turn_played = packet.turn
            if packet.turn is not None and packet.turn not in self.first_played:
                self.first_played[packet.turn] = start
                self.log("first_playback", turn=packet.turn, generation=packet.generation, simulated_playback_ms=start)
            if self.consented():
                self.played_audio.append((round(start * RATE / 1000), ulaw_to_pcm(packet.data)))

    def enqueue_speech(self, pcm: bytes) -> float:
        if self.source_packets:
            raise RuntimeError("Customer speech fixtures overlapped")
        code = pcm_to_ulaw(pcm)
        self.source_packets.extend(code[start:start + FRAME].ljust(FRAME, b"\xff") for start in range(0, len(code), FRAME))
        return max(self.next_source, self.ms())

    async def caller(self) -> None:
        await self.opened.wait()
        self.next_source = self.ms()
        silence = b"\xff" * FRAME
        previous_delivery = self.next_source
        while not self.closed.is_set():
            source = self.next_source
            jitter = self.inbound_random.uniform(-self.network.jitter_ms, self.network.jitter_ms)
            delivery = max(previous_delivery, source + self.network.delay_ms + jitter)
            await asyncio.sleep(max(0, delivery - self.ms()) / 1000)
            previous_delivery = delivery
            self.next_source += 20
            # Never flood the app after an event-loop stall.
            if self.ms() - self.next_source > 60:
                self.network_drops += 1
                self.next_source = self.ms()
            sample = self.source_packets.popleft() if self.source_packets else silence
            await self.event({"event": "media", "streamId": self.stream,
                              "media": {"track": "inbound", "payload": base64.b64encode(sample).decode("ascii")}})
