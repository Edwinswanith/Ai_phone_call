"""Bounded real-time telephone simulator for both engine categories."""

import asyncio
import base64
import time
from collections.abc import Callable
from typing import Protocol

from app.voice.performance import VoicePerformance

from benchmarks.voice_baseline.simulator.fixtures import FRAME, RATE, fixture_key, read_wav
from benchmarks.voice_baseline.simulator.media import MediaPeer

OPENING_GUARD_SECONDS = .45
RESPONSE_IDLE_SECONDS = 16


class VoiceSession(Protocol):
    performance: VoicePerformance
    stop: asyncio.Event
    recording_mode: str
    consent: str
    consent_prompt_played: bool


class LabPeer(MediaPeer):
    scheduled_playback = True

    def __init__(self, *args):
        super().__init__(*args)
        self.delivered = 0
        self.source_samples = []
        self.play_progress = 0

    async def send(self, message):
        before = len(self.wire)
        await super().send(message)
        if len(self.wire) > before:
            self.play_progress += 1

    async def caller(self):
        await self.opened.wait()
        self.next_source = self.ms()
        silence = b"\xff" * FRAME
        pending: asyncio.Queue[tuple[float, bytes, int | None] | None] = asyncio.Queue(maxsize=32)

        async def capture():
            speech_index = 0
            while not self.closed.is_set():
                await asyncio.sleep(max(0, self.next_source - self.ms()) / 1000)
                if self.closed.is_set():
                    break
                now = self.ms()
                if now - self.next_source > 60:
                    self.network_drops += 1
                    self.next_source = now
                # Assign the microphone data at capture time. A fixture queued
                # later cannot enter already captured packets in flight.
                speech = bool(self.source_packets)
                sample = self.source_packets.popleft() if speech else silence
                try:
                    pending.put_nowait((max(self.next_source, now), sample, speech_index if speech else None))
                except asyncio.QueueFull as exc:
                    self.log("simulator_input_backpressure")
                    raise RuntimeError("Simulated caller capture fell behind delivery") from exc
                speech_index = speech_index + 1 if speech else 0
                self.next_source += 20
            await pending.put(None)

        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(capture())
            await self._deliver_caller_packets(pending)

    async def _deliver_caller_packets(self, pending: asyncio.Queue):
        previous = self.next_source
        while not self.closed.is_set() and (packet := await pending.get()) is not None:
            captured, sample, speech_index = packet
            target = captured + self.network.delay_ms
            jitter = self.inbound_random.uniform(-self.network.jitter_ms, self.network.jitter_ms)
            delivery = max(previous + 2, target + jitter)
            await asyncio.sleep(max(0, delivery - self.ms()) / 1000)
            previous = self.ms()
            try:
                await asyncio.wait_for(self.event({"event": "media", "streamId": self.stream,
                    "media": {"track": "inbound", "payload": base64.b64encode(sample).decode("ascii")}}), .5)
            except TimeoutError:
                self.log("simulator_input_backpressure")
                raise
            if self.consented():
                self.source_samples.append((round(previous * RATE / 1000), sample))
            if speech_index is not None:
                self.delivered += 1
                if speech_index < 6:
                    self.log("inbound_fixture_packet", fixture_frame=speech_index, captured_ms=captured,
                             delivered_ms=previous)


async def wait_progress(ready: Callable, progress: Callable, stop: asyncio.Event, hard: float, idle: float):
    last = progress()
    idle_end = time.monotonic() + idle
    while not stop.is_set():
        if result := ready():
            return result
        now = time.monotonic()
        latest = progress()
        if latest != last:
            last, idle_end = latest, now + idle
        if now >= min(hard, idle_end):
            return None
        await asyncio.sleep(.01)
    return None


def case_seconds(case, entries):
    speech = sum(entries[fixture_key(case["id"], i)]["samples"] for i in range(len(case["turns"]))) / RATE
    return min(480, max(55, round(speech + 37 + 28 * len(case["turns"]))))


async def schedule(case, peer: LabPeer, call: VoiceSession, directory, manifest, seconds):
    hard = time.monotonic() + seconds - 1

    def progress():
        return (peer.play_progress, len(peer.checkpoints), peer.delivered,
                tuple(len(turn.marks) for turn in call.performance.turns.values()))

    async def wait(ready, idle=RESPONSE_IDLE_SECONDS):
        return await wait_progress(ready, progress, call.stop, hard, idle)

    if not await wait(lambda: peer.checkpoints and (call.recording_mode == "disabled" or
                       (call.consent == "granted" and call.consent_prompt_played))):
        return "opening_unconfirmed"
    await asyncio.sleep(OPENING_GUARD_SECONDS)
    previous_floor = None
    phases = {"thinking": ("gemini_started", "gemini_first_token"), "synthesis": ("tts_started", "tts_first_audio")}
    for index, turn in enumerate(case["turns"]):
        trigger = turn.get("trigger", "reply")
        target = None
        phase_met = True
        if previous_floor is not None:
            def phase():
                for key, voice_turn in call.performance.turns.items():
                    if key <= previous_floor:
                        continue
                    if trigger == "reply" and voice_turn.outcome == "completed":
                        return key
                    if trigger == "playback" and key in peer.first_played and voice_turn.outcome == "active":
                        return key
                    if trigger in phases:
                        before, after = phases[trigger]
                        if before in voice_turn.marks and after not in voice_turn.marks:
                            return key
                return None

            target = await wait(phase)
            if not target:
                peer.log("fixture_not_sent", index=index, trigger=trigger, reason="trigger_unobserved")
                return "trigger_unobserved" if not call.stop.is_set() else "pipeline_stopped"
            if trigger != "reply":
                delay = turn.get("offset_ms", 0) / 1000
                if time.monotonic() + delay >= hard:
                    return "insufficient_fixture_time"
                await asyncio.sleep(delay)
                voice_turn = call.performance.turns[target]
                if trigger == "playback":
                    phase_met = (voice_turn.outcome == "active" and peer.last_turn_played == target
                                 and peer.active_play_until + 45 >= peer.ms())
                else:
                    phase_met = phases[trigger][1] not in voice_turn.marks
                if not phase_met:
                    peer.log("fixture_not_sent", index=index, trigger=trigger, reason="phase_ended_before_offset")
                    return "trigger_unobserved"
        key = fixture_key(case["id"], index)
        entry = manifest["entries"][key]
        pcm = read_wav(directory / entry["file"])
        floor = max(call.performance.turns, default=0)
        if call.stop.is_set():
            return "pipeline_stopped"
        if time.monotonic() + len(pcm) / 2 / RATE + 1.5 >= hard:
            return "insufficient_fixture_time"
        first_frame = peer.delivered
        frame_count = (entry["samples"] + FRAME - 1) // FRAME
        source_ms = peer.enqueue_speech(pcm)
        peer.log("fixture_start", fixture=key, index=index, trigger=trigger, phase_met=phase_met,
                 target_turn=target, requested_offset_ms=turn.get("offset_ms"), assistive=turn.get("assistive", False),
                 model_floor=floor, first_sample_ms=source_ms + entry["speech_start_sample"] * 1000 / RATE,
                 last_sample_ms=source_ms + entry["speech_end_sample"] * 1000 / RATE)
        delivered = await wait(lambda: peer.delivered >= first_frame + frame_count, idle=3)
        peer.log("fixture_delivery", fixture=key, sent_frames=peer.delivered - first_frame, planned_frames=frame_count)
        if not delivered:
            return "fixture_incomplete"
        if not turn.get("assistive"):
            previous_floor = floor
    return "completed" if await wait(lambda: any(
        key > (previous_floor or 0) and turn.outcome == "completed"
        for key, turn in call.performance.turns.items()
    )) else "last_reply_unconfirmed"
