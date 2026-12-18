"""Replay controlled interruption decisions and Plivo writes without contacting providers."""

from __future__ import annotations

import asyncio
import json
import random
from math import ceil
from statistics import median
from time import perf_counter_ns

from pipecat.frames.frames import InterimTranscriptionFrame, VADUserStartedSpeakingFrame

from app.voice.pipeline import CallerTurnStart, TrackedPlivoSerializer
from app.voice.playback import MEDIA_WRITE, MediaWrite, PlivoWrites
from app.voice.session import Conversation, ConversationRequest

AUDIO = json.dumps({"event": "playAudio", "media": {"payload": "/w=="}})


class SyntheticSocket:
    def __init__(self, delay: float):
        self.frames: list[str] = []
        self.delay = delay

    async def send_text(self, raw: str):
        await self.send_json(json.loads(raw))

    async def send_json(self, packet: dict):
        await asyncio.sleep(self.delay)
        self.frames.append(packet["event"])


async def sample(audio_playing: bool, generation_delay: float, writer_delay: float) -> dict:
    call = Conversation(ConversationRequest(to="+919000000001"), 180, False, False)
    call.start("synthetic-stream")
    turn = call.performance.begin()
    codec = TrackedPlivoSerializer(call)
    socket = SyntheticSocket(writer_delay)
    writer = PlivoWrites(socket, codec)
    if audio_playing:
        await writer.send_text(AUDIO)
    actor = CallerTurnStart(call, writer)

    @actor.event_handler("on_user_turn_started")
    async def accepted(*_):
        writer.interrupt()

    started = perf_counter_ns()
    await actor.process_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
    await actor.process_frame(InterimTranscriptionFrame("Wait", "synthetic", "fixture"))
    await asyncio.sleep(generation_delay)
    await actor.process_frame(InterimTranscriptionFrame("Wait why", "synthetic", "fixture"))
    if audio_playing:
        if writer.clear_task:
            await writer.clear_task
        previous = MEDIA_WRITE.set(MediaWrite(turn.generation))
        try:
            await writer.send_text(AUDIO)
        finally:
            MEDIA_WRITE.reset(previous)
    marks = call.performance.barge_ins[0] if call.performance.barge_ins else {}
    return {
        "mode": "playing" if audio_playing else "thinking",
        "vad_to_accept_ms": (marks["interrupt_accepted"] - started) / 1e6 if marks else None,
        "vad_to_clear_ms": (marks["clear_written"] - started) / 1e6 if "clear_written" in marks else None,
        "estimated_onset_to_clear_ms": (marks["clear_written"] - marks["estimated_onset"]) / 1e6 if "clear_written" in marks else None,
        "inference_cancelled": turn.outcome == "cancelled",
        "stale_after_clear": socket.frames == ["playAudio", "clearAudio", "playAudio"],
    }


def summary(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"n": len(values), "median": round(median(values), 2), "p95": round(sorted(values)[ceil(len(values) * .95) - 1], 2)}


async def main():
    rng = random.Random(1729)
    rows = [await sample(index % 2 == 0, rng.uniform(.035, .17), rng.uniform(.002, .018)) for index in range(16)]
    for mode in ("playing", "thinking"):
        group = [row for row in rows if row["mode"] == mode]
        metrics = {key: summary([row[key] for row in group if row[key] is not None])
                   for key in ("vad_to_accept_ms", "vad_to_clear_ms", "estimated_onset_to_clear_ms")}
        print(json.dumps({"mode": mode, "samples": len(group), "cancellations": sum(row["inference_cancelled"] for row in group),
                          "stale_writes": sum(row["stale_after_clear"] for row in group), **metrics}))


if __name__ == "__main__":
    asyncio.run(main())
