"""Replay one operator-authorized microphone clip through the existing STT settings."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from hashlib import sha256

from deepgram.listen.v1.types import ListenV1Error, ListenV1Results
from deepgram.listen.v1.socket_client import AsyncV1SocketClient
from pipecat.audio import g711

from app.config import TELEPHONY_SAMPLE_RATE
from app.voice.audio_quality import InboundAudioLevels
from app.voice.pipeline import ConversationDeepgramSTT
from app.voice.sana_audio_upload import MAX_UPLOAD_SECONDS

MAX_TAKES = 10
MAX_SECONDS = MAX_UPLOAD_SECONDS
MAX_BATCH_SECONDS = 150
PACKET_BYTES = TELEPHONY_SAMPLE_RATE // 50
MAX_RESULTS = 1024
ESTIMATED_USD = "0.03"  # 2.5 audio minutes at the repository's US$0.0092 estimate.
logger = logging.getLogger(__name__)


async def recognize_clip(
    stt: ConversationDeepgramSTT, clip: bytes, emit: Callable[[dict], Awaitable[None]],
) -> tuple[bytes, dict]:
    if not 0 < len(clip) <= MAX_SECONDS * TELEPHONY_SAMPLE_RATE:
        raise ValueError("Invalid duration for an STT clip")
    expected_pcm = g711.ulaw_to_pcm(clip)
    packets = [clip[offset:offset + PACKET_BYTES] for offset in range(0, len(clip), PACKET_BYTES)]
    forwarded = bytearray()
    levels = InboundAudioLevels()
    loop = asyncio.get_running_loop()
    first_voice = last_voice = first_interim = last_final = None
    readable_results = 0
    forwarded_packets = 0

    options = stt._build_connect_kwargs()
    # Pipecat normally populates the sample rate from the pipeline StartFrame.
    options["sample_rate"] = str(TELEPHONY_SAMPLE_RATE)
    async def receive_results(connection: AsyncV1SocketClient):
        nonlocal first_interim, last_final, readable_results
        async for event in connection:
            if isinstance(event, ListenV1Error):
                raise RuntimeError("Deepgram returned a stream error")
            if not isinstance(event, ListenV1Results) or not event.channel or not event.channel.alternatives:
                continue
            readable_results += 1
            if readable_results > MAX_RESULTS:
                raise RuntimeError("Deepgram exceeded the diagnostic result limit")
            received_at = loop.time()
            best = event.channel.alternatives[0]
            if best.transcript.strip():
                if event.is_final:
                    last_final = received_at
                elif first_interim is None:
                    first_interim = received_at
            await emit({
                "event": "result", "text": best.transcript, "is_final": bool(event.is_final),
                "speech_final": bool(event.speech_final), "start_ms": event.start * 1000,
                "duration_ms": event.duration * 1000,
                "words": [{"word": word.word, "confidence": word.confidence,
                           "start_ms": word.start * 1000, "end_ms": word.end * 1000}
                          for word in (best.words or [])],
            })

    failure = None
    try:
        async with asyncio.timeout(len(clip) / TELEPHONY_SAMPLE_RATE + 8), stt._client.listen.v1.connect(**options) as connection:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(receive_results(connection))
                replay_start = loop.time()
                for packet in packets:
                    pcm = g711.ulaw_to_pcm(packet)
                    sent_at = loop.time()
                    await connection.send_media(pcm)
                    forwarded.extend(pcm)
                    forwarded_packets += 1
                    previously_active = levels.active_samples
                    levels.observe(pcm)
                    if levels.active_samples > previously_active:
                        if first_voice is None:
                            first_voice = sent_at
                        last_voice = sent_at + len(packet) / TELEPHONY_SAMPLE_RATE
                    # Anchor to the media clock so scheduling jitter does not build up across long clips.
                    played_seconds = len(forwarded) / (2 * TELEPHONY_SAMPLE_RATE)
                    await asyncio.sleep(max(0, replay_start + played_seconds - loop.time()))
                await connection.send_close_stream()
    except Exception as exc:
        logger.warning("Sana STT diagnostic stream ended early (%s)", type(exc).__name__)
        failure = "Deepgram did not finish this replay. The diagnostic shows the packets sent before it stopped."

    def elapsed(begin: float | None, end: float | None) -> float | None:
        return round((end - begin) * 1000, 1) if begin is not None and end is not None else None

    actual = bytes(forwarded)
    return actual, {
        "event": "complete", "sample_rate": TELEPHONY_SAMPLE_RATE,
        "duration_ms": len(clip) * 1000 / TELEPHONY_SAMPLE_RATE,
        "received_packets": len(packets), "forwarded_packets": forwarded_packets,
        "dropped_packets": len(packets) - forwarded_packets,
        "expected_pcm_sha256": sha256(expected_pcm).hexdigest(), "sdk_pcm_sha256": sha256(actual).hexdigest(),
        "pcm_matches": actual == expected_pcm, "levels": levels.public(), "failure": failure,
        "first_interim_ms": elapsed(first_voice, first_interim), "last_final_ms": elapsed(last_voice, last_final),
    }
