"""Replay a recorded or synthetic voice reply through a web call and print what Arjun heard and decided.

Run from ``backend`` with both local servers up. This uses provider quota and places no phone call.

    python -m benchmarks.web_call_replay --name "Asha Raman" --audio ../test_audio/yes-asha.m4a
    python -m benchmarks.web_call_replay --name "Asha Raman" --say "Yeah, Asha here." --noise-dbfs -48
"""

from __future__ import annotations

import argparse
import asyncio
import audioop
import json
import random
import subprocess
import time
from pathlib import Path

import httpx
from websockets.asyncio.client import connect

from app.config import TELEPHONY_SAMPLE_RATE, Settings, get_settings
from app.voice.deepgram_speech import FluxSpeech
from app.voice.storage import ConversationStore

PACKET_BYTES = 160
PACKET_SECONDS = PACKET_BYTES / TELEPHONY_SAMPLE_RATE
SILENCE = b"\xff" * PACKET_BYTES
SHOWN = {"prompt_played", "provider_final", "identity_review", "gate_decision"}


def decode_recording(settings: Settings, path: Path) -> bytes:
    """Convert any recording FFmpeg can read into 8 kHz mono 16-bit PCM."""
    result = subprocess.run(
        [settings.ffmpeg_path, "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(TELEPHONY_SAMPLE_RATE),
         "-f", "s16le", "pipe:1"], capture_output=True, check=True, timeout=60)
    if not result.stdout:
        raise ValueError(f"{path} contains no audio.")
    return result.stdout


async def synthesize(settings: Settings, text: str, voice: str) -> bytes:
    async with FluxSpeech(settings) as flux:
        return b"".join([packet async for packet in flux.stream(voice, text)])


def room_noise(packets: int, dbfs: float, seed: int = 7) -> list[bytes]:
    """White noise at the given level with an occasional click, like a laptop microphone in a room."""
    generator = random.Random(seed)
    amplitude = 32768 * 10 ** (dbfs / 20) * 3 ** .5
    noise = []
    for index in range(packets):
        samples = [int(generator.uniform(-amplitude, amplitude)) for _ in range(PACKET_BYTES)]
        if index % 23 == 11:
            samples[40:60] = [generator.choice((-9000, 9000)) for _ in range(20)]
        noise.append(b"".join(sample.to_bytes(2, "little", signed=True) for sample in samples))
    return noise


def packets_from(pcm: bytes) -> list[bytes]:
    return [pcm[index:index + 2 * PACKET_BYTES].ljust(2 * PACKET_BYTES, b"\x00")
            for index in range(0, len(pcm), 2 * PACKET_BYTES)]


async def replay(args: argparse.Namespace) -> None:
    settings = get_settings()
    token = settings.conversation_operator_token
    if not token:
        raise SystemExit("Set CONVERSATION_OPERATOR_TOKEN in backend/.env.")
    pcm = decode_recording(settings, args.audio) if args.audio else await synthesize(settings, args.say, args.voice)
    reply = packets_from(pcm)
    noise = room_noise(4000, args.noise_dbfs) if args.noise_dbfs is not None else None
    print(f"reply audio {len(reply) * PACKET_SECONDS:.1f}s" + (f", room noise {args.noise_dbfs} dBFS" if noise else ""))

    origin = f"http://{args.dashboard}"
    login = httpx.post(f"{origin}/api/operator/session", headers={
        "Origin": origin, "X-AiraLexo-Request": "dashboard", "Authorization": "Bearer " + token.get_secret_value()})
    login.raise_for_status()
    cookie = login.headers["set-cookie"].split(";")[0]
    application = {"candidate_name": args.name, "role": args.role, "target_duration_seconds": 120,
                   "job_description": f"Screen for the {args.role} role.",
                   "resume_text": f"{args.name}\nFour years of full stack development with Python and React."}

    async with connect(f"ws://{args.dashboard}/api/voice-lab/sana/microphone",
                       additional_headers={"Origin": origin, "Cookie": cookie}) as socket:
        engine = {key: value for key, value in (("stt", args.stt), ("llm_model", args.llm), ("voice", args.arjun_voice))
                  if value}
        await socket.send(json.dumps({"mode": "web_call", "application": application, "engine": engine or None}))
        state = {"stream": "", "queue": [], "sent": 0, "spoken": False}

        async def microphone() -> None:
            while True:
                if state["stream"]:
                    speech = state["queue"].pop(0) if state["queue"] else None
                    background = noise[state["sent"] % len(noise)] if noise else None
                    pcm_packet = (audioop.add(speech, background, 2) if speech and background
                                  else speech or background)
                    await socket.send(audioop.lin2ulaw(pcm_packet, 2) if pcm_packet else SILENCE)
                    state["sent"] += 1
                await asyncio.sleep(PACKET_SECONDS)

        async def acknowledge(name: str, delay: float) -> None:
            await asyncio.sleep(delay)
            await socket.send(json.dumps({"streamId": state["stream"], "event": "playedStream", "name": name}))

        pump = asyncio.create_task(microphone())
        tasks, started, seen, last, ended, decided_at = [], time.monotonic(), 0, None, False, None
        try:
            async for raw in socket:
                event = json.loads(raw)
                kind = event.get("event")
                if kind == "ready":
                    state["stream"] = event["streamId"]
                elif kind == "error":
                    raise SystemExit(event["message"])
                elif kind == "checkpoint":
                    if not state["spoken"]:
                        # The candidate starts answering as the question ends.
                        state["spoken"] = True
                        state["queue"].extend(reply)
                    tasks.append(asyncio.create_task(acknowledge(event["name"], args.playback_delay)))
                elif kind == "clearAudio":
                    await socket.send(json.dumps({"streamId": state["stream"], "event": "clearedAudio", "sequenceNumber": 1}))
                elif kind == "interviewStatus":
                    last = event
                    audit = event.get("speech_audit", [])
                    for item in audit[seen:]:
                        if item["event"] in SHOWN and (item.get("text") or item.get("decision")):
                            outcome = " ".join(filter(None, (item.get("decision"), item.get("reason"))))
                            print(f"  {item['elapsed_ms'] / 1000:6.1f}s {item['event']:16} {item.get('text') or ''}"
                                  + (f"  -> {outcome}" if outcome else ""))
                    seen = len(audit)
                    if decided_at is None and event.get("identity") not in (None, "pending"):
                        decided_at = time.monotonic()
                elapsed = time.monotonic() - started
                if not ended and (elapsed > args.seconds or (decided_at and time.monotonic() - decided_at > args.after_decision)):
                    ended = True
                    await socket.send(json.dumps({"streamId": state["stream"], "event": "endCall"}))
        finally:
            pump.cancel()
            for task in tasks:
                task.cancel()
    if not last:
        raise SystemExit("The call ended before any status arrived.")
    print({key: last.get(key) for key in ("phase", "identity", "participation", "error")})
    if not args.keep and last.get("call_id"):
        ConversationStore(settings).delete(last["call_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Candidate name Arjun asks for.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path, help="Recording of the reply (any format FFmpeg reads).")
    source.add_argument("--say", help="Reply text to synthesize instead of a recording.")
    parser.add_argument("--voice", default="flux-meena-en", help="Deepgram voice for --say.")
    parser.add_argument("--role", default="Full Stack Developer")
    parser.add_argument("--stt", help="Speech-to-text option id, for example gemini:gemini-transcribe-live-1.")
    parser.add_argument("--llm", help="Language model option id, for example gemini-3.5-flash.")
    parser.add_argument("--arjun-voice", help="Arjun's voice option id, for example flux-naveen-en.")
    parser.add_argument("--noise-dbfs", type=float, help="Add room noise at this level, for example -48.")
    parser.add_argument("--playback-delay", type=float, default=.1, help="Seconds before playback is acknowledged.")
    parser.add_argument("--seconds", type=float, default=30, help="Longest call to run.")
    parser.add_argument("--after-decision", type=float, default=6, help="Seconds to keep listening after identity is decided.")
    parser.add_argument("--dashboard", default="localhost:5180", help="Host and port of the local dashboard.")
    parser.add_argument("--keep", action="store_true", help="Keep the call in interview history.")
    asyncio.run(replay(parser.parse_args()))


if __name__ == "__main__":
    main()
