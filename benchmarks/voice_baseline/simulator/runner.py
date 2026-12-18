"""Execute scripted scenarios through the real Plivo media WebSocket handler."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
from fastapi import WebSocket
from plivo.utils.signature_v3 import get_signature_v3
from pydantic import SecretStr

from app.api.conversations import MEDIA, Conversations, plivo_media
from app.voice.session import ConversationRequest
from app.voice.interview import ROLE_TOPICS, InterviewRequest, InterviewState, interview_report

from .fixtures import RATE, fixture_key, read_wav, write_wav
from .media import NETWORKS, MediaPeer
from .planning import Meter
from .probe import Evidence, observe

SIM_NUMBER = "+919000000001"
SIM_TOKEN = "local-only-phase-3d-plivo-simulator"


class LocalConversations(Conversations):
    async def _finalize(self, call):
        # Post-call extraction is a separate production request. Voice, recording,
        # raw transcript, and metadata use the actual application components.
        if call.interview:
            call.interview_report = interview_report(call)
        await self.store.save_async(call)
        self.store.release_pending()
        self.active = None
        call.audio.clear()


def local_call(settings, sandbox: Path, scenario: dict):
    local = settings.model_copy(update={
        "live_calls_enabled": False, "plivo_auth_id": None, "plivo_auth_token": SecretStr(SIM_TOKEN),
        "plivo_from_number": "", "public_base_url": "https://voice-baseline.invalid",
        "public_ws_url": "wss://voice-baseline.invalid", "test_call_allowlist": SIM_NUMBER,
        "authorized_recipients_db": sandbox / "recipients.sqlite3", "recordings_dir": sandbox / "store",
        "conversation_operator_token": SecretStr("local-isolated-voice-baseline-operator-only"),
    })

    def deny_http(_request):
        raise RuntimeError("The simulator cannot contact any telephony HTTP endpoint")

    manager = LocalConversations(local, httpx.MockTransport(deny_http))
    recipient, = manager.recipients.list()
    if recipient.number != SIM_NUMBER or manager.store.is_opted_out(SIM_NUMBER):
        raise RuntimeError("The synthetic recipient must be isolated from production records")
    mode = scenario.get("recording_mode", "prior_consent")
    if mode == "prior_consent":
        if not local.recording_enabled:
            raise ValueError("Production recording configuration must allow the authorized benchmark artifacts")
        manager.recipients.record_prior_consent(recipient.id, "Phase 3D synthetic recordings and transcripts")
    body = ConversationRequest(to=SIM_NUMBER, language=scenario["language"], recording_mode=mode,
                               recognition_profile=scenario.get("recognition_profile"),
                               max_duration_seconds=max(30, scenario["limit_seconds"]))
    if application := scenario.get("interview"):
        synthetic = InterviewRequest(**application, to=SIM_NUMBER, contact_authorized=True, recording_mode=mode)
        target = synthetic.target_duration_seconds or 600
        topics = (local.sana_roles.get(synthetic.role) or scenario["role_topics"]
                  if scenario.get("adaptive_interview") else ROLE_TOPICS[synthetic.role])
        state = InterviewState(synthetic, local.sana_organization, tuple(topics), target)
        body = body.model_copy(update={"agent_name": "Sana", "recognition_profile": "indian_english"})
        call = manager.reserve(body, interview=state)
    else:
        call = manager.reserve(body)
    call.call_uuid = str(uuid4())
    call.provider_finished = True  # The synthetic provider has no call to terminate.
    call.stamp("answered")
    return manager, call


async def wait_for(predicate: Callable[[], object], stop: asyncio.Event, seconds: float):
    until = time.monotonic() + seconds
    while not stop.is_set() and time.monotonic() < until:
        if result := predicate():
            return result
        await asyncio.sleep(.01)
    return None


async def script(case: dict, peer: MediaPeer, call, directory: Path, manifest: dict, seconds: float) -> str:
    opening = await wait_for(lambda: peer.checkpoints and (
        call.consent == "granted" or call.recording_mode != "prior_consent"
    ), call.stop, min(seconds, 24))
    if not opening:
        return "opening_unconfirmed"
    previous_floor: int | None = None
    for index, turn in enumerate(case["turns"]):
        trigger = turn.get("trigger", "reply")
        target_turn = None
        target_ms = None
        if previous_floor is not None:
            if trigger == "playback":
                target_turn = await wait_for(lambda: next((i for i in peer.first_played if i > previous_floor), None),
                                             call.stop, 18)
                if target_turn is not None:
                    target_ms = peer.first_played[target_turn] + turn["offset_ms"]
            elif trigger in {"thinking", "synthesis"}:
                before, after = (("gemini_started", "gemini_first_token") if trigger == "thinking"
                                 else ("tts_started", "tts_first_audio"))
                target_turn = await wait_for(lambda: next((i for i, item in call.performance.turns.items()
                    if i > previous_floor and before in item.marks and after not in item.marks), None), call.stop, 12)
                if target_turn is not None:
                    target_ms = (call.performance.turns[target_turn].marks[before] - peer.epoch) / 1e6 + turn["offset_ms"]
            else:
                target_turn = await wait_for(lambda: next((i for i, item in call.performance.turns.items()
                    if i > previous_floor and item.outcome == "completed"), None), call.stop, 19)
            if target_ms is not None:
                await asyncio.sleep(max(0, target_ms - peer.ms()) / 1000)
        if call.stop.is_set():
            return "pipeline_stopped"
        phase_met = target_turn is not None if previous_floor is not None else True
        if trigger == "playback":
            phase_met = phase_met and peer.last_turn_played == target_turn and peer.active_play_until + 30 >= peer.ms()
        elif trigger in {"thinking", "synthesis"} and target_turn is not None:
            phase_met = ("gemini_first_token" if trigger == "thinking" else "tts_first_audio") not in call.performance.turns[target_turn].marks
        key = fixture_key(case["id"], index)
        entry = manifest["entries"][key]
        floor = max(call.performance.turns, default=0)
        source_ms = peer.enqueue_speech(read_wav(directory / entry["file"]))
        peer.log("fixture_start", fixture=key, index=index, trigger=trigger, requested_offset_ms=turn.get("offset_ms"),
                 target_turn=target_turn, phase_met=phase_met, assistive=turn.get("assistive", False), model_floor=floor,
                 first_sample_ms=source_ms + entry["speech_start_sample"] * 1000 / RATE,
                 last_sample_ms=source_ms + entry["speech_end_sample"] * 1000 / RATE)
        if not turn.get("assistive"):
            previous_floor = floor
        await asyncio.sleep(entry["samples"] / RATE + .06)

    completed = await wait_for(lambda: any(i > (previous_floor or 0) and item.outcome == "completed"
                                        for i, item in call.performance.turns.items()), call.stop, 20)
    return "completed" if completed else "last_reply_unconfirmed"


@contextlib.contextmanager
def no_service_probe(_):
    """Use only in offline tests whose provider fixtures are installed separately."""
    yield


async def execute(settings, case: dict, network: str, seed: int, seconds: float, scratch: Path, fixtures: Path,
                  manifest: dict, meter: Meter, *, hook=observe, scheduler=script, peer_type=MediaPeer):
    manager, call = local_call(settings, scratch, case)
    stream = str(uuid4())
    peer = peer_type(stream, call.performance.epoch, NETWORKS[network], seed, lambda: call.can_retain_transcript)
    evidence = Evidence(call, peer, meter)
    path = f"{MEDIA}/{call.id}"
    nonce = uuid4().hex
    canonical = manager.settings.public_ws_url + path
    signature = get_signature_v3(SIM_TOKEN, canonical, nonce)
    scope = {"type": "websocket", "query_string": b"", "path": path, "headers": [
        (b"x-plivo-signature-v3-nonce", nonce.encode()), (b"x-plivo-signature-v3", signature),
    ], "app": SimpleNamespace(state=SimpleNamespace(conversations=manager))}
    socket = WebSocket(scope, peer.inbox.get, peer.send)
    await peer.inbox.put({"type": "websocket.connect"})
    await peer.event({"event": "connected"})
    await peer.event({"event": "start", "start": {"streamId": stream, "callId": call.call_uuid,
                                                  "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": RATE}}})
    with hook(evidence):
        route = asyncio.create_task(plivo_media(socket, call.id))
        inbound = asyncio.create_task(peer.caller())
        tasks = [inbound, asyncio.create_task(peer.playout())]
        job = asyncio.create_task(scheduler(case, peer, call, fixtures, manifest, seconds))
        outcome = "scenario_timeout"
        cancelled = False
        try:
            done, _ = await asyncio.wait([job, route, *tasks], timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
            if job in done:
                outcome = job.result()
            elif route in done:
                route.result()
                outcome = "pipeline_stopped"
            elif done:
                for task in done:
                    task.result()
                outcome = "media_peer_stopped"
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            try:
                job.cancel()
                inbound.cancel()
                await asyncio.gather(job, inbound, return_exceptions=True)
                if not cancelled and not route.done():
                    await peer.event({"event": "stop", "streamId": stream})
                    try:
                        await asyncio.wait_for(asyncio.shield(route), 18)
                    except TimeoutError:
                        outcome = "simulator_cleanup_timeout"
            finally:
                peer.closed.set()
                for task in (route, *tasks):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(route, *tasks, return_exceptions=True)
    return call, peer, evidence, manager, outcome


def save_media(manager, call, peer: MediaPeer, folder: Path, transcript_path: Path) -> dict:
    if not call.can_retain_transcript or call.consent != "granted":
        return {}
    files = {}
    if mp3 := manager.store.file(call.id, "conversation.mp3"):
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mp3, folder / "stereo.mp3")
        files["stereo"] = str(folder / "stereo.mp3")
        for i, label in enumerate(("customer", "assistant")):
            output = folder / (label + ".mp3")
            subprocess.run([manager.settings.ffmpeg_path, "-nostdin", "-v", "error", "-y", "-i", str(mp3),
                            "-af", f"pan=mono|c0=c{i}", "-codec:a", "libmp3lame", str(output)],
                           check=True, capture_output=True, timeout=30)
            files[label] = str(output)
        if peer.played_audio:
            origin = peer.played_audio[0][0]
            end = max(offset - origin + len(audio) // 2 for offset, audio in peer.played_audio)
            pcm = bytearray(end * 2)
            for offset, audio in peer.played_audio:
                start = (offset - origin) * 2
                pcm[start:start + len(audio)] = audio
            wav = folder / "simulated-assistant.wav"
            write_wav(wav, pcm)
            files["simulated_assistant"] = str(wav)
    if transcript := manager.store.file(call.id, "transcript.json"):
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(transcript, transcript_path)
        files["transcript"] = str(transcript_path)
    return files
