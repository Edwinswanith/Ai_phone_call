"""Phase 2 tests use signed local fixtures and synthetic audio."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
import socket
import struct
import subprocess
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Event
from types import SimpleNamespace
from xml.etree.ElementTree import fromstring

import httpx
import pytest
from fastapi.testclient import TestClient
from plivo.utils.signature_v3 import construct_get_url, construct_post_url, get_signature_v3
from starlette.websockets import WebSocketDisconnect

from app.main import create_app
from app.telephony.base import ConnectionCheck, VerificationState
from app.voice.controls import caller_action
from app.voice.extraction import extract
from app.voice.session import Conversation, ConversationRequest
from app.voice.storage import ConversationStore
from tests.conftest import ALLOWED, AUTH_TOKEN, make_settings, plivo_accepted

ORIGIN = "https://example.com"
WS_ORIGIN = "wss://example.com"
ADMIN = "test-operator-token-over-thirty-two-characters"
HEADERS = {"Authorization": f"Bearer {ADMIN}", "Idempotency-Key": "phase2-test-key"}
CALL_UUID = "2e65ac57-2d53-4d34-be8d-02bdfe47b5dd"
STREAM_ID = "c9d27294-24d7-43c0-9172-35ac0814675a"


@pytest.fixture(autouse=True)
def block_external_dns(monkeypatch):
    resolve = socket.getaddrinfo

    def local_only(host, *args, **kwargs):
        if host not in (None, "localhost", "127.0.0.1", "::1"):
            raise AssertionError("External network access attempted during voice tests")
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", local_only)


@pytest.fixture
def phase2(tmp_path):
    return make_settings(
        ai_conversation_enabled=True, media_routing_approved=True, conversation_operator_token=ADMIN,
        public_base_url=ORIGIN, public_ws_url=WS_ORIGIN, deepgram_api_key="test-deepgram",
        gemini_api_key="test-gemini", gemini_model="gemini-3.5-flash",
        recordings_dir=tmp_path,
        recording_enabled=True, transcript_retention_enabled=True,
    )


def provider_response(request):
    if request.url.host == "example.com":
        return httpx.Response(204, headers={"X-AiraLexo-Callback-Probe": request.url.path.rsplit("/", 1)[-1]})
    if request.method == "GET" and request.url.host == "generativelanguage.googleapis.com":
        return httpx.Response(200, json={"supportedGenerationMethods": ["generateContent"]})
    if request.method == "DELETE":
        return httpx.Response(204)
    if request.method == "GET" and request.url.path.endswith("/Call/"):
        return httpx.Response(200, json={"calls": []})
    if request.method == "GET" and "/Call/" in request.url.path:
        return httpx.Response(404)
    if request.url.host == "generativelanguage.googleapis.com":
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
            "customer_name": None, "customer_requirement": "A Tamil conversation", "preferred_language": "Tamil",
            "customer_interested": None, "callback_required": None, "callback_date": None,
            "callback_time": None, "do_not_call": None, "task_completed": None,
            "conversation_summary": "The caller requested Tamil.",
        })}]}}]})
    return plivo_accepted(request)


@pytest.fixture
def conversation_client(phase2, provider, monkeypatch):
    async def voice_checks(_settings):
        return (ConnectionCheck(VerificationState.VERIFIED, "STT test passed."),
                ConnectionCheck(VerificationState.VERIFIED, "TTS test passed."))

    monkeypatch.setattr("app.api.conversations.verify_deepgram", voice_checks)
    provider.handler = provider_response
    app = create_app(settings=phase2, http_transport=provider.transport())
    with TestClient(app) as client:
        assert client.get("/api/conversations/model", headers=HEADERS).json()["verified"]
        assert client.post("/api/conversations/verify", headers=HEADERS).json()["ready"]
        yield client, app


def signed(path, fields=None):
    nonce = "plivo-fixture-nonce"
    canonical = construct_get_url(WS_ORIGIN + path, {}) if fields is None else construct_post_url(ORIGIN + path, fields)
    return {
        "X-Plivo-Signature-V3-Nonce": nonce,
        "X-Plivo-Signature-V3": get_signature_v3(AUTH_TOKEN, canonical.decode(), nonce).decode(),
    }


def test_native_barge_in_cancels_thinking_and_playback_with_complete_turns(conversation_client, monkeypatch, capsys):
    from pipecat.frames.frames import (
        InputAudioRawFrame, InterimTranscriptionFrame, LLMContextFrame, LLMFullResponseEndFrame,
        LLMFullResponseStartFrame, LLMTextFrame, TranscriptionFrame, TTSAudioRawFrame,
        VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame,
    )
    from pipecat.processors.frame_processor import FrameProcessor
    from app.voice import pipeline

    utterances = iter([
        ["What are the options?"], ["Can you give me a long list?"], ["Wait,", "why did you call me?"],
        ["Wait, அதெல்லாம் வேண்டாம்.", "இந்த call எதுக்கு?"],
        ["What can you do?"], ["Can you send me a message?"], ["No, Friday, not Thursday. What day did I say?"],
    ])
    expected_inputs = [
        "What are the options?", "Can you give me a long list?", "Wait, why did you call me?",
        "Wait, அதெல்லாம் வேண்டாம். இந்த call எதுக்கு?",
        "What can you do?", "Can you send me a message?", "No, Friday, not Thursday. What day did I say?",
    ]
    replies = [
        "I called to introduce myself.", "என்னை அறிமுகம் செய்யத்தான் அழைத்தேன்.",
        "I can explain things or help compare options.", "I can help draft a message for you to send.", "You said Friday.",
    ]
    model_started = Event()
    model_cancelled = []
    tts_cancelled = []
    contexts = []
    indefinite = "An outdated list."

    class Recognition(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if not isinstance(frame, InputAudioRawFrame) or not any(frame.audio):
                await self.push_frame(frame, direction)
                return
            segments = next(utterances)
            await self.push_frame(VADUserStartedSpeakingFrame(start_secs=.16))
            await self.push_frame(VADUserStartedSpeakingFrame(start_secs=.16))
            await self.push_frame(InterimTranscriptionFrame("uncommitted interim", "test", "now"))
            await self.push_frame(frame, direction)
            await self.push_frame(VADUserStoppedSpeakingFrame())
            for index, segment in enumerate(segments):
                final = TranscriptionFrame(segment, "test", "now", finalized=index == len(segments) - 1)
                final.interruptible = False
                await self.push_frame(final)
            for _ in range(10):
                await self.push_frame(InputAudioRawFrame(bytes(3200), 8000, 1))

    class Model(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if not isinstance(frame, LLMContextFrame):
                await self.push_frame(frame, direction)
                return
            messages = frame.context.get_messages()
            contexts.append([(message["role"], message["content"]) for message in messages])
            index = len(contexts) - 1
            await self.push_frame(LLMFullResponseStartFrame())
            if index == 0:
                model_started.set()
            else:
                await self.push_frame(LLMTextFrame(indefinite if index == 1 else replies[index - 2]))
                if index == 1:
                    await self.push_frame(LLMTextFrame(" Other"))
            if index < 2:
                try:
                    await asyncio.Future()
                finally:
                    model_cancelled.append(index)
            else:
                await self.push_frame(LLMFullResponseEndFrame())

    class Speech(pipeline.DeepgramFluxTTSService):
        async def run_tts(self, text, context_id):
            sample = 1950 if text == indefinite else 750
            try:
                yield TTSAudioRawFrame(struct.pack("<h", sample) * 2400, 8000, 1, context_id=context_id)
                if text == indefinite:
                    await asyncio.Future()
            finally:
                if text == indefinite:
                    tts_cancelled.append(text)

    monkeypatch.setattr(pipeline, "build_services", lambda settings, call, speech: (
        Recognition(), Model(), Speech(settings, speech, call),
    ))
    client, app = conversation_client
    registry = app.state.authorized_recipients
    assert registry.record_prior_consent(registry.list()[0].id, "synthetic prior consent")
    session = start_call(client, recording_mode="prior_consent")["id"]
    assert callback(client, "answer", session).status_code == 200
    path = f"/ws/telephony/plivo/{session}"
    call = app.state.conversations.get(session)
    with client.websocket_connect(path, headers=signed(path)) as websocket:
        websocket.send_json(start_fields())

        def send_speech():
            payload = base64.b64encode(b"\xd5" * 160).decode()
            websocket.send_json({"event": "media", "media": {"payload": payload}})

        def receive():
            item = websocket.receive()
            assert item["type"] == "websocket.send", json.dumps({
                "diagnostics": call.diagnostics, "end": call.disconnect_reason, "error": call.error,
                "contexts": contexts, "cancelled": model_cancelled, "performance": call.performance.public(),
            }, ensure_ascii=False)
            return json.loads(item["text"])

        def finish_checkpoint(first=None):
            events = [] if first is None else [first]
            while len(events) < 100:
                item = receive()
                events.append(item)
                if item["event"] == "checkpoint":
                    websocket.send_json({"event": "playedStream", "streamId": STREAM_ID, "name": item["name"]})
                    return events
            pytest.fail("No playback checkpoint")

        opening = finish_checkpoint()
        send_speech()
        assert model_started.wait(4)
        send_speech()
        first_audio = receive()
        assert first_audio["event"] == "playAudio"  # No clear while Gemini was thinking.
        send_speech()
        while (item := receive())["event"] == "playAudio":
            pass  # An already-admitted audio write may finish before the clear.
        assert item["event"] == "clearAudio"
        purpose = finish_checkpoint()
        assert all(i["event"] != "clearAudio" for i in purpose)
        assert all(i.get("media", {}).get("payload") != first_audio["media"]["payload"] for i in purpose)

        # The caller continues without a clear acknowledgement. A stale checkpoint
        # and delayed acknowledgement must leave the current reply unaffected.
        websocket.send_json({"event": "playedStream", "streamId": STREAM_ID, "name": opening[-1]["name"]})
        send_speech()
        websocket.send_json({"event": "clearedAudio", "streamId": STREAM_ID, "sequenceNumber": 33})
        finish_checkpoint()
        for _ in range(3):
            send_speech()
            finish_checkpoint()
        websocket.send_json({"event": "stop", "streamId": STREAM_ID})
        assert websocket.receive()["type"] == "websocket.close"

    assert model_cancelled == [0, 1]
    assert tts_cancelled == [indefinite]
    assert [messages[-1] for messages in contexts] == [("user", text) for text in expected_inputs], json.dumps({
        "contexts": contexts, "transcript": [item["text"] for item in call.transcript], "diagnostics": call.diagnostics,
    }, ensure_ascii=False)
    for index, messages in enumerate(contexts):
        assert [text for role, text in messages if role == "assistant"] == replies[:max(index - 2, 0)]
    performance = call.performance.public()
    assert call.consent == "granted"
    assert performance["completed"] == 5 and performance["cancelled"] == 2
    assert performance["latency"]["end_to_end"]["n"] >= 5
    assert call.diagnostics["playback_cleared"] == 1
    assert call.diagnostics["ignored_playback_events"] == 1
    assert not call.diagnostics.get("duplicate_context_frames")
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        deadline = time.monotonic() + 5
        while (not call.finalization_task or not call.finalization_task.done()) and time.monotonic() < deadline:
            time.sleep(.05)
        assert call.recording_status == "mp3_ready"
        file = app.state.conversations.store.file(session, "conversation.mp3")
        decoded = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(file), "-f", "s16le", "-"],
            check=True, capture_output=True,
        )
        stereo = list(struct.iter_unpack("<hh", decoded.stdout))
        assert any(left for left, _ in stereo) and any(right for _, right in stereo)
    with capsys.disabled():
        print("Synthetic pipeline speech-end-to-first-audio", performance["latency"]["end_to_end"])


def start_call(client, **kwargs):
    response = client.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED, **kwargs})
    assert response.status_code == 202, response.text
    return response.json()


@pytest.mark.parametrize("version", ["baseline-v1", "optimized-v1"])
def test_repeated_answers_replay_at_actual_gemini_request(conversation_client, monkeypatch, capsys, version):
    from re import search

    from google.genai.models import AsyncModels
    from google.genai.types import Candidate, Content, GenerateContentResponse, Part
    from pipecat.frames.frames import (
        InputAudioRawFrame, InterimTranscriptionFrame, TranscriptionFrame,
        VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame,
    )
    from pipecat.processors.frame_processor import FrameProcessor
    from app.voice import pipeline

    initial = [
        ["Why did you call me?"],
        ["What’s the weather in January?"],
        ["What’s the weather in Chennai?"],
        ["Why do you keep introducing yourself?", "I asked about", "Chennai weather."],
        ["Forget weather.", "Can you help me with my business?"],
    ]
    rapid = [
        ["So", "you are calling me. What's the purpose of this call?"],
        ["Explain what a bookkeeper does."], ["I prefer mornings."],
        ["No, Friday,", "not Thursday."], ["தமிழ்ல சொல்லுங்க, what's a cash flow report?"],
        ["Let's go back to scheduling."], ["What was the day I mentioned?"],
    ]
    segments = initial + rapid + [["Who are you?"]]
    interrupted = {0, 1, 2, *range(len(initial), len(initial) + len(rapid))}
    early = interrupted - {2}  # Turn C is interrupted with its checkpoint still outstanding.
    incoming = iter(segments)
    captured = []
    requested_instructions = []

    class RecognitionFixture(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if not isinstance(frame, InputAudioRawFrame) or not any(frame.audio):
                await self.push_frame(frame, direction)
                return
            parts = next(incoming)
            await self.push_frame(VADUserStartedSpeakingFrame(start_secs=.16))
            await self.push_frame(InterimTranscriptionFrame(parts[0], "fixture", "now"))
            await self.push_frame(frame, direction)
            await self.push_frame(VADUserStoppedSpeakingFrame())
            for index, text in enumerate(parts):
                # Delayed finalized segments must still adhere to a single endpoint.
                await asyncio.sleep(.04)
                final = TranscriptionFrame(text, "fixture", "now", finalized=index == len(parts) - 1)
                final.interruptible = False
                await self.push_frame(final)
            for _ in range(10):
                await self.push_frame(InputAudioRawFrame(bytes(3200), 8000, 1))

    async def generate(_client, *, model, contents, config):
        index = len(captured)
        conversation = [(item.role, part.text) for item in contents for part in item.parts if part.text]
        captured.append((model, conversation, config.system_instruction))
        requested_instructions.append(pipeline.system_instruction(call.request) + "\n\n" + pipeline.verified_call_state(call))

        async def chunks():
            await asyncio.sleep(.02)
            yield GenerateContentResponse(candidates=[Candidate(content=Content(
                role="model", parts=[Part(text=f"Sample answer for turn {index + 1}.")],
            ))])
            if index in early:
                yield GenerateContentResponse(candidates=[Candidate(content=Content(
                    role="model", parts=[Part(text=" Further output")],
                ))])
                await asyncio.Future()

        return chunks()

    async def speak(_flux, model, text):
        await asyncio.sleep(.012)
        n = search(r"turn (\d+)", text)
        sample = 500 + int(n.group(1)) * 330 if n else 500
        for _ in range(3):
            yield struct.pack("<h", sample) * 800

    monkeypatch.setattr(AsyncModels, "generate_content_stream", generate)
    monkeypatch.setattr(pipeline.FluxSpeech, "stream", speak)
    monkeypatch.setattr(pipeline, "build_services", lambda settings, call, speech: (
        RecognitionFixture(), pipeline.build_gemini(settings, call), pipeline.DeepgramFluxTTSService(settings, speech, call),
    ))
    client, app = conversation_client
    registry = app.state.authorized_recipients
    assert registry.record_prior_consent(registry.list()[0].id, "synthetic prior consent")
    session = start_call(client, recording_mode="prior_consent", prompt_version=version,
                         call_purpose="I'm calling to introduce the voice assistant.")["id"]
    assert callback(client, "answer", session).status_code == 200
    path = f"/ws/telephony/plivo/{session}"
    call = app.state.conversations.get(session)
    with client.websocket_connect(path, headers=signed(path)) as websocket:
        websocket.send_json(start_fields())

        def receive_until(event):
            for _ in range(130):
                message = websocket.receive()
                assert message["type"] == "websocket.send", (call.disconnect_reason, call.error, call.diagnostics)
                packet = json.loads(message["text"])
                if packet["event"] == event:
                    return packet
            pytest.fail(f"Missing {event}")

        def ack(name):
            websocket.send_json({"event": "playedStream", "streamId": STREAM_ID, "name": name})

        ack(receive_until("checkpoint")["name"])
        old_checkpoint = None
        preceding_audio = None
        for index in range(len(segments)):
            payload = base64.b64encode(b"\xd5" * 160).decode()
            websocket.send_json({"event": "media", "media": {"payload": payload}})
            if index - 1 in interrupted:
                receive_until("clearAudio")
                websocket.send_json({"event": "clearedAudio", "streamId": STREAM_ID, "sequenceNumber": 20 + index})
            first_audio = receive_until("playAudio")["media"]["payload"]
            assert preceding_audio != first_audio
            preceding_audio = first_audio
            if index in early:
                continue
            if old_checkpoint is not None:
                ack(old_checkpoint)
                old_checkpoint = None
            name = receive_until("checkpoint")["name"]
            if index in interrupted:
                old_checkpoint = name
            else:
                ack(name)
        websocket.send_json({"event": "stop", "streamId": STREAM_ID})
        assert websocket.receive()["type"] == "websocket.close"
    performance = call.performance.public()
    with capsys.disabled():
        print(json.dumps({"version": version, "latency": performance["latency"],
                          "starts": len(captured), "clears": call.diagnostics.get("playback_cleared", 0),
                          "completed": performance["completed"], "cancelled": performance["cancelled"]}))

    expected = [" ".join(parts) for parts in segments]
    assert len(captured) == len(expected)
    assert [messages[-1] for _, messages, _ in captured] == [("user", text) for text in expected]
    assert performance["cancelled"] == 10 and performance["completed"] == 3 and performance["failed"] == 0
    assert call.diagnostics["ignored_playback_events"] == 1
    assert not call.diagnostics.get("duplicate_context_frames")
    assert call.interruptions == len(interrupted)
    assert call.diagnostics["opening_queued"] == 1
    for index, (model, messages, instructions) in enumerate(captured):
        assert model == "gemini-3.5-flash"
        assert instructions == requested_instructions[index]
        prior = [json.loads(text.split(". ", 1)[1]) for role, text in messages[:-1]
                 if role == "user" and text.startswith("Earlier caller speech for reference only. ")]
        assert [item["caller_speech"] for item in prior] == [expected[i] for i in sorted(interrupted) if i < index]
        assert all(item["request_status"] == "superseded" and item["response_status"] == "interrupted" for item in prior)
        assert [text for role, text in messages if role == "model"] == [
            f"Sample answer for turn {i + 1}." for i in range(index) if i not in interrupted
        ]
    assert call.prompt_fingerprint
    assert all(turn["response"]["generated"] and turn["response"]["sent"] for turn in performance["turns"])
    assert performance["turns"][2]["checkpoint_id"] and not performance["turns"][2]["response"]["playback_confirmed"]
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        deadline = time.monotonic() + 5
        while (not call.finalization_task or not call.finalization_task.done()) and time.monotonic() < deadline:
            time.sleep(.05)
        assert call.recording_status == "mp3_ready"
        file = app.state.conversations.store.file(session, "conversation.mp3")
        decoded = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(file), "-f", "s16le", "-"],
                                 check=True, capture_output=True)
        stereo = list(struct.iter_unpack("<hh", decoded.stdout))
        assert any(left for left, _ in stereo) and any(right for _, right in stereo)


def callback(client, kind, call_id, **kwargs):
    path = f"/api/telephony/plivo/{kind}/{call_id}"
    data = {"CallUUID": CALL_UUID, **kwargs}
    return client.post(path, data=data, headers=signed(path, data))


def start_fields():
    return {
        "event": "start", "start": {
            "callId": CALL_UUID, "streamId": STREAM_ID,
            "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000},
        },
    }


def test_disabled_conversation_never_calls_provider(phase2, provider):
    app = create_app(settings=phase2.model_copy(update={"media_routing_approved": False}), http_transport=provider.transport())
    with TestClient(app) as client:
        response = client.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED})
    assert response.status_code == 503
    assert provider.call_requests() == []


def test_ai_calls_use_registry_exact_match(conversation_client, provider):
    client, _ = conversation_client
    added = client.post("/api/authorized-recipients", headers=HEADERS, json={
        "number": "76543 21098", "consent_confirmed": True,
    })
    assert added.status_code == 201
    # The masked display is identical, but authorization uses the entire number.
    blocked = client.post("/api/calls/conversation", headers=HEADERS, json={"to": "+917659999098"})
    assert blocked.status_code == 403
    assert not provider.call_requests()
    call = start_call(client, to="+917654321098")
    assert provider.json_body()["to"] == "+917654321098"
    assert callback(client, "hangup", call["id"], CallStatus="completed").status_code == 204


@pytest.mark.parametrize("change", ["remove", "opt_out"])
def test_ai_calls_recheck_recipient_after_callback_probe(conversation_client, provider, monkeypatch, change):
    client, app = conversation_client
    registry = app.state.authorized_recipients
    manager = app.state.conversations

    async def change_authorization_during_probe(call, _url):
        if change == "opt_out":
            manager.store.opt_out(ALLOWED)
        else:
            registry.remove(registry.list()[0].id)

    monkeypatch.setattr(manager, "check_answer_url", change_authorization_during_probe)
    response = client.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED})
    assert response.status_code == 403
    assert not provider.call_requests()
    assert client.get("/api/conversations/active", headers=HEADERS).json() is None
    attempt = client.get("/api/conversations", headers=HEADERS).json()[0]
    assert attempt["id"] == response.json()["detail"]["call_id"]
    assert attempt["error_component"] == "Call safety checks"


def test_preflight_requires_operator_and_both_flux_voices(phase2, provider, monkeypatch):
    async def voice_checks(_settings):
        return (ConnectionCheck(VerificationState.VERIFIED, "STT test passed."),
                ConnectionCheck(VerificationState.ERROR, "Tamil Flux returned no audio."))

    monkeypatch.setattr("app.api.conversations.verify_deepgram", voice_checks)
    provider.handler = provider_response
    with TestClient(create_app(settings=phase2, http_transport=provider.transport())) as client:
        assert client.post("/api/conversations/verify").status_code == 401
        result = client.post("/api/conversations/verify", headers=HEADERS).json()
        assert result["ready"] is False
        assert result["providers"]["deepgram_tts"]["detail"] == "Tamil Flux returned no audio."
        cards = {p["id"]: p for p in client.get("/api/providers/status").json()["providers"]}
        assert cards["deepgram_stt"]["verification"] == "verified"
        assert cards["deepgram_tts"]["verification"] == "error"
        response = client.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED, "language": "ta"})
        assert response.status_code == 409
    assert not provider.call_requests()


def test_automatic_recording_requires_independent_consent_before_dialing(conversation_client, provider):
    client, _ = conversation_client
    response = client.post("/api/calls/conversation", headers=HEADERS,
                           json={"to": ALLOWED, "recording_mode": "prior_consent", "recording": True})
    assert response.status_code == 422
    assert "no documented recording consent" in response.json()["detail"]
    assert not provider.call_requests()
    assert client.get("/api/conversations/active", headers=HEADERS).json() is None


def test_outbound_payload_verified_status_answer_xml_and_end(conversation_client, provider):
    client, _ = conversation_client
    call = start_call(client, max_duration_seconds=78)
    assert call["status"] == "accepted"
    assert call["call_uuid"] is None
    session = call["id"]
    payload = provider.json_body()
    assert payload == {
        "from": payload["from"], "to": ALLOWED, "answer_method": "POST", "time_limit": 78, "ring_timeout": 45,
        "answer_url": f"{ORIGIN}/api/telephony/plivo/answer/{session}",
        "ring_url": f"{ORIGIN}/api/telephony/plivo/ring/{session}", "ring_method": "POST",
        "hangup_url": f"{ORIGIN}/api/telephony/plivo/hangup/{session}", "hangup_method": "POST",
    }
    assert callback(client, "ring", session).status_code == 204
    assert client.get(f"/api/conversations/{session}", headers=HEADERS).json()["status"] == "ringing"
    answer = callback(client, "answer", session)
    assert answer.status_code == 200
    xml = fromstring(answer.content)
    stream = xml.find("Stream")
    assert stream is not None and stream.text == f"{WS_ORIGIN}/ws/telephony/plivo/{session}"
    assert stream.attrib["keepCallAlive"] == stream.attrib["bidirectional"] == "true"
    assert stream.attrib["contentType"] == "audio/x-mulaw;rate=8000"
    assert stream.attrib["streamTimeout"] == "78"
    assert client.post(f"/api/conversations/{session}/end").status_code == 401
    assert client.post(f"/api/conversations/{session}/end", headers=HEADERS).json()["status"] == "completed"


def test_signature_and_session_binding(conversation_client):
    client, _ = conversation_client
    session = start_call(client)["id"]
    assert client.post(f"/api/telephony/plivo/answer/{session}", data={"CallUUID": CALL_UUID}).status_code == 403
    assert callback(client, "answer", session).status_code == 200
    path = f"/ws/telephony/plivo/{session}"
    for headers in ({}, signed(path + "changed")):
        with pytest.raises(WebSocketDisconnect) as denied, client.websocket_connect(path, headers=headers):
            pytest.fail("An unauthorized WebSocket was admitted")
        assert denied.value.code == 1008
    with client.websocket_connect(path, headers=signed(path)) as websocket:
        websocket.send_json({"event": "start", "start": {"callId": "different-uuid"}})
        assert websocket.receive()["type"] == "websocket.close"
    assert client.get(f"/api/conversations/{session}", headers=HEADERS).json()["status"] == "failed"


def test_concurrency_shared_rate_limit_and_optout(conversation_client, provider):
    client, app = conversation_client
    session = start_call(client)["id"]
    assert client.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED}).status_code == 409
    assert len(provider.call_requests()) == 1
    assert client.post("/api/calls/test", headers={"Idempotency-Key": "different-key"}, json={"to": ALLOWED}).status_code == 409
    assert callback(client, "hangup", session).status_code == 204
    app.state.conversations.store.opt_out(ALLOWED)
    assert ConversationStore(app.state.conversations.settings).is_opted_out(ALLOWED)
    assert client.post("/api/calls/test", headers={"Idempotency-Key": "different-key"}, json={"to": ALLOWED}).json()["error"]["code"] == "recipient_opted_out"
    assert client.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED}).status_code == 403
    assert len(provider.call_requests()) == 1


def test_uncertain_creation_is_not_retried_and_can_be_resolved(conversation_client, provider):
    client, _ = conversation_client

    def timeout(request):
        if request.method == "POST" and request.url.path.endswith("/Call/"):
            raise httpx.ReadTimeout("fixture", request=request)
        return provider_response(request)

    provider.handler = timeout
    response = client.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED})
    assert response.status_code == 504
    session = response.json()["detail"]["call_id"]
    assert client.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED}).status_code == 409
    assert len(provider.call_requests()) == 1
    assert callback(client, "answer", session).status_code == 200
    assert client.get(f"/api/conversations/{session}", headers=HEADERS).json()["error"] is None
    assert callback(client, "hangup", session).status_code == 204


def test_maximum_duration_cancels_and_finalizes(phase2, provider):
    from app.api.conversations import Conversations

    provider.handler = provider_response
    manager = Conversations(phase2, provider.transport())
    call = manager.reserve(ConversationRequest(to=ALLOWED, max_duration_seconds=30))
    call.bind_call(CALL_UUID)
    call.start(STREAM_ID)
    call.started_monotonic = time.monotonic() - 31
    asyncio.run(manager.deadline(call))
    assert call.stop.is_set()
    assert call.disconnect_reason == "maximum_duration"
    assert manager.active is None
    assert sum(request.method == "DELETE" for request in provider.requests) == 1


def test_disconnect_cleanup_and_private_history(conversation_client):
    client, app = conversation_client
    session = start_call(client)["id"]
    assert callback(client, "answer", session).status_code == 200

    async def pipeline(ws, _manager, call):
        call.consent = "declined"
        call.transcript.append(call.add_text("customer", "வணக்கம்", "final", "ta"))
        await ws.close()

    app.state.conversation_pipeline = pipeline
    path = f"/ws/telephony/plivo/{session}"
    with client.websocket_connect(path, headers=signed(path)) as websocket:
        websocket.send_json(start_fields())
        assert websocket.receive()["type"] == "websocket.close"
    assert app.state.conversations.active is None
    assert client.get("/api/conversations").status_code == 401
    assert client.get(f"/api/conversations/{session}/files/metadata.json").status_code == 401
    assert client.get(f"/api/conversations/{session}/files/transcript.txt", headers=HEADERS).status_code == 404
    assert client.get(f"/api/conversations/{session}/files/%2e%2e%2f.env", headers=HEADERS).status_code == 404
    item = client.get("/api/conversations", headers=HEADERS).json()[0]
    assert item["recording_consent"] == "declined"
    assert item["transcript_status"] == "not_authorized"
    assert "test-gemini" not in json.dumps(item)


def wait_until_released(client):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        if client.get("/api/conversations/active", headers=HEADERS).json() is None:
            return
        time.sleep(0.05)
    pytest.fail("The conversation reservation was not released")


def test_unreachable_answer_url_blocks_dial_and_records_failed_attempt(conversation_client, provider):
    client, _ = conversation_client

    def tunnel_down(request):
        if request.url.host == "example.com":
            return httpx.Response(502)
        return provider_response(request)

    provider.handler = tunnel_down
    rejected = client.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED})
    assert rejected.status_code == 503
    session = rejected.json()["detail"]["call_id"]
    attempt = client.get(f"/api/conversations/{session}", headers=HEADERS).json()
    assert attempt["status"] == "failed"
    assert attempt["error_component"] == "Plivo answer callback"
    assert client.get("/api/conversations", headers=HEADERS).json()[0]["id"] == session
    assert provider.call_requests() == []
    wait_until_released(client)

    provider.handler = provider_response
    result = client.post("/api/calls/conversation", headers=HEADERS | {"Idempotency-Key": "after-tunnel-failure"},
                         json={"to": ALLOWED})
    assert result.status_code == 202
    assert len(provider.call_requests()) == 1


def test_missing_callbacks_reconcile_the_answer_url_failure(conversation_client, provider):
    client, _ = conversation_client

    def completed(request):
        if request.method == "GET" and "/Call/" in request.url.path:
            return httpx.Response(200, json={
                "call_uuid": request.url.path.rstrip("/").rsplit("/", 1)[-1],
                "end_time": "2026-12-10 06:32:07+00:00", "hangup_cause_code": 7011,
                "hangup_cause_name": "Error Reaching Answer URL",
            })
        return provider_response(request)

    provider.handler = completed
    session = start_call(client)["id"]
    wait_until_released(client)
    item = client.get("/api/conversations", headers=HEADERS).json()[0]
    assert item["id"] == session and item["started_at"] is None and item["status"] == "failed"
    assert item["provider_hangup_code"] == 7011
    assert item["provider_hangup_name"] in item["error"]
    assert not any(request.method == "DELETE" for request in provider.requests)
    assert len(provider.call_requests()) == 1


def test_lost_websocket_waits_for_confirmed_hangup(conversation_client, provider, monkeypatch):
    client, app = conversation_client
    monkeypatch.setattr("app.api.conversations.STATUS_POLL_SECONDS", 0)
    provider_confirmed = False

    def temporarily_unconfirmed(request):
        if request.method == "DELETE":
            return httpx.Response(503)
        if request.method == "GET" and request.url.path.endswith(f"/Call/{CALL_UUID}/") and provider_confirmed:
            return httpx.Response(200, json={"call_uuid": CALL_UUID, "end_time": "2026-12-10 06:32:07+00:00"})
        return provider_response(request)

    provider.handler = temporarily_unconfirmed
    session = start_call(client)["id"]
    assert callback(client, "answer", session).status_code == 200

    async def disconnected(ws, _manager, _call):
        await ws.receive_json()

    app.state.conversation_pipeline = disconnected
    path = f"/ws/telephony/plivo/{session}"
    with client.websocket_connect(path, headers=signed(path)) as ws:
        ws.send_json(start_fields())
    active = client.get("/api/conversations/active", headers=HEADERS).json()
    assert active["id"] == session and active["reservation_pending"]
    conflict = client.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED})
    assert conflict.status_code == 409 and conflict.json()["detail"]["call_id"] == session
    provider_confirmed = True
    wait_until_released(client)
    assert client.get(f"/api/conversations/{session}", headers=HEADERS).json()["ended_at"]
    assert len(provider.call_requests()) == 1


def test_restart_holds_unknown_reservation_until_plivo_is_clear(conversation_client, phase2, provider, monkeypatch):
    client, old_app = conversation_client
    session = start_call(client)["id"]
    pending = old_app.state.conversations.store.pending()
    pending["call"]["created_at"] = (datetime.now(UTC) - timedelta(minutes=3)).isoformat()
    old_app.state.conversations.store.save_pending(pending)
    client.portal.call(old_app.state.conversations.active.deadline_task.cancel)
    monkeypatch.setattr("app.api.conversations.STATUS_POLL_SECONDS", 0.05)
    state = "queued"

    def pending_provider_call(request):
        if request.method == "GET" and request.url.path.endswith("/Call/"):
            if state == "unreachable":
                return httpx.Response(502)
            return httpx.Response(200, json={"calls": [CALL_UUID] if request.url.params.get("status") == state else []})
        return provider_response(request)

    provider.handler = pending_provider_call
    fresh_app = create_app(settings=phase2, http_transport=provider.transport())
    fresh_app.state.conversations.provider_checks = old_app.state.conversations.provider_checks.copy()
    with TestClient(fresh_app) as fresh:
        assert fresh.get("/api/conversations/active").status_code == 401
        for state in ("queued", "live", "unreachable"):
            assert fresh.get("/api/conversations/active", headers=HEADERS).json()["id"] == session
            retry = fresh.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED})
            assert retry.status_code == 409
            assert retry.json()["detail"]["call_id"] == session
        basic = fresh.post("/api/calls/test", headers=HEADERS, json={"to": ALLOWED})
        assert basic.status_code == 409 and basic.json()["error"]["code"] == "duplicate_request"
        state = "clear"
        wait_until_released(fresh)
        record = fresh.get(f"/api/conversations/{session}", headers=HEADERS).json()
        assert record["status"] == "failed" and record["disconnect_reason"] == "backend_restarted"
        assert not fresh_app.state.conversations.store.pending()
        assert start_call(fresh)["id"] != session
    assert len(provider.call_requests()) == 2


def test_disconnection_before_websocket_start_is_saved(conversation_client):
    client, _ = conversation_client
    session = start_call(client, recording=True)["id"]
    assert callback(client, "answer", session).status_code == 200
    path = f"/ws/telephony/plivo/{session}"
    with client.websocket_connect(path, headers=signed(path)):
        pass
    wait_until_released(client)
    item = client.get("/api/conversations", headers=HEADERS).json()[0]
    assert item["id"] == session and item["status"] == "failed" and item["started_at"] is None
    assert item["error_component"] == "Plivo media stream"
    assert item["recording_status"] == "not_authorized"


def test_initialization_timeout_keeps_reservation_while_plivo_reports_a_live_call(conversation_client, provider, monkeypatch):
    client, _ = conversation_client
    monkeypatch.setattr("app.api.conversations.INITIALIZATION_TIMEOUT", 0)
    monkeypatch.setattr("app.api.conversations.STATUS_POLL_SECONDS", 0)
    live = True

    def missing_callbacks(request):
        if request.method == "GET" and request.url.params.get("status") == "live":
            return httpx.Response(200, json={"calls": [CALL_UUID] if live else []})
        if request.method == "DELETE":
            # The call was answered, so it is no longer a cancellable request.
            return httpx.Response(404)
        return provider_response(request)

    provider.handler = missing_callbacks
    session = start_call(client)["id"]
    conflict = client.post("/api/calls/conversation", headers=HEADERS, json={"to": ALLOWED})
    assert conflict.status_code == 409 and conflict.json()["detail"]["call_id"] == session
    live = False
    wait_until_released(client)
    item = client.get(f"/api/conversations/{session}", headers=HEADERS).json()
    assert item["status"] == "failed" and item["disconnect_reason"] == "no_media_timeout"
    assert len(provider.call_requests()) == 1
    deletes = {request.url.path for request in provider.requests if request.method == "DELETE"}
    assert deletes and all("/Request/" in path for path in deletes)


def test_history_remains_pending_while_artifacts_are_saved(conversation_client, monkeypatch):
    client, app = conversation_client
    manager = app.state.conversations
    call = manager.get(start_call(client, recording=True)["id"])
    complete = asyncio.Event()
    store_artifacts = manager.store.save_async

    async def delayed_save(conversation):
        await complete.wait()
        return await store_artifacts(conversation)

    monkeypatch.setattr(manager.store, "save_async", delayed_save)
    call.provider_finished = True
    future = client.portal.start_task_soon(manager.finalize, call, "provider_hangup")
    try:
        wait_until_released(client)
        item = client.get("/api/conversations", headers=HEADERS).json()[0]
        assert item["id"] == call.id and item["artifacts_pending"]
        assert client.get(f"/api/conversations/{call.id}", headers=HEADERS).json()["artifacts_pending"]
    finally:
        client.portal.call(complete.set)
        future.result(timeout=4)
    assert "artifacts_pending" not in client.get("/api/conversations", headers=HEADERS).json()[0]


@pytest.mark.parametrize("text,expected", [
    ("Don't call me again", "opt_out"), ("இனிமேல் என்னை அழைக்க வேண்டாம்", "opt_out"),
    ("Inime enna call pannadhe", "opt_out"), ("Please end this call", "end_call"),
    ("Please call me tomorrow", None),
])
def test_deterministic_controls(text, expected):
    assert caller_action(text) == expected


def test_authorized_recording_mp3_and_unicode(phase2):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe are required for the MP3 integration check")
    call = Conversation(ConversationRequest(to=ALLOWED, agent_name="Aira / Support:*"), 180, True, True, consent="granted")
    call.created_at = "2026-12-09T20:12:03+00:00"
    call.start(STREAM_ID)
    call.audio.append(b"".join(struct.pack("<hh", 1000 - i % 2000, 700 - i % 1400) for i in range(8000)))
    call.transcript.append(call.add_text("customer", "வணக்கம், தமிழில் பேசலாம்.", "final", "ta"))
    call.transcript.append(call.add_text("assistant", "நிச்சயமாக.", "played", "ta"))
    call.end("provider_hangup")
    store = ConversationStore(phase2)
    store.save_attempt(call.public())
    result = store.save(call)
    stem = "Aira-Support_2026-12-10_01-42-03_IST"
    assert result == store.root / "2026-12-10" / f"{stem}_{call.id}"
    assert list(result.parent.iterdir()) == [result]
    assert call.recording_status == "mp3_ready"
    assert call.recording_duration == 1
    mp3_path = store.file(call.id, "conversation.mp3")
    assert mp3_path == result / f"{stem}.mp3"
    assert mp3_path.stat().st_size > 1000
    assert store.file(call.id, "conversation.wav") is None
    assert "வணக்கம்" in (result / "transcript.txt").read_text(encoding="utf-8")
    transcript = json.loads((result / "transcript.json").read_text(encoding="utf-8"))
    assert {turn["speaker"] for turn in transcript["utterances"]} == {"customer", "assistant"}
    mp3 = mp3_path.read_bytes()
    store.save(call)
    assert mp3_path.read_bytes() == mp3
    with TestClient(create_app(phase2)) as client:
        path = f"/api/conversations/{call.id}/files/conversation.mp3"
        assert client.get(path).status_code == 401
        download = client.get(path, headers=HEADERS)
        assert download.status_code == 200 and download.content == mp3
        assert download.headers["Content-Disposition"] == f'attachment; filename="{stem}.mp3"'
    store.delete(call.id)
    assert not result.exists()


def test_partial_wav_fallback_retains_both_channels(phase2):
    call = Conversation(ConversationRequest(to=ALLOWED), 180, True, True, consent="granted")
    call.audio.append(struct.pack("<hh", 500, 800) * 160)
    call.end("stream_failed", "Test failure")
    store = ConversationStore(phase2.model_copy(update={"ffmpeg_path": "missing-phase2-ffmpeg"}))
    result = store.save(call)
    assert call.recording_status == "wav_fallback"
    wav = store.file(call.id, "conversation.wav")
    assert wav.parent == result and wav.name.startswith("Aira_") and wav.name.endswith("_IST.wav")
    with wave.open(str(wav), "rb") as file:
        assert file.getnchannels() == 2
        assert struct.unpack("<hh", file.readframes(1)) == (500, 800)


def test_structured_extraction_nulls_unknown_and_preserves_optout(phase2, provider):
    provider.handler = provider_response
    call = Conversation(ConversationRequest(to=ALLOWED), 180, False, True, consent="granted")
    call.transcript.append(call.add_text("customer", "தமிழில் பேசலாமா?", "final", "ta"))
    call.opted_out = True
    result = asyncio.run(extract(call, phase2, provider.transport()))
    assert result["customer_name"] is None
    assert result["preferred_language"] == "Tamil"
    assert result["do_not_call"] is True


def test_native_serializer_handles_mulaw_bad_frames_and_interruption(phase2):
    from pipecat.frames.frames import InterruptionFrame, OutputAudioRawFrame, StartFrame

    from app.voice.pipeline import TrackedPlivoSerializer

    async def check():
        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, True, consent="granted")
        call.start(STREAM_ID)
        serializer = TrackedPlivoSerializer(call)
        await serializer.setup(StartFrame(audio_in_sample_rate=8000, audio_out_sample_rate=8000))
        encoded = await serializer.serialize(OutputAudioRawFrame(struct.pack("<h", 350) * 160, 8000, 1))
        output = json.loads(encoded)
        assert output["event"] == "playAudio"
        assert len(base64.b64decode(output["media"]["payload"])) == 160
        media = json.dumps({"event": "media", "media": output["media"]})
        assert await serializer.deserialize(media) is None
        assert call.diagnostics["startup_audio_frames_discarded"] == 1
        serializer.accepting_audio = True
        decoded = await serializer.deserialize(media)
        assert decoded.sample_rate == 8000
        assert len(decoded.audio) == 320
        for bad in ("{}", "[]", "invalid", '{"event":"media","media":{"payload":"!invalid!"}}'):
            assert await serializer.deserialize(bad) is None
        serializer.pending["ack"] = call.add_text("assistant", "confirmed", "played") | {"_retain": True}
        await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": STREAM_ID, "name": "ack"}))
        assert call.transcript[0]["text"] == "confirmed"
        serializer.pending["stale"] = call.add_text("assistant", "discarded", "played")
        assert json.loads(await serializer.serialize(InterruptionFrame()))["event"] == "clearAudio"
        await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": STREAM_ID, "name": "stale"}))
        assert len(call.transcript) == 1
        call.consent = "withdrawn"
        serializer.pending["late"] = call.add_text("assistant", "unretained", "played") | {"_retain": True}
        await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": STREAM_ID, "name": "late"}))
        assert len(call.transcript) == 1

    asyncio.run(check())


def test_active_media_still_fails_when_inbound_audio_stops_draining(caplog):
    from pipecat.frames.frames import StartFrame

    from app.voice.pipeline import TrackedPlivoSerializer

    async def check():
        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
        call.start(STREAM_ID)
        serializer = TrackedPlivoSerializer(call)
        await serializer.setup(StartFrame(audio_in_sample_rate=8000, audio_out_sample_rate=8000))
        serializer.accepting_audio = True
        media = json.dumps({"event": "media", "media": {"payload": base64.b64encode(b"\xff" * 160).decode()}})
        for _ in range(50):
            assert await serializer.deserialize(media) is not None
        assert await serializer.deserialize(media) is None
        assert call.disconnect_reason == "audio_backpressure"
        assert call.diagnostics["inbound_audio_frames"] == 50
        assert "TimeoutError traceback" in caplog.text
        assert "Inbound audio admission" in caplog.text

    asyncio.run(check())


def test_slow_stt_startup_reports_the_provider_timeout(conversation_client, monkeypatch):
    from app.voice import pipeline

    async def pending_connection(_stt):
        await asyncio.Future()

    monkeypatch.setattr(pipeline.ConversationDeepgramSTT, "_connect", pending_connection)
    client, app = conversation_client
    manager = app.state.conversations
    manager.settings = manager.settings.model_copy(update={"provider_timeout_seconds": 0.6})
    session = start_call(client, recording_mode="verbal_consent")["id"]
    assert callback(client, "answer", session).status_code == 200
    path = f"/ws/telephony/plivo/{session}"
    media = {"event": "media", "media": {"payload": base64.b64encode(b"\xff" * 160).decode()}}
    with client.websocket_connect(path, headers=signed(path)) as websocket:
        websocket.send_json(start_fields())
        for _ in range(30):
            websocket.send_json(media)
            time.sleep(0.025)
        assert websocket.receive()["type"] == "websocket.close"
    call = manager.get(session)
    assert call.disconnect_reason == "voice_startup_timeout"
    assert call.error_component == "Deepgram speech recognition"
    assert call.diagnostics["startup_audio_frames_discarded"] > 0
    assert not call.consent_prompt_played


def test_native_provider_configuration_and_fresh_context(phase2):
    from pipecat.processors.aggregators.llm_context import LLMContext

    from app.voice.deepgram_speech import FluxSpeech
    from app.voice.pipeline import build_services

    async def check():
        async with FluxSpeech(phase2) as speech:
            first = Conversation(ConversationRequest(to=ALLOWED, language="ta"), 180, False, True)
            second = Conversation(ConversationRequest(to=ALLOWED, language="en"), 180, False, True)
            stt, llm, tts = build_services(phase2, first, speech)
            _, second_llm, _ = build_services(phase2, second, speech)
            alternative = phase2.model_copy(update={"gemini_max_output_tokens": 320})
            _, alternative_llm, _ = build_services(alternative, second, speech)
            assert stt._settings.language == "multi"
            assert stt._settings.model == "nova-3"
            assert llm._settings.model == phase2.gemini_model
            assert "preference: ta" in llm._settings.system_instruction
            assert "preference: en" in second_llm._settings.system_instruction
            assert tts.speech is speech
            assert tts._app_settings.deepgram_tts_english_model == "flux-meena-en"
            assert tts._app_settings.deepgram_tts_tamil_model == "flux-kavya-ta"
            assert alternative_llm._settings.max_tokens == 320
            one, two = LLMContext(), LLMContext()
            one.add_message({"role": "user", "content": "A private test requirement"})
            assert len(one.get_messages()) == 1 and not two.get_messages()

    asyncio.run(check())


def test_flux_waits_for_audio_after_flush_and_routes_tamil(phase2, monkeypatch):
    from pipecat.frames.frames import TTSAudioRawFrame
    from websockets.protocol import State

    from app.voice.deepgram_speech import FluxSpeech
    from app.voice.pipeline import DeepgramFluxTTSService

    sample = struct.pack("<h", 675) * 320

    messages = []

    class Socket:
        state = State.OPEN
        packets = iter(('{"type":"Flushed"}', sample[:1], sample[1:], '{"type":"SpeechMetadata"}'))

        async def send(self, text):
            messages.append(json.loads(text))

        async def recv(self):
            return next(self.packets)

        async def close(self):
            self.state = State.CLOSED

    async def connect(url, *, additional_headers, **_kwargs):
        assert url.startswith("wss://api.in.deepgram.com/v2/speak?")
        assert "model=flux-kavya-ta" in url and "encoding=linear16" in url and "sample_rate=8000" in url
        assert additional_headers["Authorization"] == "Token test-deepgram"
        return Socket()

    monkeypatch.setattr("app.voice.deepgram_speech.connect", connect)

    async def check():
        async with FluxSpeech(phase2) as speech:
            tts = DeepgramFluxTTSService(phase2, speech)
            frames = [frame async for frame in tts.run_tts("வணக்கம், hello", "fixture")]
        assert len(frames) == 1 and isinstance(frames[0], TTSAudioRawFrame)
        assert frames[0].audio == sample and frames[0].sample_rate == 8000
        assert messages == [{"type": "Speak", "text": "வணக்கம், hello"}, {"type": "Flush"}]

    asyncio.run(check())


def test_tts_keeps_tamil_phrases_on_the_tamil_voice(phase2):
    from app.voice.pipeline import DeepgramFluxTTSService

    async def check():
        spoken = []

        async def stream(model, text):
            spoken.append((model, text))
            yield b"\x01\x00" * 320

        tts = DeepgramFluxTTSService(phase2, SimpleNamespace(stream=stream))
        phrases = [
            ("This is AiraLexo.", "one"),
            ("சரி, a question கேளுங்க.", "one"),
            ("Try a short question.", "one"),
            ("Good morning.", "two"),
        ]
        for phrase, context in phrases:
            assert [frame async for frame in tts.run_tts(phrase, context)]
        english, tamil = phase2.deepgram_tts_english_model, phase2.deepgram_tts_tamil_model
        assert spoken == [
            (english, "This is Aira Lexo."),
            (tamil, phrases[1][0]),
            (tamil, phrases[2][0]),
            (english, phrases[3][0]),
        ]

    asyncio.run(check())


@pytest.mark.parametrize("opening_context", [False, True])
def test_late_model_text_end_and_tts_audio_cannot_enter_new_reply(phase2, monkeypatch, opening_context):
    from pipecat.frames.frames import (AggregatedTextFrame, InterruptionFrame, LLMFullResponseEndFrame, LLMFullResponseStartFrame,
                                       LLMTextFrame, TTSAudioRawFrame)
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.frame_processor import FrameDirection
    from pipecat.services.tts_service import TTSService
    from app.voice.history import prepare_caller_turn
    from app.voice.pipeline import DeepgramFluxTTSService

    async def check():
        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False, opening_playback="confirmed")
        settings = phase2.model_copy(update={"cascade_opening_context_enabled": opening_context})
        tts = DeepgramFluxTTSService(settings, SimpleNamespace(), call)
        tts.playout = SimpleNamespace(generation=0)
        forwarded = []

        async def sink(_self, frame, _direction):
            forwarded.append(frame)

        monkeypatch.setattr(TTSService, "process_frame", sink)
        monkeypatch.setattr(TTSService, "push_frame", sink)

        async def process(frame, turn):
            frame.metadata["turn_id"] = turn.id
            await tts.process_frame(frame, FrameDirection.DOWNSTREAM)

        first = call.performance.begin()
        first.guard_repeated_opening = True
        await process(LLMFullResponseStartFrame(), first)
        assert (tts._opening_guard is not None) is opening_context
        await tts.on_turn_context_created("old-context")
        first.finish("cancelled", "interrupted")
        tts.playout.generation = 1
        await tts.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        assert tts._opening_guard is None
        second = call.performance.begin()
        second.generation = 1
        await process(LLMFullResponseStartFrame(), second)
        await process(LLMTextFrame("Obsolete text."), first)
        await process(LLMFullResponseEndFrame(), first)
        await tts.push_frame(TTSAudioRawFrame(bytes(320), 8000, 1, context_id="old-context"))
        await process(LLMTextFrame("Current text."), second)
        assert len(forwarded) == 4 and forwarded[-1].text == "Current text."
        assert call.diagnostics["stale_model_frames_discarded"] == 2

        second.finish("cancelled", "interrupted")
        tts.playout.generation = 2
        await tts.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        third = call.performance.begin()
        third.generation = 2
        caller = {"role": "user", "content": "வணக்கம். இந்த callல என்ன help பண்ண முடியும்?"}
        prepare_caller_turn(call, LLMContext([caller]), caller, opening_context=opening_context)
        await process(LLMFullResponseStartFrame(), third)
        await process(LLMFullResponseEndFrame(), second)
        spoken = []

        async def capture(_self, frame, _context):
            spoken.append(frame.text)

        monkeypatch.setattr(TTSService, "_handle_aggregated_text", capture)
        intro = "வணக்கம்! நான் ஐரா."
        answer = "உங்க business கேள்விகளுக்கு நான் உதவ முடியும்."
        await tts._handle_aggregated_text(AggregatedTextFrame(intro, "sentence"))
        await tts._handle_aggregated_text(AggregatedTextFrame(answer, "sentence"))
        assert spoken == ([answer] if opening_context else [intro, answer])
        assert call.diagnostics["stale_model_frames_discarded"] == 3

    asyncio.run(check())


def test_turn_outcomes_deduplicate_context_and_interruptions(monkeypatch):
    from pipecat.frames.frames import InterruptionFrame, LLMContextFrame
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    from app.voice.pipeline import TurnInput

    async def check():
        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
        monitor = TurnInput(call)
        forwarded = []

        async def ignore(*_args):
            pass

        async def capture(frame, _direction):
            forwarded.append(frame)

        monkeypatch.setattr(FrameProcessor, "process_frame", ignore)
        monkeypatch.setattr(monitor, "push_frame", capture)
        context = LLMContext()
        context.add_message({"role": "user", "content": "Repeat this."})
        await monitor.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)
        await monitor.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)
        await monitor.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await monitor.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        context.add_message({"role": "user", "content": "Repeat this."})
        await monitor.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)
        assert [frame.metadata["turn_id"] for frame in forwarded if isinstance(frame, LLMContextFrame)] == [1, 2]
        assert call.interruptions == 1
        assert call.performance.turns[1].reason == "interrupted"
        call.end("operator_ended")
        assert call.performance.turns[2].reason == "call_ended"

    asyncio.run(check())


def test_unconfirmed_playback_expires_and_late_ack_is_ignored():
    from app.voice.pipeline import PLAYBACK_ACK_SECONDS, TrackedPlivoSerializer

    async def check():
        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
        call.start(STREAM_ID)
        turn = call.performance.begin()
        serializer = TrackedPlivoSerializer(call)
        serializer.pending["missing"] = {"_sent_at": 10.0, "_turn_id": turn.id}
        serializer.expire_playback(10.0 + PLAYBACK_ACK_SECONDS)
        await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": STREAM_ID, "name": "missing"}))
        assert turn.outcome == "failed" and turn.reason == "playback_unconfirmed"
        assert call.diagnostics == {"playback_unconfirmed": 1, "ignored_playback_events": 1}
        assert not call.transcript

    asyncio.run(check())


def test_queued_audio_cannot_overtake_the_playback_clear():
    from pipecat.frames.frames import InterruptionFrame

    from app.voice.playback import MEDIA_WRITE, MediaWrite
    from app.voice.pipeline import PlivoWrites, TrackedPlivoSerializer

    async def check():
        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
        call.start(STREAM_ID)
        serializer = TrackedPlivoSerializer(call)
        sent = []

        async def send_text(payload):
            sent.append(json.loads(payload)["event"])

        async def send_json(payload):
            sent.append(payload["event"])

        writer = PlivoWrites(SimpleNamespace(send_text=send_text, send_json=send_json), serializer)
        serializer.has_queued_audio = True
        payload = '{"event": "playAudio", "media": {"payload": "/w=="}}'
        async with writer.lock:
            audio = asyncio.create_task(writer.send_text(payload))
            await asyncio.sleep(0)
            assert writer.interrupt() and not writer.interrupt()
        await audio
        await writer.clear_task
        token = MEDIA_WRITE.set(MediaWrite(0))
        try:
            await writer.send_text(payload)
        finally:
            MEDIA_WRITE.reset(token)
        assert sent == ["clearAudio"]
        assert await serializer.serialize(InterruptionFrame()) is None
        await writer.send_text(payload)
        assert sent == ["clearAudio", "playAudio"]
        # A second clear is allowed after newer audio. Neither the lost first
        # acknowledgement nor a duplicate sequence number resets the writer.
        assert writer.interrupt() and not writer.interrupt()
        await writer.clear_task
        writer.acknowledge_clear(12)
        writer.acknowledge_clear(12)
        assert await writer.send_json({"event": "checkpoint", "name": "current"}, generation=2)
        writer.acknowledge_clear(13)
        assert sent == ["clearAudio", "playAudio", "clearAudio", "checkpoint"]
        assert call.diagnostics["ignored_clear_acknowledgements"] == 1
        assert call.diagnostics["stale_audio_discarded"] == 2

    asyncio.run(check())


def test_early_backchannel_does_not_interrupt_but_soft_speech_does():
    from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame, VADUserStartedSpeakingFrame
    from app.voice.pipeline import CallerTurnStart, TrackedPlivoSerializer
    from app.voice.playback import PlivoWrites

    async def check():
        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
        writer = PlivoWrites(SimpleNamespace(), TrackedPlivoSerializer(call))
        writer.output_pending = True
        start = CallerTurnStart(call, writer)

        @start.event_handler("on_user_turn_started")
        async def accepted(*_):
            writer.interrupt()

        await start.process_frame(InterimTranscriptionFrame("mm-hm", "test", "now"))
        await start.process_frame(VADUserStartedSpeakingFrame(start_secs=.16))
        await start.process_frame(TranscriptionFrame("mm-hm", "test", "now"))
        assert writer.generation == 0 and call.diagnostics["backchannel_onsets_held"] == 1
        await start.process_frame(InterimTranscriptionFrame("Wait,", "test", "now"))
        assert writer.generation == 1 and call.interruptions == 1
        writer.output_pending = True
        await start.process_frame(InterimTranscriptionFrame("இல்லை", "test", "now"))
        assert writer.generation == 2 and call.interruptions == 2

    asyncio.run(check())


def test_exact_returned_media_is_silenced_without_erasing_other_inbound_speech():
    from pipecat.frames.frames import StartFrame

    from app.voice.pipeline import TrackedPlivoSerializer
    from app.voice.playback import PlivoWrites

    async def check():
        async def send(_):
            pass

        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
        call.start(STREAM_ID)
        serializer = TrackedPlivoSerializer(call)
        await serializer.setup(StartFrame(audio_in_sample_rate=8000, audio_out_sample_rate=8000))
        serializer.accepting_audio = True
        writer = PlivoWrites(SimpleNamespace(send_text=send), serializer)
        outgoing = base64.b64encode(bytes(range(160))).decode()
        await writer.send_text(json.dumps({"event": "playAudio", "media": {"payload": outgoing}}))
        duplicate = await serializer.deserialize(json.dumps({"event": "media", "media": {"payload": outgoing}}))
        different = base64.b64encode(bytes(reversed(range(160)))).decode()
        caller = await serializer.deserialize(json.dumps({"event": "media", "media": {"payload": different}}))
        assert len(duplicate.audio) == len(caller.audio) == 320
        assert not any(duplicate.audio) and any(caller.audio)
        assert call.diagnostics["exact_echo_packets_silenced"] == 1

    asyncio.run(check())


def test_empty_reply_queues_one_recovery_prompt_and_releases_the_turn(monkeypatch):
    from pipecat.frames.frames import LLMFullResponseEndFrame
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    from app.voice.pipeline import InputMonitor, ModelMonitor, TrackedPlivoSerializer

    async def check():
        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
        call.start(STREAM_ID)
        prompts = []
        forwarded = []

        async def noop(*_args):
            pass

        async def queue(frame):
            prompts.append(frame)

        async def capture(frame, _direction):
            forwarded.append(frame)

        monkeypatch.setattr(FrameProcessor, "process_frame", noop)
        inputs = InputMonitor(call, TrackedPlivoSerializer(call), None, None)
        inputs.worker = SimpleNamespace(queue_frame=queue)
        model = ModelMonitor(call, inputs)
        monkeypatch.setattr(model, "push_frame", capture)
        turn = call.performance.begin()
        end = LLMFullResponseEndFrame()
        end.metadata["turn_id"] = turn.id
        await model.process_frame(end, FrameDirection.DOWNSTREAM)
        await model.process_frame(end, FrameDirection.DOWNSTREAM)
        assert len(prompts) == 1 and not forwarded
        assert call.status == "recovering"
        assert turn.outcome == "failed" and turn.reason == "gemini_no_reply"

    asyncio.run(check())


def test_outbound_backpressure_releases_capacity_and_discards_cancelled_work():
    from app.voice.pipeline import AudioBacklog, RATE

    async def check():
        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
        turn = call.performance.begin()
        backlog = AudioBacklog()
        assert await backlog.reserve(RATE * 4, turn)
        producer = asyncio.create_task(backlog.reserve(320, turn))
        await asyncio.sleep(0)
        assert not producer.done()
        await backlog.release(320)
        assert await producer
        producer = asyncio.create_task(backlog.reserve(320, turn))
        await asyncio.sleep(0)
        turn.finish("cancelled", "interrupted")
        await backlog.reset(1)
        assert not await producer
        assert backlog.size == 0

    asyncio.run(check())


def test_deepgram_finalization_deduplicates_replayed_audio_segments(phase2, monkeypatch):
    from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFinalizedFrame, TranscriptionFrame
    from pipecat.services.deepgram.stt import DeepgramSTTService

    from app.voice.pipeline import ConversationDeepgramSTT

    async def check():
        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
        seen = []

        async def capture(_service, frame, _direction):
            seen.append(frame)

        monkeypatch.setattr(DeepgramSTTService, "push_frame", capture)
        stt = ConversationDeepgramSTT(call, api_key=phase2.deepgram_api_key.get_secret_value())
        first = SimpleNamespace(start=1.0, duration=1.0, speech_final=False)
        second = SimpleNamespace(start=2.0, duration=1.0, speech_final=True)
        await stt.push_frame(InterimTranscriptionFrame("Test", "caller", "now", result=first))
        await stt.push_frame(TranscriptionFrame("Test phrase", "caller", "now", result=first))
        await stt.push_frame(TranscriptionFrame("Test phrase", "caller", "now", result=first, finalized=True))
        await stt.push_frame(TranscriptionFrame("Second segment", "caller", "now", result=second))
        assert [type(frame) for frame in seen] == [InterimTranscriptionFrame, TranscriptionFrame,
                                                  TranscriptionFinalizedFrame, TranscriptionFrame]
        assert seen[-1].finalized
        assert call.diagnostics["duplicate_stt_segments"] == 1

    asyncio.run(check())


def test_flux_audio_starts_before_metadata_and_cancel_closes_socket(phase2, monkeypatch):
    from websockets.protocol import State

    from app.voice.deepgram_speech import FluxSpeech

    async def check():
        closed = asyncio.Event()
        first = b"\x00\x10" * 160

        class Socket:
            state = State.OPEN
            packets = iter(('{"type":"Flushed"}', first))

            async def send(self, _payload):
                pass

            async def recv(self):
                packet = next(self.packets, None)
                if packet is None:
                    await asyncio.Event().wait()
                return packet

            async def close(self):
                closed.set()

        async def fake_connect(*_args, **_kwargs):
            return Socket()

        monkeypatch.setattr("app.voice.deepgram_speech.connect", fake_connect)
        async with FluxSpeech(phase2) as flux:
            stream = flux.stream(phase2.deepgram_tts_english_model, "Synthetic speech")
            assert await anext(stream) == first
            assert not closed.is_set()
            pending = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert closed.is_set() and not flux._sockets

    asyncio.run(check())


def test_gemini_stream_deadline_and_task_cleanup(phase2, monkeypatch):
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.services.google.llm import GoogleLLMService

    from app.voice.pipeline import TURN_ID, ConversationGemini

    async def check():
        call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
        service = ConversationGemini(call, 0.04, api_key=phase2.gemini_api_key.get_secret_value())
        turn = call.performance.begin()
        cleaned = asyncio.Event()
        token = TURN_ID.set(turn.id)

        async def synthetic_stream(*_args):
            try:
                yield "first chunk"
                await asyncio.Event().wait()
            finally:
                cleaned.set()

        monkeypatch.setattr(GoogleLLMService, "_stream_response", synthetic_stream)
        try:
            stream = service._stream_response(LLMContext())
            assert await anext(stream) == "first chunk"
            with pytest.raises(TimeoutError):
                await anext(stream)
            assert cleaned.is_set()
            cleaned.clear()
            turn.mark("gemini_first_token")
            stream = service._stream_response(LLMContext())
            assert await anext(stream) == "first chunk"
            pending = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert cleaned.is_set()
        finally:
            TURN_ID.reset(token)
            await service._close_client()

    asyncio.run(check())


def test_native_pipeline_reports_sanitized_provider_failure(conversation_client, monkeypatch, caplog):
    from pipecat.processors.frame_processor import FrameProcessor

    from app.voice import pipeline
    from app.voice.deepgram_speech import DeepgramSpeechError, FluxSpeech

    class Relay(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)

    async def rejected_voice(self, model, text):
        if text:
            try:
                raise httpx.ConnectError("private provider data")
            except httpx.ConnectError as exc:
                raise DeepgramSpeechError("Deepgram rejected the synthesis connection (HTTP 403).",
                                          http_status=403) from exc
        yield b""

    monkeypatch.setattr(FluxSpeech, "stream", rejected_voice)
    monkeypatch.setattr(pipeline, "build_services", lambda settings, _call, speech: (
        Relay(), Relay(), pipeline.DeepgramFluxTTSService(settings, speech),
    ))
    client, _app = conversation_client
    session = start_call(client, recording=True)["id"]
    assert callback(client, "answer", session).status_code == 200
    path = f"/ws/telephony/plivo/{session}"
    with client.websocket_connect(path, headers=signed(path)) as websocket:
        websocket.send_json(start_fields())
        assert websocket.receive()["type"] == "websocket.close"

    result = client.get(f"/api/conversations/{session}", headers=HEADERS).json()
    assert result["status"] == "failed"
    assert result["error_component"] == "Deepgram text-to-speech"
    assert "HTTP 403" in result["error"]
    assert result["recording_consent"] == "unanswered"
    assert "private provider data" not in json.dumps(result)
    assert "DeepgramFluxTTSService" in caplog.text
    assert "private provider data" not in caplog.text


@pytest.mark.parametrize(("mode", "decision", "played", "answer", "continuous_audio"), [
    ("verbal_consent", "granted", True, "Aama, record pannunga", False),
    ("verbal_consent", "declined", True, "இல்லை, வேண்டாம்", False),
    ("verbal_consent", "unclear", True, "Yes|but only if I call back", False),
    ("verbal_consent", "timed_out", True, None, False),
    ("verbal_consent", "notice_unconfirmed", False, None, False),
    ("prior_consent", "granted", True, None, False),
    pytest.param("prior_consent", "granted", True, None, True, id="continuous-audio-during-slow-stt-startup"),
    ("prior_consent", "notice_unconfirmed", False, None, False),
    ("prior_consent", "prior_unavailable", True, None, False),
    ("prior_consent", "withdrawn", True, None, False),
    ("disabled", "not_requested", False, None, False),
])
def test_native_pipeline_consent_and_multiple_turns(conversation_client, monkeypatch, mode, decision, played, answer, continuous_audio):
    from pipecat.frames.frames import (
        InputAudioRawFrame, InterimTranscriptionFrame, LLMContextFrame, LLMFullResponseEndFrame,
        LLMFullResponseStartFrame, LLMTextFrame, TranscriptionFrame, TTSAudioRawFrame,
        VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame,
    )
    from pipecat.processors.frame_processor import FrameProcessor
    from app.voice import pipeline

    turns = [] if mode == "disabled" else ["Yes"]  # Spoken while the notice is still playing.
    if answer:
        turns.append(answer)
    turns.append("My name is Anu.")
    if decision == "withdrawn":
        turns.append("Don't record me anymore.")
    turns += ["Do you remember my name?", "Please don't call me again."]

    class SpeechFixture(FrameProcessor):
        remaining = iter(turns)

        async def setup(self, setup):
            await super().setup(setup)
            if continuous_audio:
                await asyncio.sleep(2.6)  # Pipecat holds STT's StartFrame until the connection is ready.

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, InputAudioRawFrame):
                if not any(frame.audio):
                    if frame.metadata.get("before_disclosure"):
                        call.count("synthetic_audio_during_notice")
                    await self.push_frame(frame, direction)
                    return
                text = next(self.remaining, "")
                if text:
                    await self.push_frame(VADUserStartedSpeakingFrame())
                    interim = text if decision == "withdrawn" and "record me" in text else "Interim only"
                    interim_frame = InterimTranscriptionFrame(interim, "test", "now")
                    interim_frame.metadata.update(frame.metadata)
                    await self.push_frame(interim_frame)
                    await self.push_frame(frame, direction)
                    await self.push_frame(VADUserStoppedSpeakingFrame())
                    segments = text.split("|")
                    for index, segment in enumerate(segments):
                        final = TranscriptionFrame(segment, "test", "now", finalized=index == len(segments) - 1)
                        final.metadata.update(before_disclosure=frame.metadata.get("before_disclosure", False),
                                              before_consent=frame.metadata.get("before_consent", False))
                        await self.push_frame(final)
                    for _ in range(10):
                        await self.push_frame(InputAudioRawFrame(bytes(3200), 8000, 1))
                    return
            await self.push_frame(frame, direction)

    spoken = []

    class TextToSpeechFixture(pipeline.DeepgramFluxTTSService):
        async def run_tts(self, text, context_id):
            spoken.append(text)
            if continuous_audio and len(spoken) == 1:
                await asyncio.sleep(0.4)
                yield TTSAudioRawFrame(struct.pack("<h", 750) * 12800, 8000, 1, context_id=context_id)
                return
            yield TTSAudioRawFrame(struct.pack("<h", 750) * 2400, 8000, 1, context_id=context_id)

    contexts = []
    heard_replies = []

    class LanguageModelFixture(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMContextFrame):
                messages = [message["content"] for message in frame.context.get_messages() if message["role"] == "user"]
                contexts.append(messages)
                heard_replies.append([message["content"] for message in frame.context.get_messages() if message["role"] == "assistant"])
                await self.push_frame(LLMFullResponseStartFrame())
                await self.push_frame(LLMTextFrame("I heard you, Anu."))
                await self.push_frame(LLMFullResponseEndFrame())
            else:
                await self.push_frame(frame, direction)

    monkeypatch.setattr(
        pipeline, "build_services", lambda settings, call, speech: (
            SpeechFixture(), LanguageModelFixture(), TextToSpeechFixture(settings, speech, call),
        ),
    )
    if decision == "timed_out":
        check_timeout = pipeline.InputMonitor.check_consent_timeout

        async def short_consent_window(self, now, settings):
            await check_timeout(self, now, settings.model_copy(update={
                "silence_check_seconds": 2, "silence_hangup_seconds": 3,
            }))

        monkeypatch.setattr(pipeline.InputMonitor, "check_consent_timeout", short_consent_window)
    if not played:
        monkeypatch.setattr(pipeline, "PLAYBACK_ACK_SECONDS", 1.0)
    client, app = conversation_client
    registry = app.state.authorized_recipients
    if mode == "prior_consent":
        recipient = registry.list()[0]
        assert registry.record_prior_consent(recipient.id, "synthetic consent record")
    session = start_call(client, recording_mode=mode)["id"]
    call = app.state.conversations.get(session)
    assert callback(client, "answer", session).status_code == 200
    path = f"/ws/telephony/plivo/{session}"
    with client.websocket_connect(path, headers=signed(path)) as websocket:
        websocket.send_json(start_fields())

        def finish_utterance(acknowledge=True, after_first_audio=None):
            events = set()
            for _ in range(140):
                event = websocket.receive()
                assert event["type"] == "websocket.send", json.dumps({
                    "events": sorted(events), "diagnostics": call.diagnostics, "end": call.disconnect_reason,
                    "error": call.error, "spoken": spoken,
                }, ensure_ascii=False)
                message = json.loads(event["text"])
                if message["event"] == "playAudio" and "playAudio" not in events and after_first_audio:
                    after_first_audio()
                events.add(message["event"])
                if message["event"] == "checkpoint":
                    if acknowledge:
                        websocket.send_json({"event": "playedStream", "streamId": STREAM_ID, "name": message["name"]})
                    break
            assert "playAudio" in events and "checkpoint" in events
            return events

        def send_speech():
            websocket.send_json({"event": "media", "media": {"payload": base64.b64encode(b"\xd5" * 160).decode()}})

        def interrupt_consent_prompt():
            if continuous_audio:
                assert call.consent == "pending" and not call.audio and not call.transcript
            if decision == "prior_unavailable":
                registry.clear_prior_consent(number=ALLOWED)
            send_speech()
            websocket.send_json({"event": "dtmf", "streamId": STREAM_ID, "dtmf": {"digit": "1"}})

        def send_continuous_audio(done):
            silence = {"event": "media", "media": {"payload": base64.b64encode(b"\xff" * 160).decode()}}
            while not done.is_set():
                websocket.send_json(silence)
                done.wait(0.02)

        if mode == "disabled":
            finish_utterance()
        elif continuous_audio:
            done = Event()
            with ThreadPoolExecutor(max_workers=1) as sender:
                incoming = sender.submit(send_continuous_audio, done)
                try:
                    assert "clearAudio" not in finish_utterance(played, interrupt_consent_prompt)
                finally:
                    done.set()
                    incoming.result(timeout=3)
            assert call.diagnostics["startup_audio_frames_discarded"] >= 50
            assert call.diagnostics["synthetic_audio_during_notice"] >= 50
        else:
            assert "clearAudio" not in finish_utterance(played, interrupt_consent_prompt)
            if answer:
                send_speech()
            if mode == "verbal_consent" or not played or decision == "prior_unavailable":
                finish_utterance()  # Spoken outcome. Automatic consent has no second prompt.
        send_speech()
        finish_utterance()
        if decision == "withdrawn":
            assert call.recording_status == "recording"
            assert any(item["text"] == "My name is Anu." for item in call.transcript)
            send_speech()
            finish_utterance()
            assert call.recording_status == "discarded"
            assert not call.audio and not call.transcript
        send_speech()
        finish_utterance()
        send_speech()
        finish_utterance()
        for _ in range(50):
            event = websocket.receive()
            if event["type"] == "websocket.close":
                break
            message = json.loads(event["text"])
            if message["event"] == "checkpoint":
                websocket.send_json({"event": "playedStream", "streamId": STREAM_ID, "name": message["name"]})
    assert app.state.conversations.store.is_opted_out(ALLOWED)
    call = app.state.conversations.get(session)
    assert call.consent == decision
    assert call.consent_prompt_played == played
    assert not any("press one" in text.casefold() for text in spoken)
    assert call.diagnostics["gemini_turns_with_text"] == 2
    assert call.performance.public()["completed"] == 2
    assert call.ended_at
    assert contexts == [["My name is Anu."], ["My name is Anu.", "Do you remember my name?"]]
    assert heard_replies == [[], ["I heard you, Anu."]]
    if decision != "granted":
        expected = {"withdrawn": "discarded", "not_requested": "not_requested"}.get(decision, "not_authorized")
        assert call.recording_status == call.transcript_status == expected
        assert not call.audio and not call.transcript
        if decision == "withdrawn":
            assert call.recording_withdrawn_at is not None
            assert registry.prior_recording_consent(ALLOWED) is None
        folder = app.state.conversations.store.find(session)
        assert {file.name for file in folder.iterdir()} == {"metadata.json"}
        return
    assert call.recording_authorized_at is not None
    assert [item["text"] for item in call.transcript if item["speaker"] == "customer"] == [
        "My name is Anu.", "Do you remember my name?", "Please don't call me again.",
    ]
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        deadline = time.monotonic() + 5
        while (not call.finalization_task or not call.finalization_task.done()) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert call.recording_status == "mp3_ready"
        file = app.state.conversations.store.file(session, "conversation.mp3")
        decoded = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(file), "-f", "s16le", "-"],
            check=True, capture_output=True, timeout=15,
        )
        samples = tuple(struct.iter_unpack("<hh", decoded.stdout))
        assert max(abs(caller) for caller, _assistant in samples) > 0
        assert max(abs(assistant) for _caller, assistant in samples) > 0
