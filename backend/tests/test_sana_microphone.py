import json
import struct

import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    InputAudioRawFrame, LLMContextFrame, LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame,
    TranscriptionFrame, TTSAudioRawFrame, VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessor
from starlette.websockets import WebSocketDisconnect

from app.api.operator_auth import SESSION_COOKIE
from app.api.sana_microphone import local_call
from app.main import create_app
from app.voice import pipeline
from app.voice.interview import interview_report
from tests.conftest import make_settings

URL = "ws://localhost:5173/api/voice-lab/sana/microphone"
ORIGIN = "http://localhost:5173"
TOKEN = "synthetic-microphone-operator-test-token"


@pytest.fixture
def microphone_client(tmp_path, provider):
    settings = make_settings(live_calls_enabled=False, sana_live_enabled=False, sana_personal_test_number="",
                             conversation_operator_token=TOKEN, deepgram_api_key="offline-stt",
                             gemini_api_key="offline-llm", gemini_model="gemini-3.5-flash",
                             conversation_session_db=tmp_path / "sessions.sqlite3")
    app = create_app(settings=settings, http_transport=provider.transport())
    with TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50100)) as client:
        yield client, app
    assert provider.requests == []


def headers(app):
    session, _ = app.state.operator_sessions.create(TOKEN.encode())
    return {"Origin": ORIGIN, "Cookie": f"{SESSION_COOKIE}={session}"}


@pytest.mark.parametrize("organization", ["Wipro", "Fictional Practice Group"])
def test_local_organization_is_used_in_dialogue_context_and_reports(organization):
    call = local_call(make_settings(sana_simulation_organization=organization, sana_organization="Live Recruiter"))
    state = call.interview
    assert state.organization == call.request.company_name == organization
    reply = state.gate_prompt(clarification=True, introduce_sana=True)
    assert f"a virtual recruiter for a fictional interview at {organization}" in reply
    state.phase = "availability"
    introduction = state.gate_prompt()
    assert introduction.startswith("I'm Arjun, a virtual recruiter. This is a practice interview")
    assert f"a fictional Backend Developer position at {organization}." in introduction
    assert "live transcription" not in introduction
    context = json.loads(state.context(0))
    assert context["verified_organization"] == organization and context["local_simulation"] is True
    assert interview_report(call)["organization"] == organization


def test_local_microphone_requires_a_session_and_exact_loopback_origin(microphone_client):
    client, app = microphone_client
    authorized = headers(app)
    for denied in (
        {"Origin": ORIGIN},
        authorized | {"Origin": "http://outside.example"},
        authorized | {"Host": "tunnel.example"},
        authorized | {"Sec-Fetch-Site": "cross-site"},
    ):
        with pytest.raises(WebSocketDisconnect) as error, client.websocket_connect(URL, headers=denied):
            pass
        assert error.value.code == 1008

    with TestClient(app, client=("192.0.2.10", 50100)) as remote:
        with pytest.raises(WebSocketDisconnect), remote.websocket_connect(URL, headers=authorized):
            pass


def test_microphone_transport_rejects_unsolicited_control_and_wrong_audio_size(microphone_client):
    client, app = microphone_client
    received = []

    async def verify_transport(media, manager, call):
        assert manager.settings is app.state.conversations.settings
        assert call.provider_finished and not call.submitted_to_provider
        assert not call.can_retain_transcript and not call.record_audio
        received.append(await media.receive())
        received.append(await media.receive())

    app.state.conversation_pipeline = verify_transport
    with client.websocket_connect(URL, headers=headers(app)) as connection:
        connection.send_text("start")
        ready = connection.receive_json()
        assert ready["event"] == "ready"
        connection.send_bytes(bytes([255]) * 160)
        connection.send_bytes(bytes([255]) * 320)
        while not connection.receive_json().get("finished"):
            pass
    frame = json.loads(received[0]["text"])
    assert frame["streamId"] == ready["streamId"] and frame["event"] == "media"
    assert received[1]["type"] == "websocket.disconnect"
    assert app.state.conversations.active is None


@pytest.mark.parametrize(("command", "visible"), [("start", False), ("diagnostics", True)])
def test_operator_diagnostics_requires_a_separate_start(microphone_client, command, visible):
    client, app = microphone_client
    captured = []

    async def sample(media, _manager, call):
        captured.append(call)
        call.audit_speech("provider_final", text="Synthetic diagnostic reply", endpoint=True)
        await media.receive()

    app.state.conversation_pipeline = sample
    with client.websocket_connect(URL, headers=headers(app)) as connection:
        connection.send_text(command)
        assert connection.receive_json()["event"] == "ready"
        while True:
            state = connection.receive_json()
            audit = state.get("speech_audit")
            if audit or not visible:
                break
        assert (audit is not None) == visible
        if visible:
            assert audit[0]["text"] == "Synthetic diagnostic reply"
        assert state["transcript"] == []
        connection.send_bytes(bytes(320))
        while not connection.receive_json().get("finished"):
            pass
    assert not captured[0].speech_audit and not captured[0].audio


def test_microphone_uses_sana_gate_turn_and_close_without_retaining_preconsent_speech(microphone_client, monkeypatch):
    client, app = microphone_client
    utterances = iter(("Yes, speaking.", "Yes, I can chat now.", "Yes, you can record.",
                       "I built an API with PostgreSQL.", "Please end the interview."))
    spoken = []
    calls = []

    class Recognition(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if not isinstance(frame, InputAudioRawFrame) or not any(frame.audio):
                await self.push_frame(frame, direction)
                return
            text = next(utterances)
            await self.push_frame(VADUserStartedSpeakingFrame(start_secs=.16))
            await self.push_frame(frame, direction)
            await self.push_frame(VADUserStoppedSpeakingFrame())
            await self.push_frame(TranscriptionFrame(text, "offline", "now", finalized=True))
            for _ in range(10):
                await self.push_frame(InputAudioRawFrame(bytes(1600), 8000, 1))

    class Model(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if not isinstance(frame, LLMContextFrame):
                await self.push_frame(frame, direction)
                return
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame("INTER"))
            await self.push_frame(LLMTextFrame("VIEW What query did you optimize?"))
            await self.push_frame(LLMFullResponseEndFrame())

    class Speech(pipeline.DeepgramFluxTTSService):
        async def run_tts(self, text, context_id):
            spoken.append(text)
            yield TTSAudioRawFrame(struct.pack("<h", 750) * 480, 8000, 1, context_id=context_id)

    def services(settings, call, speech):
        calls.append(call)
        return Recognition(), Model(), Speech(settings, speech, call)

    monkeypatch.setattr(pipeline, "build_services", services)
    with client.websocket_connect(URL, headers=headers(app)) as connection:
        connection.send_text("start")
        stream = connection.receive_json()["streamId"]

        def checkpoint():
            for _ in range(30):
                packet = connection.receive_json()
                if packet["event"] == "checkpoint":
                    connection.send_json({"event": "playedStream", "streamId": stream, "name": packet["name"]})
                    return
            pytest.fail(f"Missing browser playback checkpoint for {spoken!r}")

        for step in range(3):
            checkpoint()
            assert calls[0].transcript == []
            if step == 2:
                assert calls[0].interview.agreement == "agreed"
                assert calls[0].consent == "pending"
                assert calls[0].interview.questions_asked == 0
            connection.send_bytes(bytes([213]) * 160)
        checkpoint()
        assert calls[0].consent == "granted"
        connection.send_bytes(bytes([213]) * 160)
        checkpoint()
        connection.send_bytes(bytes([213]) * 160)
        checkpoint()

    assert any("practice interview" in text for text in spoken)
    assert any("May I show the interview transcript" in text for text in spoken)
    assert "What query did you optimize?" in spoken
    assert "Thank you for your time. Goodbye." in spoken
    assert not calls[0].audio and app.state.conversations.active is None
