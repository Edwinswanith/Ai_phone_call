"""The browser web call runs the telephone interview wording and keeps its consented results."""

import json

import pytest
from fastapi.testclient import TestClient

from app.api.operator_auth import SESSION_COOKIE
from app.api.sana_microphone import parse_web_call, web_call
from app.main import create_app
from tests.conftest import make_settings

URL = "ws://localhost:5173/api/voice-lab/sana/microphone"
ORIGIN = "http://localhost:5173"
TOKEN = "synthetic-web-call-operator-test-token"
APPLICATION = {
    "candidate_name": "Asha Raman", "role": "Full Stack Developer",
    "job_description": "Screen for backend API experience.", "resume_text": "Asha Raman\nBuilt Python services.",
    "target_duration_seconds": 180,
}


def start_message(**changes: object) -> str:
    return json.dumps({"mode": "web_call", "application": APPLICATION | changes})


@pytest.fixture
def web_client(tmp_path, provider):
    settings = make_settings(live_calls_enabled=False, sana_live_enabled=False, sana_personal_test_number="",
                             conversation_operator_token=TOKEN, deepgram_api_key="offline-stt",
                             gemini_api_key="offline-llm", gemini_model="gemini-3.5-flash",
                             recording_enabled=True, recordings_dir=tmp_path / "recordings",
                             conversation_session_db=tmp_path / "sessions.sqlite3")
    app = create_app(settings=settings, http_transport=provider.transport())
    with TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50100)) as client:
        session, _ = app.state.operator_sessions.create(TOKEN.encode())
        yield client, app, {"Origin": ORIGIN, "Cookie": f"{SESSION_COOKIE}={session}"}
    assert provider.requests == []


def test_web_call_uses_the_form_details_and_telephone_wording():
    settings = make_settings(recording_enabled=True, sana_organization="", sana_simulation_organization="Wipro")
    call = web_call(settings, APPLICATION)
    state = call.interview
    assert state.web_call and not state.local_microphone and not state.personal_test
    assert state.application.candidate_name == "Asha Raman" and state.target_seconds == 180
    assert call.record_audio and call.retain_transcript and call.recording_mode == "verbal_consent"
    assert call.speech_audit is not None and state.public(retained=False)["web_call"] is True
    assert "Am I speaking with Asha Raman?" in state.gate_prompt()
    state.phase = "availability"
    assert "practice interview" not in state.gate_prompt()


@pytest.mark.parametrize(("message", "expected"), [
    ("{not json", "not valid JSON"),
    (json.dumps({"mode": "other", "application": APPLICATION}), "missing the interview details"),
    (start_message(candidate_name=""), "candidate_name"),
    (start_message(role="Unknown Role"), "configured interview role"),
])
def test_web_call_rejects_unusable_start_requests(message, expected):
    with pytest.raises(ValueError, match=expected):
        parse_web_call(make_settings(), message)


def test_web_call_ignores_fields_the_browser_may_not_set():
    call = parse_web_call(make_settings(), json.dumps({"mode": "web_call", "application": APPLICATION | {
        "to": "+919999999999", "recording_mode": "disabled"}}))
    assert call.request.to == "+919000000001" and call.recording_mode == "verbal_consent"


def test_web_call_saves_the_consented_recording_transcript_and_audit(web_client):
    client, app, headers = web_client

    async def consented_interview(media, _manager, call):
        call.audit_speech("provider_final", text="Yes, this is Asha", endpoint=True)
        call.consent = "granted"
        call.transcript.append(call.add_text("assistant", "Tell me about your Python services.", "played"))
        call.transcript.append(call.add_text("customer", "I built billing services in Python.", "final"))
        call.audio.append(bytes(32000))
        await media.receive()

    app.state.conversation_pipeline = consented_interview
    with client.websocket_connect(URL, headers=headers) as connection:
        connection.send_text(start_message())
        assert connection.receive_json()["event"] == "ready"
        state = connection.receive_json()
        while not state.get("transcript"):
            state = connection.receive_json()
        assert state["speech_audit"][0]["text"] == "Yes, this is Asha" and state["call_id"]
        connection.send_bytes(bytes(320))
        while not state.get("finished"):
            state = connection.receive_json()
    assert state["transcript_status"] == "available" and state["recording_status"] in {"mp3_ready", "wav_fallback"}

    store = app.state.conversations.store
    saved = store.attempt(state["call_id"])
    assert saved["interview"]["web_call"] is True and saved["interview"]["candidate_name"] == "Asha Raman"
    assert "billing services" in store.file(state["call_id"], "transcript.txt").read_text(encoding="utf-8")
    audit = json.loads(store.file(state["call_id"], "web-call-audit.json").read_text(encoding="utf-8"))
    assert audit["events"][0]["text"] == "Yes, this is Asha"
    assert [row["id"] for row in store.history()] == [state["call_id"]]
    store.delete(state["call_id"])
    assert store.find(state["call_id"]) is None


def test_web_call_without_consent_keeps_no_transcript_or_audio(web_client):
    client, app, headers = web_client

    async def declined(media, _manager, call):
        call.consent = "declined"
        await media.receive()

    app.state.conversation_pipeline = declined
    with client.websocket_connect(URL, headers=headers) as connection:
        connection.send_text(start_message())
        assert connection.receive_json()["event"] == "ready"
        state = connection.receive_json()
        connection.send_bytes(bytes(320))
        while not state.get("finished"):
            state = connection.receive_json()
    store = app.state.conversations.store
    assert state["transcript"] == [] and state["transcript_status"] == "not_authorized"
    assert store.file(state["call_id"], "transcript.txt") is None
    assert store.file(state["call_id"], "conversation.mp3") is None


def test_browser_audio_sent_while_the_pipeline_loads_is_not_treated_as_over_rate():
    import asyncio

    from app.api.sana_microphone import BrowserInterviewMedia

    class Backlog:
        def __init__(self, packets: int):
            self.remaining = packets

        async def receive(self):
            self.remaining -= 1
            return {"type": "websocket.receive", "bytes": bytes(160)}

    async def check():
        call = web_call(make_settings(), APPLICATION)
        waiting = BrowserInterviewMedia(Backlog(120), call)
        waiting.last_packet -= 3  # Three seconds of model loading before the first read.
        results = [await waiting.receive() for _ in range(120)]
        assert all("text" in result for result in results) and not call.ended_at
        flood = BrowserInterviewMedia(Backlog(400), web_call(make_settings(), APPLICATION))
        results = [await flood.receive() for _ in range(400)]
        assert results[-1] == {"type": "websocket.disconnect", "code": 1008}

    asyncio.run(check())
