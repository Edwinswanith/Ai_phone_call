"""Phase 3 offline dialogue and browser media regressions."""

import asyncio
import json
import math
import wave
from datetime import date, datetime
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter

import pytest
from fastapi.testclient import TestClient
from pipecat.audio.g711 import pcm_to_ulaw

from app.main import create_app
from app.services.mira_appointments import SqliteMiraRepository
from app.services.mira_conversation import ProposalRef
from app.services.mira_dataset import KOLKATA
from app.services.mira_gemini import (
    GEMINI_CONFIG, MiraGemini, MiraTurn, MockMiraGemini, function_reply, gemini_sdk_generator,
)
from app.voice.mira_voice import MiraVoiceSession, VoiceEvent
from conftest import make_settings

TODAY = date(2030, 1, 7)
NOW = datetime(2030, 1, 7, 8, tzinfo=KOLKATA).timestamp()
TOKEN = "fictional-voice-smoke-test-token-for-mira"
BASE = "/api/mira/simulation"
ORIGIN = "http://localhost:5173"


@pytest.fixture
def repo(tmp_path: Path):
    return SqliteMiraRepository(tmp_path / "voice.db", lambda: NOW)


def conversation(repo, patient=None, owner="operator"):
    call = repo.start(owner, mode="voice")
    if patient:
        repo.initiate_verification(owner, call, patient)
        assert repo.verify(owner, call, repo.inbox(owner, call)["code"])
    engine = MiraGemini(repo, owner, call)
    engine.generate = MockMiraGemini(engine, lambda: TODAY)
    return engine


def acknowledge(engine, pending) -> ProposalRef:
    ref = ProposalRef(proposal_id=pending["id"], generation=pending["generation"])
    engine.repo.acknowledge(engine.owner, engine.session_id, **ref.model_dump())
    return ref


async def new_proposal(engine):
    result = await engine.respond("Um, could you check times with Dr Ananya Deshmukh tomorrow?")
    assert result.intent == "get_available_slots"
    assert engine.state.slots and all("2030-01-08" in slot["starts_at"] for slot in engine.state.slots)
    return (await engine.respond("The first appointment, please")).pending


def test_book_after_exact_delivered_readback(repo):
    async def scenario():
        engine = conversation(repo, "P030")
        pending = await new_proposal(engine)
        assert pending and "Tuesday 8 January 2030" in pending["readback"]
        no_ack = await engine.respond("Yes, book it.")
        assert no_ack.intent == "readback"
        assert repo.appointments(engine.owner, engine.session_id) == []
        result = await engine.respond("Ah yes, book it.", heard_proposal=acknowledge(engine, no_ack.pending))
        assert result.result["outcome"] == "committed"
        assert result.reply == "Your appointment is booked."
        assert len(repo.appointments(engine.owner, engine.session_id)) == 1
    asyncio.run(scenario())


def test_multiple_intents_one_generation_and_directory_grounding(repo):
    async def scenario():
        engine = conversation(repo)
        answer = await engine.respond("Tell me about Dr Ananya Deshmukh and when she's available tomorrow")
        assert "Preventive Cardiology" in answer.reply and "Tuesday 8 January" in answer.reply
        assert "gemini_ms" in answer.metrics and "tools_ms" in answer.metrics
        assert len(engine.state.history) == 1 and len(engine.state.history[0][1].parts) == 2
        assert engine.state.slots[0]["doctor_id"] == "D01"
        answer = await engine.respond("Ten thirty am tomorrow")
        assert "10:30 AM" in answer.reply
        assert {slot["starts_at"][11:16] for slot in engine.state.slots} == {"10:30"}
        assert (await engine.respond("Check 2030-01-09")).intent == "get_available_slots"
        assert {slot["starts_at"][:10] for slot in engine.state.slots} == {"2030-01-09"}
    asyncio.run(scenario())


def test_matching_doctors_unknown_name_and_ambiguous_dates(repo):
    async def scenario():
        engine = conversation(repo)
        answer = await engine.respond("Any doctor in orthopaedics?")
        assert "Which doctor" in answer.reply and len(engine.state.doctors) == 2
        result = await engine.respond("Doctor Zhaan, maybe?")
        assert result.intent == "ask_clarification" and engine.state.selected_doctor is None
        result = await engine.respond("Vikram Balan next Friday")
        assert result.reply == "Which date would you prefer?"
        assert not engine.state.slots
    asyncio.run(scenario())


@pytest.mark.parametrize(("request_text", "operation", "status"), [
    ("Can you cancel my appointment", "cancel", "cancelled"),
    ("Confirm my appointment please", "confirm_existing", "confirmed"),
])
def test_existing_appointment_actions(repo, request_text, operation, status):
    async def scenario():
        engine = conversation(repo, "P001")
        previous = await engine.respond("What is my appointment?")
        assert previous.intent == "get_patient_appointments"
        assert engine.state.appointments
        pending = (await engine.respond(request_text)).pending
        assert pending["operation"] == operation
        result = await engine.respond("Yes", heard_proposal=acknowledge(engine, pending))
        assert result.result["appointment"]["status"] == status
    asyncio.run(scenario())


def test_rescheduling_retains_operation_across_time_selection(repo):
    async def scenario():
        engine = conversation(repo, "P001")
        await engine.respond("My appointment")
        original = engine.state.appointments[0]
        answer = await engine.respond("Could you move my appointment to tomorrow")
        assert answer.intent == "get_available_slots"
        proposal = (await engine.respond("The second slot, please")).pending
        assert proposal["operation"] == "reschedule" and proposal["slot"]["id"] != original["slot_id"]
        result = await engine.respond("Yes, move it.", heard_proposal=acknowledge(engine, proposal))
        assert result.result["appointment"]["id"] == original["id"]
        assert repo.history(engine.owner, engine.session_id)[0]["operation"] == "reschedule"
    asyncio.run(scenario())


@pytest.mark.parametrize("speech", [
    "Yes, but make it Saturday.", "No, I meant the evening appointment.",
    "Actually, cancel that request.", "Yes... sorry, no.",
    "Can you repeat the timing?", "Can you hear me?", "Yes, cancel it.",
])
def test_compound_corrections_and_wrong_operation_never_commit(repo, speech):
    async def scenario():
        engine = conversation(repo, "P030")
        proposal = await new_proposal(engine)
        reference = acknowledge(engine, proposal)
        reply = await engine.respond(speech, heard_proposal=reference)
        assert reply.result is None
        assert repo.appointments(engine.owner, engine.session_id) == []
        if reply.pending:
            assert reply.pending["generation"] > reference.generation
        stale = await engine.respond("Yes", heard_proposal=reference)
        assert stale.result is None
    asyncio.run(scenario())


def test_verification_inbox_outside_model_history_and_sensitive_lookup(repo):
    async def scenario():
        engine = conversation(repo)
        assert (await engine.respond("My appointment")).reply == "Verify the fictional patient first."
        assert (await engine.respond("Please verify P001")).intent == "initiate_patient_verification"
        code = repo.inbox(engine.owner, engine.session_id)["code"]
        assert (await engine.respond("My code is " + code)).intent == "verification"
        assert (await engine.respond("one two three four five six")).intent == "verification"
        assert code not in repr(engine.state.history)
        bad = "123456" if code != "123456" else "987654"
        assert not repo.verify(engine.owner, engine.session_id, bad)
        assert (await engine.respond("Am I verified now?")).reply == "Please verify the demo patient first."
        assert repo.verify(engine.owner, engine.session_id, code)
        assert (await engine.respond("My appointment")).reply.startswith("Your appointments are")
    asyncio.run(scenario())


def test_sdk_adapter_validates_arguments_and_never_executes_write_calls(repo):
    async def scenario():
        engine = conversation(repo, "P030")
        proposal = await new_proposal(engine)
        reference = acknowledge(engine, proposal)

        class FakeModels:
            async def generate_content(self, *, model, contents, config):
                assert model == "mock-gemini" and config == GEMINI_CONFIG and contents[-1].role == "user"
                return function_reply(("confirm_booking", reference.model_dump()))

        engine.generate = gemini_sdk_generator(FakeModels(), "mock-gemini")
        engine.repo.withdraw(engine.owner, engine.session_id, **reference.model_dump(), outcome="test")
        response = await engine.respond("Please find an appointment")
        assert response.result is None and repo.appointments(engine.owner, engine.session_id) == []

        async def invalid_args(*_):
            return function_reply(("get_available_slots", {"doctor_id": "no such id", "patient_id": "P001"}))

        engine.generate = invalid_args
        response = await engine.respond("When is the doctor free?")
        assert "confirm the doctor" in response.reply
        assert any(event["outcome"] == "invalid_arguments" for event in engine.snapshot()["tool_events"])
        assert "confirm_booking" not in {tool.name for tool in GEMINI_CONFIG.tools[0].function_declarations}
    asyncio.run(scenario())


def test_handoff_emergency_and_model_recovery(repo):
    async def scenario():
        engine = conversation(repo, "P030")
        await new_proposal(engine)
        emergency = await engine.respond("I need an ambulance")
        assert "call 112" in emergency.reply and engine.snapshot()["pending"] is None
        handoff = await engine.respond("Transfer me to a human")
        assert "No transfer was made" in handoff.reply
        assert (await engine.respond("simulate provider failure")).intent == "provider_recovery"
        assert (await engine.respond("Dr Ananya Deshmukh available")).intent == "get_available_slots"
    asyncio.run(scenario())


def test_two_voice_sessions_cannot_book_same_slot(repo):
    barrier = Barrier(2)
    engines = [conversation(repo, patient) for patient in ("P029", "P030")]

    def run(engine):
        async def scenario():
            proposal = await new_proposal(engine)
            heard = acknowledge(engine, proposal)
            barrier.wait(timeout=5)
            return (await engine.respond("Yes, book it.", heard_proposal=heard)).intent
        return asyncio.run(scenario())

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(run, engines)) == ["confirmation", "slot_unavailable"]


class MediaHarness:
    def __init__(self, engine, *, settle=.025):
        self.events = []
        self.engine = engine
        self.voice = MiraVoiceSession(engine, self.emit, settle=settle, final_wait=max(.15, settle + .2))

    async def emit(self, event):
        self.events.append(event)

    async def send(self, name, **args):
        await self.voice.event(VoiceEvent(event=name, **args))

    async def playback(self, id=None):
        player = self.voice.playback
        id = player.id if id is None else id
        for event in ("playback_started", "playback_voiced", "playback_finished"):
            await self.send(event, playback_id=id, audio_kind="mock_audio")

    async def turn(self, text):
        await self.send("mock_turn", text=text)
        await asyncio.wait_for(self.voice.pending_task, 2)
        return next(event for event in reversed(self.events) if event["event"] == "speak")


def test_interruption_during_readback_invalidates_racing_ack_and_early_yes(repo):
    async def scenario():
        harness = MediaHarness(conversation(repo, "P030"))
        await harness.voice.start()
        await harness.playback()
        await harness.turn("Ananya Deshmukh available tomorrow")
        await harness.playback()
        proposal = await harness.turn("First")
        old = proposal["id"]
        await harness.send("playback_started", playback_id=old)
        await harness.send("speech_start")
        capture = harness.voice.capture_id
        await harness.playback(old)
        await harness.send("final", text="Yes, book it.", utterance_id=capture)
        await harness.send("speech_end", utterance_id=capture)
        await asyncio.wait_for(harness.voice.pending_task, 2)
        replay = next(event for event in reversed(harness.events) if event["event"] == "speak")
        assert replay["text"] == proposal["text"]
        assert replay["pending"]["generation"] > proposal["pending"]["generation"]
        assert not repo.appointments("operator", harness.engine.session_id)
        await harness.playback()
        result = await harness.turn("Yeah")
        assert result["result"]["outcome"] == "committed"
        await harness.voice.stop()
    asyncio.run(scenario())


def test_interim_revision_late_qualification_empty_final_and_stale_capture(repo):
    async def scenario():
        harness = MediaHarness(conversation(repo, "P030"))
        await harness.voice.start()
        await harness.playback()
        await harness.turn("Ananya Deshmukh available tomorrow")
        await harness.playback()
        await harness.turn("first")
        await harness.playback()
        await harness.send("speech_start")
        capture = harness.voice.capture_id
        await harness.send("final", text="Yes", utterance_id=capture - 1)
        await harness.send("interim", text="Yes", utterance_id=capture)
        await harness.send("speech_end", utterance_id=capture)
        await harness.send("final", text="", utterance_id=capture)
        await asyncio.sleep(.015)
        await harness.send("final", text="Yes", revision=1, utterance_id=capture)
        await harness.send("interim", text="but", segment=1, utterance_id=capture)
        await asyncio.sleep(.036)
        await harness.send("final", text="but make it Saturday", segment=1, revision=1, utterance_id=capture)
        await asyncio.wait_for(harness.voice.pending_task, 2)
        assert not repo.appointments("operator", harness.engine.session_id)
        assert any(event.get("text") == "Yes but make it Saturday" for event in harness.events)
        await harness.voice.stop()
    asyncio.run(scenario())


def test_low_confidence_and_dropped_negation_require_confirmation(repo):
    async def scenario():
        harness = MediaHarness(conversation(repo, "P030"))
        await harness.voice.start()
        await harness.playback()
        await harness.turn("Ananya Deshmukh available tomorrow")
        await harness.playback()
        await harness.turn("first")
        await harness.playback()
        await harness.send("mock_turn", text="yes", confidence=.6)
        await asyncio.wait_for(harness.voice.pending_task, 2)
        assert harness.voice.playback.pending
        await harness.playback()
        await harness.send("speech_start")
        capture = harness.voice.capture_id
        await harness.send("interim", text="No", utterance_id=capture)
        await harness.send("final", text="yes", revision=1, utterance_id=capture)
        await harness.send("speech_end", utterance_id=capture)
        await asyncio.wait_for(harness.voice.pending_task, 2)
        assert all(not event.get("result") for event in harness.events)
        assert sum(bool(event.get("uncertain")) for event in harness.events) == 2
        await harness.voice.stop()
    asyncio.run(scenario())


def test_phone_band_audio_uses_local_vad_without_fabricating_transcript(repo):
    async def scenario():
        harness = MediaHarness(conversation(repo))
        await harness.send("stage_fixture", text="Ananya Deshmukh")
        await harness.voice.audio(b"bad size")
        for _ in range(40):
            await harness.voice.audio(bytes([255, 254] * 80))
        assert harness.voice.frames == 40 and harness.voice.input is None
        assert not any(event["event"] == "final" for event in harness.events)
        await harness.voice.stop()
    asyncio.run(scenario())


def test_indian_english_fixture_reaches_vad_and_releases_fixture_at_speech_end(repo):
    async def scenario():
        path = Path(__file__).resolve().parents[2] / "benchmarks/voice_lab/audio_fixtures/indian-english-01.wav"
        with wave.open(str(path), "rb") as wav:
            assert (wav.getsampwidth(), wav.getnchannels(), wav.getframerate()) == (2, 1, 8000)
            audio = pcm_to_ulaw(wav.readframes(wav.getnframes()))
        harness = MediaHarness(conversation(repo))
        await harness.send("stage_fixture", text="Ah, Ananya Deshmukh availability")
        for offset in range(0, len(audio), 160):
            await harness.voice.audio(audio[offset:offset + 160].ljust(160, b"\xff"))
        for _ in range(40):
            await harness.voice.audio(b"\xff" * 160)
        await asyncio.wait_for(harness.voice.pending_task, 2)
        assert any(event["event"] == "interim" for event in harness.events)
        assert any(event.get("intent") == "get_available_slots" for event in harness.events)
        await harness.voice.stop()
    asyncio.run(scenario())


def test_mock_latency_measurements(repo):
    async def scenario():
        harness = MediaHarness(conversation(repo), settle=.65)
        await harness.voice.start()
        await harness.playback()
        for _ in range(15):
            await harness.turn("Is Dr Ananya Deshmukh available tomorrow?")
            await harness.playback()
        for _ in range(15):
            await harness.voice._speak(MiraTurn("Mock playback probe", "probe"), perf_counter())
            await harness.send("speech_start")
        await harness.voice.stop()
        samples = {}
        for event in harness.events:
            if event.get("turn_id") == 0:
                continue
            for name, value in event.get("metrics", event.get("values", {})).items():
                samples.setdefault(name, []).append(value)
        stats = {
            name: {"n": len(series), "p50_ms": round(median(series), 3),
                   "p95_ms": round(sorted(series)[math.ceil(.95 * len(series)) - 1], 3)}
            for name, series in samples.items()
        }
        print("Mira simulated latency", json.dumps(stats, sort_keys=True))
        assert all(item["n"] == 15 for item in stats.values())
        assert {"speech_end_to_final_ms", "final_to_decision_ms", "gemini_ms", "tools_ms",
                "tts_first_audio_ms", "first_mock_marker_ms", "total_response_ms"} <= stats.keys()
    asyncio.run(scenario())


def test_websocket_access_and_voice_transport_cannot_be_bypassed(repo, tmp_path, provider):
    app = create_app(make_settings(
        live_calls_enabled=False, conversation_operator_token=TOKEN,
        conversation_session_db=str(tmp_path / "sessions.db"),
    ), provider.transport())
    app.state.mira_repository = repo
    client = TestClient(app, base_url="https://localhost", client=("127.0.0.1", 44000))
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("wss://localhost" + BASE + "/voice", headers={"Origin": ORIGIN}):
            pass
    headers = {"Origin": ORIGIN, "X-AiraLexo-Request": "dashboard"}
    assert client.post("/api/operator/session", headers={**headers, "Authorization": f"Bearer {TOKEN}"}).is_success
    with client.websocket_connect("wss://localhost" + BASE + "/voice", headers={"Origin": ORIGIN}) as ws:
        ready = ws.receive_json()
        assert ready["providers"]["stt"] == "mock"
        session_path = BASE + "/sessions/" + ready["session_id"]
        assert ws.receive_json()["intent"] == "greeting"
        assert client.get(session_path).json()["mode"] == "voice"
        assert client.post(session_path + "/messages", json={"text": "yes"}, headers=headers).status_code == 403
        assert client.post(session_path + "/proposals", json={"operation": "book", "slot_id": "D01-20300108-1000"},
                           headers=headers).status_code == 403
        assert client.post(session_path + "/proposals/" + "a" * 32 + "/readback",
                           params={"generation": 1}, headers=headers).status_code == 403
        ws.send_json({"event": "end"})
    assert client.get(session_path).status_code == 404
    assert not provider.requests
