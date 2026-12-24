"""Live provider protocol tests with all transports replaced in process."""

import asyncio
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient
from google.genai import errors, types
from starlette.websockets import WebSocketDisconnect

from app.config import DEEPGRAM_INDIA_WS
from app.main import create_app
from app.services.mira_appointments import SqliteMiraRepository
from app.services.mira_gemini import GEMINI_CONFIG, MiraGemini, function_reply
from app.voice.deepgram_speech import DeepgramSpeechError
from app.voice.mira_providers import (
    GEMINI_REQUESTS, LIVE_SECONDS, TTS_CHARACTERS, LiveGemini, LiveSpeech, MiraProviderError, NovaStream,
    ProviderUsage, RecognitionResult, recognition_result,
)
from app.voice.mira_voice import MiraVoiceSession, VoiceEvent
from conftest import make_settings
from test_mira_voice import BASE, NOW, ORIGIN, TOKEN, conversation, new_proposal


def nova_packet(text="Yes", *, final=True, endpoint=True, start=0, duration=1.2, word_start=.7, confidence=.99):
    return json.dumps({
        "type": "Results", "start": start, "duration": duration, "is_final": final, "speech_final": endpoint,
        "channel": {"alternatives": [{"transcript": text, "confidence": .99, "words": [
            {"word": text, "start": word_start, "end": word_start + .1, "confidence": confidence}
        ] if text else []}]},
    })


def test_nova_uses_words_for_attribution_and_minimum_confidence():
    result = recognition_result(nova_packet(confidence=.58))
    assert result.words_end == pytest.approx(.8)
    assert (result.start, result.end, result.text, result.confidence, result.final, result.settled) == (
        .7, 1.2, "Yes", .58, True, True,
    )
    assert recognition_result(nova_packet(final=False)).settled is False
    assert recognition_result(nova_packet(text="")).settled
    assert recognition_result('{"type":"Metadata"}') is None
    assert recognition_result('{"type":"Results","start":"NaN","duration":1}') is None
    with pytest.raises(MiraProviderError, match="reported"):
        recognition_result('{"type":"Error","message":"private provider payload"}')


def test_nova_websocket_streaming_finalize_and_audio_limit():
    async def scenario():
        class Socket:
            def __init__(self):
                self.events = asyncio.Queue()
                self.sent = []
                self.closed = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                return await self.events.get()

            async def send(self, item):
                self.sent.append(item)

            async def close(self):
                self.closed = True

        socket, received, failures, usage = Socket(), [], [], ProviderUsage()

        async def connect(url, **options):
            assert url.startswith(DEEPGRAM_INDIA_WS + "/v1/listen?")
            query = parse_qs(urlparse(url).query)
            assert query["language"] == ["en-IN"] and query["model"] == ["nova-3"]
            assert query["encoding"] == ["mulaw"] and query["sample_rate"] == ["8000"]
            assert query["keyterm"] == ["Ananya Deshmukh"] and query["redact_usage"] == ["true"]
            assert options["additional_headers"]["Authorization"] == "Token offline"
            return socket

        async def receive(result):
            received.append(result)

        async def failed():
            failures.append(True)

        recognizer = NovaStream(make_settings(deepgram_api_key="offline"), ["Ananya Deshmukh"], usage, connector=connect)
        await recognizer.start(receive, failed)
        await recognizer.send(b"\xff" * 160)
        await recognizer.finalize()
        await socket.events.put(nova_packet(final=False))
        await socket.events.put(nova_packet())
        await asyncio.sleep(0)
        assert [result.final for result in received] == [False, True]
        assert socket.sent == [b"\xff" * 160, '{"type":"Finalize"}']
        usage.stt_bytes = LIVE_SECONDS * 8000
        with pytest.raises(MiraProviderError, match="limit"):
            await recognizer.send(b"\xff" * 160)
        await socket.events.put('{"type":"Error"}')
        await asyncio.sleep(0)
        assert failures
        await recognizer.close()
        assert socket.closed

    asyncio.run(scenario())


def test_live_gemini_stream_tools_timing_and_usage(tmp_path: Path):
    async def scenario():
        class Models:
            requests = 0

            async def generate_content_stream(self, *, model, contents, config):
                self.requests += 1
                assert model == "gemini-3.8-flash"
                assert contents[-1].parts[0].text
                assert config.max_output_tokens == 512 and "Today in India" in config.system_instruction
                assert all(not t.name.startswith("confirm_") for t in config.tools[0].function_declarations)

                async def stream():
                    yield function_reply(("get_available_slots", {"doctor_id": "D01"}))
                    yield types.GenerateContentResponse(usage_metadata=types.GenerateContentResponseUsageMetadata(
                        prompt_token_count=1000, candidates_token_count=100, thoughts_token_count=10,
                    ))
                return stream()

        repo = SqliteMiraRepository(tmp_path / "live.db", lambda: NOW)
        models, usage = Models(), ProviderUsage()
        live = LiveGemini(make_settings(gemini_model="gemini-3.8-flash"), usage, models)
        engine = MiraGemini(repo, "operator", repo.start("operator", mode="voice"), live)
        result = await engine.respond("Any available time with Ananya?", final_at=perf_counter())
        assert result.intent == "get_available_slots"
        assert result.tool_calls == [{"name": "get_available_slots", "outcome": "returned"}]
        assert {"gemini_first_part_ms", "gemini_function_complete_ms", "tools_ms",
                "final_to_gemini_request_ms"} <= result.metrics.keys()
        assert usage.prompt_tokens == 1000 and usage.output_tokens == 110 and usage.unmetered_requests == 0
        assert usage.public("gemini-3.8-flash")["estimated_usd"] > 0
        assert models.requests == 1
        usage.gemini_requests = GEMINI_REQUESTS
        assert (await engine.respond("Any other dates?")).intent == "provider_recovery"
        assert models.requests == 1

    asyncio.run(scenario())


def test_live_gemini_recovery_without_provider_details():
    class Models:
        async def generate_content_stream(self, **_):
            raise errors.ServerError(503, {"error": {"message": "provider detail must not surface", "status": "UNAVAILABLE"}})

    usage = ProviderUsage()
    adapter = LiveGemini(make_settings(gemini_model="gemini-3.8-flash"), usage, Models())
    with pytest.raises(MiraProviderError, match="could not complete"):
        asyncio.run(adapter([], GEMINI_CONFIG))
    assert usage.public("gemini-3.8-flash")["estimate_partial"]


class Speech:
    def __init__(self, *, fail=False, hang=False):
        self.calls = []
        self.fail, self.hang, self.closed = fail, hang, False

    async def stream(self, model, text):
        self.calls.append((model, text))
        try:
            yield bytes(320)
            if self.fail:
                raise DeepgramSpeechError("provider detail must not surface")
            yield (1200).to_bytes(2, "little", signed=True) * 160
            if self.hang:
                await asyncio.sleep(10)
        finally:
            self.closed = True


@pytest.mark.parametrize("fail", [False, True])
def test_live_pcm_does_not_acknowledge_failed_or_premature_readback(tmp_path, fail):
    async def scenario():
        repo = SqliteMiraRepository(tmp_path / "live.db", lambda: NOW)
        engine = conversation(repo, "P030")
        proposal = await new_proposal(engine)
        events, usage = [], ProviderUsage()

        async def emit(event):
            events.append(event)

        speech = Speech(fail=fail)
        voice = MiraVoiceSession(engine, emit, tts=LiveSpeech(speech, "flux-priya-en", usage))
        await voice._speak(engine.repeat(proposal), perf_counter())
        marker = voice.playback.id
        for event in ("playback_started", "playback_voiced", "playback_finished"):
            await voice.on_playback(VoiceEvent(event=event, playback_id=marker, audio_kind="mock_audio"))
        assert not engine.snapshot()["pending"]["acknowledged"]
        await voice.stream_task
        assert speech.calls[0] == ("flux-priya-en", proposal["readback"])
        assert any(event["event"] == "audio" for event in events)
        if fail:
            assert any(event.get("status") == "tts_unavailable" for event in events)
            assert "provider detail" not in str(events)
        else:
            assert events[-1]["event"] == "audio_end"
            for event in ("playback_started", "playback_voiced", "playback_finished"):
                await voice.on_playback(VoiceEvent(event=event, playback_id=marker, audio_kind="live_pcm"))
        assert engine.snapshot()["pending"]["acknowledged"] is not fail
        assert not repo.appointments(engine.owner, engine.session_id)
        assert usage.tts_characters == len(proposal["readback"])
        await voice.stop()

    asyncio.run(scenario())


def test_cancel_stream_on_barge_in_and_reject_old_audio_ack(tmp_path):
    async def scenario():
        repo = SqliteMiraRepository(tmp_path / "live.db", lambda: NOW)
        engine = conversation(repo, "P030")
        proposal = await new_proposal(engine)
        speech = Speech(hang=True)
        events = []

        async def emit(event):
            events.append(event)

        voice = MiraVoiceSession(engine, emit, tts=LiveSpeech(speech, "flux-meena-en", ProviderUsage()))
        await voice._speak(engine.repeat(proposal), perf_counter())
        old = voice.playback.id
        await asyncio.sleep(0)
        await voice.speech_start()
        await voice.event(VoiceEvent(event="playback_cleared", playback_id=old))
        await voice.on_playback(VoiceEvent(event="playback_finished", playback_id=old, audio_kind="live_pcm"))
        await asyncio.sleep(0)
        assert speech.closed and {"event": "clear", "playback_id": old} in events
        assert not engine.snapshot()["pending"]["acknowledged"]
        assert not repo.appointments(engine.owner, engine.session_id)
        assert any("browser_clear_ack_ms" in event.get("values", {}) for event in events)
        await voice.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize(("case", "commits"), [
    ("clean", True), ("low_confidence", False), ("contradiction", False), ("missing_tail", False),
    ("early", False), ("provider_error", False), ("late_qualification", False),
])
def test_live_recognition_attribution_and_exact_confirmation(tmp_path, case, commits):
    async def scenario():
        repo = SqliteMiraRepository(tmp_path / "voice.db", lambda: NOW)
        engine = conversation(repo, "P030")
        proposal = await new_proposal(engine)
        repo.acknowledge(engine.owner, engine.session_id, proposal["id"], proposal["generation"])
        events = []

        async def emit(event):
            events.append(event)

        class OfflineRecognizer:
            async def close(self):
                pass

        voice = MiraVoiceSession(engine, emit, stt=OfflineRecognizer(), settle=.03, final_wait=.18)
        voice.frames = 50
        if case == "early":
            voice.ack_at = perf_counter()
        await voice.speech_start()
        await voice.event(VoiceEvent(event="mock_turn", text="Yes"))
        assert events[-1]["status"] == "live_stt_only"
        voice.input.audio_tail = 1.45
        if case == "contradiction":
            await voice.from_provider(RecognitionResult(.73, 1.35, "No", .92, False, False, .90))
        if case == "late_qualification":
            await voice.from_provider(RecognitionResult(1.20, 1.25, "but", .93, False, False, 1.25))
        await voice.speech_end()
        if case == "provider_error":
            await voice.recognition_failed()
        await voice.from_provider(RecognitionResult(.73, 1.60 if case != "missing_tail" else 1.20,
            "Ah, yes, book it", .55 if case == "low_confidence" else .98, True, True, 1.19))
        if case == "late_qualification":
            await asyncio.sleep(.01)
            await voice.from_provider(RecognitionResult(1.20, 1.60, "but I need a later day", .95, True, True, 1.56))
        await asyncio.wait_for(voice.pending_task, 1)
        assert bool(repo.appointments(engine.owner, engine.session_id)) is commits
        assert sum(event.get("intent") == "confirmation" for event in events) == int(commits)
        await voice.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize(("approved", "query", "eligible"), [
    (False, "?stt=live&activate=true", False),
    (True, "?stt=live", False),
    (True, "?tts=live&activate=false", False),
    (True, "?gemini=live&activate=true", False),
    (True, "?stt=live&activate=true", True),
])
def test_activation_gates_and_no_spend_on_mock_or_unselected_layers(tmp_path, provider, monkeypatch, approved, query, eligible):
    app = create_app(make_settings(
        live_calls_enabled=False, mira_live_providers_enabled=approved, deepgram_api_key="offline", gemini_api_key=None,
        conversation_operator_token=TOKEN, conversation_session_db=str(tmp_path / "operators.db"),
    ), provider.transport())
    app.state.mira_repository = SqliteMiraRepository(tmp_path / "mira.db", lambda: NOW)
    from app.api import mira_voice
    attempts = []

    class FakeNova:
        def __init__(self, *args):
            attempts.append("nova_constructed")

        async def close(self):
            pass

    def forbidden(*args):
        raise AssertionError("Unselected provider was constructed")

    monkeypatch.setattr(mira_voice, "NovaStream", FakeNova)
    monkeypatch.setattr(mira_voice, "FluxSpeech", forbidden)
    monkeypatch.setattr(mira_voice, "gemini_client", forbidden)
    client = TestClient(app, base_url="https://localhost", client=("127.0.0.1", 44001))
    headers = {"Origin": ORIGIN, "X-AiraLexo-Request": "dashboard"}
    assert client.post("/api/operator/session", headers={**headers, "Authorization": f"Bearer {TOKEN}"}).is_success
    readiness = client.get(BASE + "/provider-readiness").json()
    assert readiness["enabled"] == approved and "offline" not in str(readiness)
    with client.websocket_connect("wss://localhost" + BASE + "/voice" + query, headers={"Origin": ORIGIN}) as ws:
        first = ws.receive_json()
        if eligible:
            assert first["providers"]["stt"] == "live"
            assert ws.receive_json()["event"] == "speak"
            ws.send_json({"event": "mock_turn", "text": "Yes"})
            assert ws.receive_json()["status"] == "live_stt_only"
            ws.send_json({"event": "end"})
        else:
            assert first["status"] == "provider_activation_required"
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()
    assert attempts == (["nova_constructed"] if eligible else [])
    assert provider.requests == []
