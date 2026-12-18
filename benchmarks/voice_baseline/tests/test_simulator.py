import asyncio
import base64
import json
import struct
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.voice import pipeline
from app.voice.playback import MEDIA_WRITE, MediaWrite
from pipecat.audio.vad.vad_analyzer import VADState
from pipecat.frames.frames import (
    InputAudioRawFrame, LLMContextFrame, LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame,
    TranscriptionFrame, TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameProcessor
from run import validate_approval
from simulator import runner
from simulator.fixtures import load, verify
from simulator.media import MediaPeer, NETWORKS
from simulator.planning import Budget, LimitReached, Meter, select
from simulator.reports import summarize
from simulator.runner import execute, no_service_probe, save_media
from simulator.scoring import contains, recognition, statistics_ms

ROOT = Path(__file__).resolve().parents[1]


def test_corpus_is_complete_and_gated_by_integrity_hashes():
    cases = load(ROOT / "scenarios.json")["scenarios"]
    files = verify(cases, ROOT / "audio_fixtures")
    assert len(select(cases, "smoke")) == 5 and len(select(cases, "core")) == 20
    assert len(files["entries"]) == sum(len(case["turns"]) for case in cases)
    assert {turn.get("offset_ms") for case in cases for turn in case["turns"]} >= {300, 800, 1500}
    assert len({case["id"] for case in cases}) == len(cases)


def test_budget_stops_before_over_limit_and_rejects_unapproved_run():
    proposal = {"id": "approved-fixture", "estimated_upper_cost_usd": "1.10"}
    with pytest.raises(ValueError, match="Explicit approval"):
        validate_approval(SimpleNamespace(approve="", max_usd="10", max_minutes=20), proposal)
    with pytest.raises(ValueError, match="below"):
        validate_approval(SimpleNamespace(approve=proposal["id"], max_usd="1", max_minutes=20), proposal)
    budget = Budget(Decimal(".08"))
    meter = Meter(budget, {"stt_minute": 2, "tts_character": 1000, "gemini_input_token": 100,
                           "gemini_output_token": 50}, request_limit=1, output_limit=50)
    meter.charge(stt_minute=1)
    meter.gemini(80)
    with pytest.raises(LimitReached):
        meter.gemini(80)
    assert budget.stopped and meter.requests == 1
    with pytest.raises(LimitReached):
        budget.reserve(Decimal(0))


def test_cancelling_a_session_joins_the_media_route_and_scheduler(monkeypatch, tmp_path):
    async def check():
        route_started, route_stopped, scheduler_started, scheduler_stopped = (asyncio.Event() for _ in range(4))

        async def wait_for_cancel(started, stopped):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async def route(*_):
            await wait_for_cancel(route_started, route_stopped)

        async def scheduler(*_):
            await wait_for_cancel(scheduler_started, scheduler_stopped)

        monkeypatch.setattr(runner, "plivo_media", route)
        scenario = {"id": "cancel", "language": "en", "limit_seconds": 30, "recording_mode": "disabled"}
        worker = asyncio.create_task(execute(
            Settings(_env_file=None), scenario, "normal", 1, 30, tmp_path, tmp_path, {},
            Meter(Budget(Decimal("1")), {}, 1, 1024), hook=no_service_probe, scheduler=scheduler,
        ))
        await asyncio.wait_for(asyncio.gather(route_started.wait(), scheduler_started.wait()), 2)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
        assert route_stopped.is_set() and scheduler_stopped.is_set()

    asyncio.run(check())


def test_transcript_scoring_and_pending_weights():
    assert recognition("எட்டு லட்சம்", "எட்டு லட்சம்")["wer"] == 0
    assert recognition("website and billing", "website billing")["word_edits"] == 1
    assert contains("The budget is ₹8,00,000", ["800000"])
    assert not contains("the domain", ["main"])
    assert statistics_ms([10, 20, 30])["median"] == 20
    assert statistics_ms([10, 20, 30])["p95"] == 30
    rubric = load(ROOT / "scoring_rubric.json")
    assert summarize([], rubric, {})["weighted_score"] is None


def test_plivo_peer_clears_buffer_rejects_stale_and_preserves_checkpoint_order():
    async def check():
        peer = MediaPeer("stream", time.perf_counter_ns(), NETWORKS["buffered"], 5, lambda: True)
        audio = {"event": "playAudio", "media": {"contentType": "audio/x-mulaw", "sampleRate": 8000,
                                                 "payload": base64.b64encode(b"\x65" * 160).decode()}}

        async def send(data, mark=None):
            token = MEDIA_WRITE.set(mark)
            try:
                await peer.send({"type": "websocket.send", "text": json.dumps(data)})
            finally:
                MEDIA_WRITE.reset(token)

        await send(audio, MediaWrite(0, 1))
        await send({"event": "checkpoint", "name": "old"})
        await send({"event": "clearAudio"})
        await send(audio, MediaWrite(0, 1))  # Intentional fault after clear.
        await send(audio, MediaWrite(1, 2))
        await send({"event": "checkpoint", "name": "new"})
        await asyncio.sleep(.28)
        await peer.advance_playout()
        assert peer.clear_times and "old" not in peer.checkpoints and "new" not in peer.checkpoints
        for _ in range(4):
            await asyncio.sleep(.029)
            await peer.advance_playout()
        assert peer.stale_after_clear == 1
        assert set(peer.first_played) == {1, 2}
        assert peer.checkpoints == {"new"}

    asyncio.run(check())


@pytest.mark.parametrize("phase4", [False, True])
def test_production_media_route_with_offline_adapters_and_isolated_sessions(tmp_path, monkeypatch, phase4):
    class Stt(FrameProcessor):
        heard = False

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if not isinstance(frame, InputAudioRawFrame) or not any(frame.audio) or self.heard:
                await self.push_frame(frame, direction)
                return
            self.heard = True
            await self.push_frame(frame, direction)
            final = TranscriptionFrame(self.text, "fixture", "now", finalized=True)
            final.interruptible = False
            await self.push_frame(final)
            for _ in range(10):
                await self.push_frame(InputAudioRawFrame(bytes(3200), 8000, 1))

    class Llm(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if not isinstance(frame, LLMContextFrame):
                await self.push_frame(frame, direction)
                return
            messages = [x["content"] for x in frame.context.messages if x["role"] == "user"]
            assert messages == [self.text]
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame("This is the local reply."))
            await self.push_frame(LLMFullResponseEndFrame())

    class Tts(pipeline.DeepgramFluxTTSService):
        async def run_tts(self, text, context_id):
            yield TTSAudioRawFrame(struct.pack("<h", 666) * 2400, 8000, 1, context_id=context_id)

    def build(settings, call, speech):
        stt, llm = Stt(), Llm()
        stt.text = llm.text = f"Private fixture {call.id}."
        return stt, llm, Tts(settings, speech, call)

    monkeypatch.setattr(pipeline, "build_services", build)

    async def quiet_fixture(_self, _audio):
        return VADState.QUIET

    monkeypatch.setattr(pipeline.SileroVADAnalyzer, "analyze_audio", quiet_fixture)
    settings = Settings(_env_file=None, media_routing_approved=True, ai_conversation_enabled=True,
                        recording_enabled=True, gemini_api_key="local-fake-gemini", gemini_model="gemini-3.5-flash",
                        deepgram_api_key="local-fake-deepgram")

    async def check():
        adapters = {}
        if phase4:
            from benchmarks.voice_lab.simulator import LabPeer, schedule
            adapters = {"peer_type": LabPeer, "scheduler": schedule}
        corpus = load(ROOT / "scenarios.json")["scenarios"]
        case = next(case for case in corpus if case["id"] == "purpose")
        manifest = load(ROOT / "audio_fixtures" / "manifest.json")
        tasks = []
        for number in (1, 2):
            local = tmp_path / str(number)
            local.mkdir()
            tasks.append(execute(settings, case, "normal", number, 12, local,
                                 ROOT / "audio_fixtures", manifest, Meter(Budget(Decimal("1")), {}, 1, 512),
                                 hook=no_service_probe, **adapters))
        first, second = await asyncio.gather(*tasks)
        for call, peer, _, manager, outcome in (first, second):
            assert outcome == "completed" and call.recording_status == "mp3_ready", (outcome, call.diagnostics)
            caller, = [u["text"] for u in call.transcript if u["speaker"] == "customer"]
            assert caller == f"Private fixture {call.id}."
            assert len(peer.first_played) == 1 and len(peer.checkpoints) == 2
            files = save_media(manager, call, peer, tmp_path / call.id, tmp_path / (call.id + ".json"))
            assert {"stereo", "customer", "assistant", "transcript", "simulated_assistant"} == files.keys()
        assert first[0].id != second[0].id

    asyncio.run(check())


def test_pass_through_gemini_probe_and_usage(monkeypatch):
    from google.genai.models import AsyncModels
    from google.genai.types import Candidate, Content, GenerateContentConfig, GenerateContentResponse, Part
    from app.voice.session import Conversation, ConversationRequest
    from simulator.probe import Evidence, observe

    async def send(_client, *, model, contents, config):
        assert model == "gemini-3.5-flash" and contents[0].parts[0].text == "Question"
        assert config.system_instruction == "Instruction"

        async def stream():
            yield GenerateContentResponse(
                model_version="fake-response-model", candidates=[Candidate(content=Content(
                    role="model", parts=[Part(text="Response")],
                ))], usage_metadata={"prompt_token_count": 16, "candidates_token_count": 9, "thoughts_token_count": 2},
            )

        return stream()

    monkeypatch.setattr(AsyncModels, "generate_content_stream", send)

    async def check():
        call = Conversation(ConversationRequest(to="+919000000001"), 30, True, True, consent="granted")
        peer = MediaPeer("stream", call.performance.epoch, NETWORKS["normal"], 1, lambda: True)
        meter = Meter(Budget(Decimal("1")), {"gemini_input_token": 1000, "gemini_output_token": 512}, 1, 512)
        evidence = Evidence(call, peer, meter)
        token = pipeline.TURN_ID.set(1)
        try:
            with observe(evidence):
                stream = await AsyncModels.generate_content_stream(
                    None, model="gemini-3.5-flash", contents=[Content(role="user", parts=[Part(text="Question")])],
                    config=GenerateContentConfig(system_instruction="Instruction"),
                )
                assert len([chunk async for chunk in stream]) == 1
            assert evidence.requests[1]["usage"] == {"input": 16, "output": 11}
            assert evidence.requests[1]["text"] == "Response" and evidence.requests[1]["finished"]
        finally:
            pipeline.TURN_ID.reset(token)

    asyncio.run(check())


def test_production_route_rejects_invalid_local_signature(tmp_path, monkeypatch):
    from simulator import runner

    settings = Settings(_env_file=None, media_routing_approved=True, ai_conversation_enabled=True, recording_enabled=True,
                        gemini_api_key="local-fake-gemini", gemini_model="gemini-3.5-flash", deepgram_api_key="local-fake-deepgram")
    monkeypatch.setattr(runner, "get_signature_v3", lambda *_: b"bad")

    async def check():
        call, peer, *_ = await execute(settings, {"language": "en", "limit_seconds": 40}, "normal", 1, 1, tmp_path,
                                       ROOT / "audio_fixtures", {}, Meter(Budget(Decimal("1")), {}, 1, 512),
                                       hook=no_service_probe)
        assert peer.closed.is_set() and not peer.opened.is_set() and call.started_at is None
        assert call.consent == "pending" and not call.audio and not call.transcript

    asyncio.run(check())
