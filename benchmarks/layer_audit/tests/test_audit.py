import asyncio
import json
import socket
import struct
import subprocess
from contextlib import aclosing, asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from deepgram.listen.v1.client import AsyncV1Client
from google.genai.models import AsyncModels
from google.genai.types import Candidate, Content, GenerateContentConfig, GenerateContentResponse, Part
from pipecat.audio.vad.vad_analyzer import VADState
from pipecat.frames.frames import InputAudioRawFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameProcessor
from websockets.protocol import State

from app.config import Settings
from app.voice.history import caller_text_from_parts
from app.voice import deepgram_speech, pipeline
from app.voice.history import latest_caller_message
from app.voice.prompts import verified_call_state
from app.voice.session import Conversation, ConversationRequest
from benchmarks.layer_audit.context_eval import CASES_FILE, run_focused
from benchmarks.layer_audit.controlled_output import project_tts
from benchmarks.layer_audit.execute import context_control, e2e, llm_controls
from benchmarks.layer_audit.plan import PROMPT_CASES, check_approval
from benchmarks.layer_audit.trace import Trace, capture, flux_wire
from benchmarks.voice_baseline.simulator.planning import Budget, Meter
from benchmarks.voice_baseline.simulator.probe import Evidence


@pytest.fixture(autouse=True)
def deny_external_network(monkeypatch):
    lookup = socket.getaddrinfo

    def local_only(host, *args, **kwargs):
        if host not in (None, "localhost", "127.0.0.1", "::1"):
            raise AssertionError("An offline audit attempted an external connection.")
        return lookup(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", local_only)


def fake_settings():
    return Settings(_env_file=None, live_calls_enabled=False, ai_conversation_enabled=True,
                    media_routing_approved=True, recording_enabled=True,
                    deepgram_api_key="unit-test-key", gemini_api_key="unit-test-key",
                    gemini_model="gemini-3.5-flash")


def test_trace_authorization_and_erasure(tmp_path):
    call = Conversation(ConversationRequest(to="+919000000001"), 60, True, True, consent="pending")
    trace = Trace()
    trace.bind(call)
    trace.event("stt.raw", content={"text": "pre-consent"}, track="test.pcm16", payload=b"before")
    assert not trace.audio and "content" not in trace.events[0]
    call.consent = "granted"
    trace.event("stt.raw", content={"text": "authorized"}, track="test.pcm16", payload=b"saved")
    assert trace.events[-1]["audio"]["offset"] == 0 and trace.audio["test.pcm16"] == b"saved"
    call.consent = "withdrawn"
    trace.event("consent.withdrawal", content={"text": "private"})
    trace.write(tmp_path)
    assert not (tmp_path / "raw").exists()
    data = (tmp_path / "trace.jsonl").read_text(encoding="utf-8")
    assert '"content_revoked": true' in data
    assert all(text not in data for text in ("pre-consent", "authorized", '"private"'))
    assert [event["seq"] for event in trace.events] == list(range(1, 5))


def test_approval_uses_exact_plan_explicit_caller_permission_and_lower_ceiling():
    plan = {"id": "approved-audit", "estimated_upper_usd": "3.38"}
    assert check_approval(plan, "approved-audit", "6.85", historical=True) == Decimal("3.38")
    for token, usd, caller in (("older", "6.85", True), ("approved-audit", "3.37", True),
                              ("approved-audit", "3.38", False), ("approved-audit", "NaN", True)):
        with pytest.raises(ValueError):
            check_approval(plan, token, usd, historical=caller)


@pytest.mark.parametrize("condition", ["first_request_after_app_opening", "after_confirmed_reply", "after_interrupted_reply"])
def test_controls_retain_latest_exact_utterance_and_original_request_shape(condition):
    call, context = context_control(PROMPT_CASES["identity"], condition)
    messages = context.get_messages()
    assert messages[-1] == latest_caller_message(context)
    assert messages[-1]["content"] == PROMPT_CASES["identity"]
    assert ("superseded" in messages[0]["content"]) == (condition == "after_interrupted_reply")
    assert sum(message["role"] == "assistant" for message in messages) == int(condition == "after_confirmed_reply")
    state = verified_call_state(call)
    assert '"recording_notice_played": true' in state and "opening_playback" not in state


class FakeFlux:
    state = State.OPEN

    def __init__(self, value):
        self.value = value
        self.closed = False
        self.responses = []

    async def send(self, data):
        if json.loads(data)["type"] == "Flush":
            self.responses.extend(["{\"type\":\"Flushed\"}", struct.pack("<h", self.value) * 2800,
                                   "{\"type\":\"SpeechMetadata\"}"])

    async def recv(self):
        return self.responses.pop(0)

    async def close(self):
        self.closed = True
        self.state = State.CLOSED


def test_flux_wire_flush_metadata_reuse_and_discard_after_incomplete(monkeypatch):
    sockets = []

    async def connect(*args, **kwargs):
        instance = FakeFlux(1000 + 300 * len(sockets))
        sockets.append(instance)
        return instance

    monkeypatch.setattr(deepgram_speech, "connect", connect)
    settings = fake_settings()
    trace = Trace()
    trace.bind(Conversation(ConversationRequest(to="+919000000001"), 60, True, True, consent="granted"))

    async def work():
        with flux_wire(trace):
            async with deepgram_speech.FluxSpeech(settings) as speech:
                async with aclosing(speech.stream("flux-meena-en", "An opening marker.")) as output:
                    first = b"".join([packet async for packet in output])
                async with aclosing(speech.stream("flux-meena-en", "A distinctive correction.")) as output:
                    assert await anext(output) == first
                assert sockets[0].closed
                async with aclosing(speech.stream("flux-meena-en", "Resume with a new fact.")) as output:
                    second = b"".join([packet async for packet in output])
                assert first != second

    asyncio.run(work())
    sends = [r for r in trace.events if r["event"] == "tts.wire_send" and r["message_type"] == "Speak"]
    assert [r["content"]["text"] for r in sends] == ["An opening marker.", "A distinctive correction.", "Resume with a new fact."]
    assert sends[0]["connection"] == sends[1]["connection"] != sends[2]["connection"]
    assert len([r for r in trace.events if r["event"] == "tts.raw_pcm"]) == 3
    assert len([r for r in trace.events if r["event"] == "tts.event" and r["message_type"] == "SpeechMetadata"]) == 2


def test_flux_socket_open_timeout_is_distinct_from_synthesis_stream_failure(monkeypatch):
    async def connect(*_args, **_kwargs):
        raise TimeoutError("private endpoint detail")

    monkeypatch.setattr(deepgram_speech, "connect", connect)
    trace = Trace()

    async def synthesize():
        with flux_wire(trace):
            async with deepgram_speech.FluxSpeech(fake_settings()) as service:
                async with aclosing(service.stream("flux-meena-en", "Local fixture")) as audio:
                    return [packet async for packet in audio]

    with pytest.raises(deepgram_speech.DeepgramSpeechError):
        asyncio.run(synthesize())
    assert trace.provider_failures == [{"provider": "deepgram_tts", "stage": "websocket_open", "kind": "timeout",
                                        "error_type": "TimeoutError", "turn_id": None, "synthesis_id": None}]
    assert not any(row["event"] == "tts.wire_send" for row in trace.events)


def fake_generate(responses, observed=None):
    async def generate(_client, *, model, contents, config, **kwargs):
        if observed is not None:
            observed.append((model, contents, config))

        async def chunks():
            for token in responses:
                yield GenerateContentResponse(
                    model_version="offline-fixture",
                    candidates=[Candidate(content=Content(role="model", parts=[Part(text=token)]))],
                    usage_metadata={"prompt_token_count": 25, "candidates_token_count": 12},
                )
        return chunks()
    return generate


def test_text_control_runs_real_request_builder_and_preserves_delta_order(monkeypatch):
    observed = []
    monkeypatch.setattr(AsyncModels, "generate_content_stream", fake_generate(
        ["I can help ", "explain a credit note."], observed,
    ))
    trace = Trace()
    settings = fake_settings()
    meter = Meter(Budget(Decimal("1")), {"gemini_input_token": 15_000,
                                       "gemini_output_token": 1024}, 1, 1024)
    result = asyncio.run(llm_controls(settings, {"text_conditions": [("capabilities", "after_interrupted_reply", 1)],
                                                "text_cases": PROMPT_CASES}, meter, trace))
    assert result[0]["generated"] == "I can help explain a credit note."
    sent = observed[0]
    assert "__" not in sent[2].system_instruction and "Verified application state" in sent[2].system_instruction
    assert any("superseded" in part.text for item in sent[1] for part in item.parts)
    assert [v["content"]["candidates"][0]["parts"][0] for v in trace.events if v["event"] == "gemini.delta"] == [
        "I can help ", "explain a credit note.",
    ]


def test_focused_text_runner_uses_one_request_and_keeps_review_criteria_out_of_model_input(monkeypatch, tmp_path):
    case = next(row for row in json.loads(CASES_FILE.read_text(encoding="utf-8")) if row["id"] == "retain-tamil-after-switch")
    observed = []
    monkeypatch.setattr(AsyncModels, "generate_content_stream", fake_generate(["பன்னிரண்டு லட்சம்."], observed))
    plan = {"id": "offline-fixture", "cases": [case], "text_only": True, "text_conditions": [(case["id"], "synthetic", 1)],
            "limits": {"gemini_input_token": 15000, "gemini_output_token": 1024}, "request_limit": 1,
            "output_limit_per_request": 1024, "max_runtime_seconds": 15}
    settings = fake_settings()
    result = asyncio.run(run_focused(settings, plan, Decimal("1"), tmp_path))
    assert result["status"] == "awaiting_review" and result["completed_replies"] == 1
    assert not settings.cascade_opening_context_enabled
    assert len(observed) == 1
    _, contents, configuration = observed[0]
    assert configuration.http_options.retry_options.attempts == 1
    assert '"preferred_language": "ta"' in configuration.system_instruction
    assert len(contents) == 1 and len(contents[0].parts) == 1
    assert caller_text_from_parts([contents[0].parts[0].text]) == case["latest"]
    assert case["expect"] not in configuration.system_instruction
    assert all(case["expect"] not in part.text for message in contents for part in message.parts)


def test_controlled_text_run_preserves_raw_output_and_projects_tts_without_provider_audio(monkeypatch, tmp_path):
    case = {"id": "capabilities", "latest": "What can you do?", "language": "en", "expect": "Relevant help only."}
    observed = []
    deltas = ["I'm Aira, an AI voice assistant from AiraLexo, and I can ", "explain **UPI** payments."]
    monkeypatch.setattr(AsyncModels, "generate_content_stream", fake_generate(deltas, observed))
    plan = {"id": "offline-fixture", "cases": [case], "text_only": True, "project_opening_control": True,
            "text_conditions": [(case["id"], "synthetic", 1)],
            "limits": {"gemini_input_token": 15000, "gemini_output_token": 1024}, "request_limit": 1,
            "output_limit_per_request": 1024, "max_runtime_seconds": 15}
    result = asyncio.run(run_focused(fake_settings(), plan, Decimal("1"), tmp_path))
    assert result["status"] == "awaiting_review" and len(observed) == 1
    row, = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))["rows"]
    assert row["generated"] == "".join(deltas)
    assert row["projected_tts"]["text"] == "I can explain UPI payments."
    assert row["projected_tts"]["flux_speak_texts"] == ["I can explain U P I payments."]
    assert row["projected_tts"]["guard_changes"] == 1


@pytest.mark.parametrize(("caller", "chunks", "spoken"), [
    ("Hi. What can you do?", ["Hel", "lo! I'", "m Ai", "ra, an AI voice assistant from AiraLexo. ", "I can explain invoices."],
     ["I can explain invoices."]),
    ("Hello, why are you calling me?", ["Good ", "morning. I'm Aira. ", "This is a voice assistant test."],
     ["This is a voice assistant test."]),
    ("Hi, can you help me with my business?", ["I'm ", "Aira, and I can help organize bookings."],
     ["I can help organize bookings."]),
    ("Good morning, what questions can I ask?", ["My name is ", "Aira. You can ask about local inventory."],
     ["You can ask about local inventory."]),
    ("வணக்கம். இந்த அழைப்பில் என்ன உதவி செய்ய முடியும்?", ["வண", "க்கம்! நான் ஐ", "ரா. வணிகத் திட்டங்களை விளக்க முடியும்."],
     ["வணிகத் திட்டங்களை விளக்க முடியும்."]),
    ("Hi. இந்த callல என்ன help பண்ண முடியும்?", ["I'm Aira. உங்க business ", "கேள்விகளுக்கு உதவ முடியும்."],
     ["உங்க business கேள்விகளுக்கு உதவ முடியும்."]),
    ("Hi. Please answer in English from now on. What can you help a small shop with?", ["Hello! ", "This is Aira. I can explain stock tracking."],
     ["I can explain stock tracking."]),
    ("Hey there. Who exactly am I speaking with?", ["I'm ", "Aira, an AI voice assistant from AiraLexo."],
     ["I'm Aira, an A I voice assistant from Aira Lexo."]),
    ("வணக்கம். உங்களோட பெயர் என்ன?", ["நா", "ன் ஐரா."], ["நான் ஐரா."]),
    ("Vanakkam, ungala thirumba introduce pannunga.", ["Hello. ", "My name is Aira."], ["Hello.", "My name is Aira."]),
    ("Hi.", ["Hello! ", "I'm Aira."], ["Hello!"]),
])
def test_streamed_opening_guard_for_greetings_and_identity(caller, chunks, spoken):
    call, _ = context_control(caller, "after_interrupted_reply", opening_context=True)
    result = asyncio.run(project_tts(call, chunks))
    assert result["flux_speak_texts"] == spoken
    assert not result["needs_recovery"]


def test_provider_failure_checkpoints_and_duplicate_blocks_are_safe(monkeypatch, tmp_path):
    listened = []
    generated = []

    @asynccontextmanager
    async def listen(_client):
        listened.append(True)
        if len(listened) == 1:
            raise socket.gaierror(11001, "private DNS error detail")
        yield None

    async def generate(_client, *, model, contents, config, **kwargs):
        generated.append(config.http_options.retry_options.attempts)
        raise TimeoutError("private timeout detail")

    monkeypatch.setattr(AsyncV1Client, "connect", listen)
    monkeypatch.setattr(AsyncModels, "generate_content_stream", generate)
    call, _ = context_control("Hi. What can you do?", "first_request_after_app_opening", opening_context=True)
    trace = Trace(tmp_path / "trace-progress.jsonl")
    peer = SimpleNamespace(log=lambda *args, **kwargs: None)
    meter = Meter(Budget(Decimal("1")), {"gemini_input_token": 10000, "gemini_output_token": 2048}, 2, 1024)
    evidence = Evidence(call, peer, meter)

    async def simulate():
        with capture(trace, evidence, use_provider_meter=True):
            with pytest.raises(socket.gaierror):
                async with AsyncV1Client.connect(None):
                    pass
            with pytest.raises(RuntimeError, match="one Deepgram STT connection"):
                async with AsyncV1Client.connect(None):
                    pass
            token = pipeline.TURN_ID.set(call.performance.active.id)
            try:
                for error in (TimeoutError, RuntimeError):
                    with pytest.raises(error):
                        await AsyncModels.generate_content_stream(
                            None, model="test-model", contents=[Content(role="user", parts=[Part(text="test")])],
                            config=GenerateContentConfig(system_instruction="test"),
                        )
            finally:
                pipeline.TURN_ID.reset(token)

    asyncio.run(simulate())
    assert listened == [True] and generated == [1] and meter.requests == 1
    assert [(item["provider"], item["kind"]) for item in trace.provider_failures] == [("deepgram_stt", "dns"), ("gemini", "timeout")]
    assert "private" not in trace.journal.read_text()


@pytest.mark.parametrize(("opening_context", "opening_only", "prepared"), [
    (False, False, False), (True, False, False), (True, True, False), (True, False, True),
])
def test_exact_gemini_to_tts_payload_and_wire_audio_in_signed_simulation(monkeypatch, tmp_path, opening_context, opening_only, prepared):
    class LocalTranscriber(FrameProcessor):
        heard = False

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)
            if isinstance(frame, InputAudioRawFrame) and any(frame.audio) and not self.heard:
                self.heard = True
                message = TranscriptionFrame("Hi. Why are you calling me?", "fixture", "offline", finalized=True)
                message.interruptible = False
                await self.push_frame(message)
                for _ in range(8):
                    await self.push_frame(InputAudioRawFrame(bytes(3200), 8000, 1))

    def build(settings, call, speech):
        return LocalTranscriber(), pipeline.build_gemini(settings, call), pipeline.DeepgramFluxTTSService(settings, speech, call)

    async def quiet(*_):
        return VADState.QUIET

    async def connect(*_, **__):
        return FakeFlux(1300)

    monkeypatch.setattr(pipeline, "build_services", build)
    monkeypatch.setattr(pipeline.SileroVADAnalyzer, "analyze_audio", quiet)
    monkeypatch.setattr(deepgram_speech, "connect", connect)
    deltas = (["Hello! ", "I'm Aira."] if opening_only else
              ["I'm Ai", "ra, an AI voice assistant from AiraLexo, and I can help ", "with **CRM** questions."])
    observed = []
    monkeypatch.setattr(AsyncModels, "generate_content_stream", fake_generate(deltas, observed))
    phase = {"id": "purpose", "kind": "conversation", "seconds": 12}
    trace = Trace()
    meter = Meter(Budget(Decimal("1")), {"stt_minute": 1, "tts_character": 3000,
                                        "gemini_input_token": 24000, "gemini_output_token": 1024}, 1, 1024)
    settings = fake_settings().model_copy(update={"cascade_opening_context_enabled": opening_context})
    pack = None
    out = tmp_path
    if prepared:
        from benchmarks.layer_audit.voice43 import ARMS, arm_settings
        from benchmarks.voice_lab.corpus import FIXTURES
        from benchmarks.voice_lab.lab import read_catalog

        pack = FIXTURES
        scenario = next(row for row in read_catalog() if row["id"] == "purpose")
        scenario["review"] = ["Listen for the verified purpose."]
        phase.update(id="purpose--challenger", scenario=scenario, network="normal", seed=4307)
        settings = arm_settings(fake_settings(), ARMS[2])
        out = tmp_path / phase["id"]
        out.mkdir()
    detail = asyncio.run(e2e(settings, phase, out, trace, meter, tmp_path, paid=prepared, fixture_pack=pack))
    trace.write(out)
    if prepared:
        assert meter.requests == len(observed) == 1
        assert observed[0][2].http_options.retry_options.attempts == 1
        assert observed[0][0] == "gemini-3.8-flash"
        assert observed[0][2].thinking_config.thinking_level.value.casefold() == "low"
        assert detail["fixture_deliveries"][0]["fixture"] == "purpose-01"
        assert detail["fixture_deliveries"][0]["sent_frames"] == detail["fixture_deliveries"][0]["planned_frames"]
    assert detail["outcome"] == ("last_reply_unconfirmed" if opening_only else "completed"), detail["diagnostics"]
    assert detail["stale_playback_count"] == 0
    assert "simulator_stereo" in detail["artifacts"]
    turns = [event for event in trace.events if event.get("turn_id") == 1]
    instruction, = [event["content"]["system_instruction"] for event in turns if event["event"] == "gemini.request"]
    assert ('"opening_playback": "confirmed"' in instruction) is opening_context
    assert [event["content"]["delta"] for event in turns if event["event"] == "text.adapter_in"] == deltas
    submitted = [event["content"]["text"] for event in turns
                 if event["event"] == "tts.wire_send" and event["message_type"] == "Speak"]
    expected = "I can help with C R M questions." if opening_context else (
        "I'm Aira, an A I voice assistant from Aira Lexo, and I can help with C R M questions."
    )
    assert submitted == ([] if opening_only else [expected])
    assert detail["diagnostics"].get("opening_guard_changes", 0) == int(opening_context) + int(opening_only)
    assert detail["diagnostics"].get("recovery_queued", 0) == int(opening_only)
    if opening_only:
        assert sum(event.get("content", {}).get("text") == "Could you say that again?" for event in trace.events
                   if event["event"] == "tts.wire_send" and event["message_type"] == "Speak") == 1
    else:
        assert any(event["event"] == "output.wire" and event.get("audio") for event in turns)
        assert any(event["event"] == "tts.raw_pcm" and event.get("audio") for event in turns)
    assert any(event["event"] == "output.provider_ack" and event["message_type"] == "playedStream" for event in trace.events)
    if prepared:
        from benchmarks.layer_audit.local import write_json
        from benchmarks.layer_audit.voice43 import REVIEW_GATE
        from benchmarks.layer_audit.voice43_report import build_report

        plan = {"id": "offline-prepared", "stage": "4.3", "cases": [scenario], "review_gate": REVIEW_GATE,
                "phases": [{"id": phase["id"], "case": scenario["id"], "arm": "challenger"}]}
        write_json(out / "metrics.json", detail, exclusive=True)
        write_json(tmp_path / "plan.json", plan, exclusive=True)
        write_json(tmp_path / "status.json", {"plan": plan["id"], "status": "awaiting_review", "reserved_usd": "0",
                                             "completed_legs": [phase["id"]]}, exclusive=True)
        html = build_report(tmp_path).read_text(encoding="utf-8")
        assert "Exact Speak payload text" in html and "Simulated stereo playback" in html
        assert "I can help with C R M questions." in html
        assert (out / detail["artifacts"]["simulated_assistant"]).is_file()
        assert "<audio" in (tmp_path / "VOICE43_LISTENING.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("scenario_index", [0, 1, 2, 3, 4, 5, 6, 7])
def test_sana_signed_audio_simulation_reuses_playback_and_consent(monkeypatch, tmp_path, scenario_index):
    from copy import deepcopy

    from benchmarks.voice_baseline.simulator import runner
    from benchmarks.voice_baseline.simulator.fixtures import digest, fixture_key, write_wav
    from benchmarks.voice_lab.sana import SCENARIOS
    from benchmarks.voice_lab.sana_audit import opening_cases
    from benchmarks.voice_lab.sana_corpus import cases
    from app.voice.interview import SANA_SYSTEM_PROMPT
    from app.voice.interview_reply import PROCESS_UNAVAILABLE

    opening = scenario_index in {3, 4}
    adaptive = scenario_index in {2, 3, 4}
    recruitment = scenario_index in {5, 6}
    retry = scenario_index == 7
    if opening:
        case = opening_cases()[scenario_index - 3]
        case["opening_topic"] = "frontend" if scenario_index == 3 else "PostgreSQL"
    else:
        case = cases()[0] if adaptive else deepcopy(SCENARIOS[0 if recruitment or retry else scenario_index])
    if scenario_index == 0 or recruitment or retry:
        case["turns"] = case["turns"][:4]
    if scenario_index == 0:
        from app.services.resume_extraction import extract_resume_in_worker
        from benchmarks.voice_lab.sana_resume_fixtures import make_pdf

        case["turns"][1]["text"] = "Yes, I would like to continue with the interview."
        extracted = extract_resume_in_worker(make_pdf(case["interview"]["resume_text"]), "pdf")
        case["interview"]["resume_text"] = extracted.text
        case["resume_ingestion"] = {"format": extracted.format, "pages": extracted.pages}
    if recruitment:
        case["interview"]["job_description"] += " Use PostgreSQL for data storage."
        case["turns"][-1]["text"] = ("Will the recruiter email me after this?" if scenario_index == 5 else
                                    "Will the recruiter email me after this, and which database does the role use?")
    pack = tmp_path / "fixtures"
    pack.mkdir()
    entries = {}
    for index, turn in enumerate(case["turns"]):
        key = fixture_key(case["id"], index)
        path = pack / (key + ".wav")
        samples = 2400
        write_wav(path, struct.pack("<h", 1000 + 600 * index) * samples)
        entries[key] = {"file": path.name, "reference": turn["text"], "sha256": digest(path.read_bytes()),
                        "samples": samples, "speech_start_sample": 0, "speech_end_sample": samples}
    (pack / "manifest.json").write_text(json.dumps({"entries": entries}), encoding="utf-8")

    class LocalTranscriber(FrameProcessor):
        def __init__(self):
            super().__init__()
            self.heard = set()

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)
            if not isinstance(frame, InputAudioRawFrame) or not any(frame.audio):
                return
            index = round((struct.unpack_from("<h", frame.audio)[0] - 1000) / 600)
            if not 0 <= index < len(case["turns"]) or index in self.heard:
                return
            self.heard.add(index)
            message = TranscriptionFrame(case["turns"][index]["text"], "synthetic", "offline", finalized=True)
            message.metadata.update(frame.metadata)
            message.interruptible = False
            await self.push_frame(message)
            for _ in range(8):
                await self.push_frame(InputAudioRawFrame(bytes(3200), 8000, 1))

    def build(settings, call, speech):
        llm = pipeline.build_gemini(settings, call)
        if retry:
            llm.first_token_timeout = .06
        return LocalTranscriber(), llm, pipeline.DeepgramFluxTTSService(settings, speech, call)

    async def quiet(*_):
        return VADState.QUIET

    voices = []

    async def connect(uri, **_):
        voices.append(parse_qs(urlsplit(uri).query)["model"][0])
        return FakeFlux(1300)

    local_call = runner.local_call
    if scenario_index == 3:
        from app.voice.interview import InterviewState

        advance = InterviewState.advance

        def advance_into_skills(self, elapsed):
            # A long opening can use 20% of the interview clock before the first playback acknowledgement.
            return advance(self, max(elapsed, self.target_seconds * .3))

        monkeypatch.setattr(InterviewState, "advance", advance_into_skills)

    def shortened(*args, **kwargs):
        manager, call = local_call(*args, **kwargs)
        if scenario_index == 0:
            call.interview.personal_test = True
        if not opening:
            call.interview.target_seconds = 32 if adaptive else 10
        return manager, call

    monkeypatch.setattr(runner, "local_call", shortened)
    monkeypatch.setattr(pipeline, "build_services", build)
    monkeypatch.setattr(pipeline.SileroVADAnalyzer, "analyze_audio", quiet)
    monkeypatch.setattr(deepgram_speech, "connect", connect)
    observed = []
    follow_up = "How did you use LangGraph?" if adaptive else "How did you test retries for your API?"
    model_text = ["INTER", "VIEW\nHello! I'm Sana, an AI interview assistant from AiraLexo. "]
    if adaptive:
        model_text.extend(["Our recruiting team will review your application",
                           " details and reach out to you with the next steps. "])
    if scenario_index == 0:
        model_text.extend(["That covers everything I needed for today, so I will pass my notes",
                           " along to the recruitment team. "])
    model_text.append(follow_up)
    if recruitment:
        model_text = (["INTER", "VIEW\nI will pass your request along in my notes for the hiring team."]
                      if scenario_index == 5 else ["MIX", "ED\nThe role uses PostgreSQL for data storage."])
    generate = fake_generate(model_text, observed)
    if retry:
        attempts = []

        async def first_timeout(*args, **kwargs):
            attempts.append(True)
            if len(attempts) == 1:
                await asyncio.sleep(5)
                raise AssertionError("First request should have been cancelled")
            return await generate(*args, **kwargs)

        monkeypatch.setattr(AsyncModels, "generate_content_stream", first_timeout)
    else:
        monkeypatch.setattr(AsyncModels, "generate_content_stream", generate)
    meter = Meter(Budget(Decimal("1")), {"stt_minute": 1, "tts_character": 5000,
                                        "gemini_input_token": 96000, "gemini_output_token": 4096}, 0 if opening else 4, 1024)
    trace = Trace()
    phase = {"id": case["id"], "kind": "conversation", "seconds": 42 if adaptive and not opening else 18,
             "allow_sana_first_token_retry": retry,
             "scenario": case, "network": case["network"] if opening else "normal"}
    detail = asyncio.run(e2e(fake_settings(), phase, tmp_path, trace, meter, tmp_path, paid=True, fixture_pack=pack))
    assert voices and set(voices) == {"flux-rohan-en"}
    if not adaptive:
        assert len(detail["fixture_deliveries"]) == len(case["turns"])
    assert detail["stale_playback_count"] == 0
    assert detail["interview"]["identity_status"] == "confirmed_by_caller"
    if retry:
        sent = [row["content"]["text"] for row in trace.events if row["event"] == "tts.wire_send"
                and row.get("message_type") == "Speak" and row.get("turn_id") == 1]
        assert len(attempts) == 2 and len(observed) == 1
        assert sent == [follow_up]
        assert detail["diagnostics"]["sana_gemini_first_token_retries"] == 1
        assert [request["attempt"] for request in detail["gemini_requests"]] == [1, 2]
        assert detail["gemini_requests_without_final_usage"] == 1
        assert detail["performance"]["completed"] == 1
        assert detail["recording_consent"] == "granted" and detail["artifacts"]["simulator_stereo"]
    elif recruitment:
        sent = [row["content"]["text"] for row in trace.events if row["event"] == "tts.wire_send"
                and row.get("message_type") == "Speak" and row.get("turn_id") == 1]
        assert PROCESS_UNAVAILABLE in sent
        if scenario_index == 5:
            assert sent == [PROCESS_UNAVAILABLE]
            assert not observed and not detail["gemini_requests"]
            assert detail["performance"]["turns"][0]["response_source"] == "application"
        else:
            assert len(observed) == 1
            assert sent == [PROCESS_UNAVAILABLE, "The role uses PostgreSQL for data storage."]
            request = observed[0][1][-1].parts[0].text
            assert "Will the recruiter email me" not in request and "which database does the role use" in request
        assert detail["recording_consent"] == "granted" and detail["artifacts"]["simulator_stereo"]
    elif opening:
        assert detail["status"] == "pass", detail["opening_review"]
        assert detail["recording_consent"] == "granted"
        assert detail["artifacts"]["simulator_stereo"]
        assert all(detail["opening_review"]["checks"].values())
        assert not observed and not detail["gemini_requests"]
        assert len(detail["fixture_deliveries"]) == (4 if scenario_index == 4 else 3)
        assert detail["confirmed"] == [row for row in detail["dialogue"] if row["speaker"] == "assistant"]
        assert len(detail["confirmed"]) == 1
        if scenario_index == 3:
            assert any(row["event"] == "first_interview_question_played" and row["phase"] == "skills"
                       for row in detail["timeline"])
    elif adaptive:
        assert detail["recording_consent"] == "granted"
        assert detail["hard_duration_seconds"] == 630
        assert len(observed) >= 2
        assert detail["diagnostics"]["sana_recruiting_commitments_blocked"] >= 1
        assert all("reach out" not in row.get("content", {}).get("text", "")
                   for row in trace.events if row["event"] == "tts.wire_send")
        assert any(follow_up in row.get("content", {}).get("text", "")
                   for row in trace.events if row["event"] == "tts.wire_send")
        selected = detail["turn_selection"]
        assert [item["reply_label"] for item in selected[:5]] == ["identity", "availability", "recording", "project", "topic-2"]
        assert detail["turns"][4]["reference"] == case["turns"][5]["text"]
        assert (tmp_path / "metadata.json").is_file()
    elif scenario_index == 0:
        assert detail["interview"]["participation"] == "agreed" and detail["recording_consent"] == "granted"
        assert detail["recording_status"] == "mp3_ready" and detail["transcript_status"] == "available"
        assert detail["diagnostics"]["sana_availability_yes"] == 1
        assert detail["diagnostics"]["playback_acknowledged"] >= 3
        recording = tmp_path / detail["artifacts"]["stereo"]
        pcm = subprocess.check_output([fake_settings().ffmpeg_path, "-nostdin", "-v", "error",
                                       "-i", str(recording), "-f", "s16le", "-"], timeout=15)
        samples = tuple(struct.iter_unpack("<hh", pcm))
        assert any(abs(caller) > 100 for caller, _ in samples)
        assert any(abs(sana) > 100 for _, sana in samples)
        traces = list((tmp_path / "scratch" / "store").rglob("personal-test-trace.json"))
        assert len(traces) == 1
        events = json.loads(traces[0].read_text(encoding="utf-8"))["events"]
        assert events
        assert not any("would like to continue" in event.get("text", "") for event in events)
        assert not any("you can record" in event.get("text", "") for event in events)
        assert detail["resume_ingestion"]["provider_request_review"] == {
            "reviewed_requests": 1, "matching_requests": 1, "status": "pass",
        }
        assert detail["interview_report"]["status"] == "complete", detail["investigation"]
        assert detail["interview_report"]["technical_evidence"]
        assert detail["artifacts"]["simulator_stereo"]
        assert len(observed) == 1
        instruction = observed[0][2].system_instruction
        assert instruction.startswith(SANA_SYSTEM_PROMPT + "\n\n")
        assert "You are Sana" in instruction and "at most one job-relevant question" in instruction
        user_parts = [part.text for message in observed[0][1] for part in message.parts]
        assert any("resume_claims_untrusted" in part and "inventory APIs" in part for part in user_parts)
        spoken = [row["content"]["text"] for row in trace.events if row["event"] == "tts.wire_send"
                  and row.get("message_type") == "Speak" and row.get("turn_id") == 1]
        assert spoken[-1] == "How did you test retries for your API?"
        assert any("I don't have confirmed information about recruitment next steps" in part for part in spoken)
        assert not any("pass my notes" in part for part in spoken)
    else:
        assert detail["interview"]["participation"] == "unavailable"
        assert detail["disconnect_reason"] == "candidate_unavailable"
        assert detail["interview_report"]["status"] == "incomplete"
        assert not observed and not detail.get("artifacts")
