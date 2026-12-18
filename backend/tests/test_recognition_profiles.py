"""Phase 3B checks use the installed SDK encoder and never contact a provider."""

import asyncio
import struct
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from deepgram.listen.v1.types import ListenV1Results
from pipecat.clocks.system_clock import SystemClock
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.utils.asyncio.task_manager import TaskManager
from pydantic import ValidationError

from app.voice.audio_quality import InboundAudioLevels
from app.voice.deepgram_speech import FluxSpeech, synthesis_model
from app.voice.pipeline import build_services
from app.voice.recognition import DetectedLanguage, VOCABULARY
from app.voice.session import Conversation, ConversationRequest
from conftest import ALLOWED, make_settings


def settings(**extra):
    return make_settings(deepgram_api_key="fake-stt", gemini_api_key="fake-gemini", gemini_model="gemini-3.5-flash", **extra)


@pytest.mark.parametrize(("profile", "language", "hints"), [
    ("indian_english", "en-IN", []),
    ("tamil", "ta", []),
    ("tanglish", "multi", ["en", "ta"]),
    ("automatic", "multi", []),
])
def test_installed_deepgram_sdk_serializes_actual_profile(profile, language, hints, monkeypatch):
    app = settings(stt_endpointing_ms=600, stt_utterance_end_ms=1000)
    call = Conversation(ConversationRequest(to=ALLOWED, language="ta", recognition_profile=profile,
                                           vocabulary_group="business"), 180, False, False)
    stt, gemini, _ = build_services(app, call, FluxSpeech(app))
    captured = []

    @asynccontextmanager
    async def capture(url, **_):
        captured.append(url)
        yield object()

    monkeypatch.setattr("deepgram.listen.v1.client.websockets_client_connect", capture)

    async def connect():
        async with stt._client.listen.v1.connect(**stt._build_connect_kwargs()):
            pass

    monkeypatch.setattr(stt, "_connect", connect)

    async def setup():
        await stt.setup(FrameProcessorSetup(clock=SystemClock(), task_manager=TaskManager(), pipeline_worker=None,
                                           audio_in_sample_rate=8000, audio_out_sample_rate=8000))

    asyncio.run(setup())
    url = urlsplit(captured[0])
    wire = parse_qs(url.query)
    assert (url.hostname, url.path) == ("api.in.deepgram.com", "/v1/listen")
    assert wire["model"] == ["nova-3"]
    assert wire["language"] == [language]
    assert wire.get("language_hint", []) == hints
    assert wire["keyterm"] == list(VOCABULARY["business"])
    assert wire["channels"] == ["1"] and wire["sample_rate"] == ["8000"]
    assert wire["encoding"] == ["linear16"] and wire["mip_opt_out"] == ["true"]
    assert wire["smart_format"] == wire["interim_results"] == wire["punctuate"] == ["true"]
    assert wire["utterance_end_ms"] == ["1000"] and wire["endpointing"] == ["600"]
    assert "Start language preference: ta." in gemini._settings.system_instruction
    assert synthesis_model(app, "Hello") == app.deepgram_tts_english_model
    assert synthesis_model(app, "நன்றி.") == app.deepgram_tts_tamil_model


def test_baseline_omits_optional_prompting_and_uses_existing_turn_settings():
    app = settings()
    call = Conversation(ConversationRequest(to=ALLOWED, language="ta"), 180, False, False)
    stt, gemini, _ = build_services(app, call, FluxSpeech(app))
    wire = stt._build_connect_kwargs()
    assert wire["language_hint"] == ["en", "ta"]
    assert wire["endpointing"] == "600"
    assert "utterance_end_ms" not in wire and "keyterm" not in wire
    assert call.recognition["profile"] == "tanglish"
    assert call.recognition["vad_stop_seconds"] == 0.65
    assert call.recognition["turn_stop_seconds"] == 1.45
    assert call.recognition["turn_timeout_seconds"] == 4
    assert gemini._settings.thinking is None


@pytest.mark.parametrize("overrides", [
    {"stt_default_profile": "hindi"},
    {"stt_default_vocabulary": "custom-personal-data"},
    {"stt_endpointing_ms": 100},
    {"stt_utterance_end_ms": 400},
    {"stt_vad_stop_seconds": .9, "stt_turn_stop_seconds": .6},
    {"gemini_thinking_level": "unsupported"},
])
def test_invalid_recognition_settings_are_rejected(overrides):
    with pytest.raises(ValidationError):
        settings(**overrides)


def test_unmapped_provider_language_preserves_transcript(monkeypatch):
    app = settings()
    call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
    stt, *_ = build_services(app, call, FluxSpeech(app))
    message = ListenV1Results.model_construct(channel={"alternatives": [{
        "transcript": "An uninterrupted transcript", "languages": ["new-provider-tag", "ta"], "words": [],
    }]})
    passed = []

    async def capture(_, result):
        passed.append(result.channel.alternatives[0])

    monkeypatch.setattr("pipecat.services.deepgram.stt.DeepgramSTTService._on_message", capture)
    asyncio.run(stt._on_message(message))
    assert passed[0].languages == ["ta"]
    assert passed[0].transcript == "An uninterrupted transcript"


def test_language_diagnostic_requires_credible_evidence():
    detected = DetectedLanguage()

    def result(tags, confidence=0.95):
        alternative = SimpleNamespace(words=[SimpleNamespace(language=tag, confidence=confidence) for tag in tags])
        return SimpleNamespace(channel=SimpleNamespace(alternatives=[alternative]))

    assert detected.observe(result(["ta"])) is None
    assert detected.observe(result(["ta"] * 4)) == "ta"
    assert detected.observe(result(["en", "en"])) == "ta"
    assert detected.observe(result(["en"] * 4, 0.1)) == "ta"
    assert detected.observe(result(["hi"] * 5)) == "ta"
    assert detected.observe(None) == "ta"
    assert detected.observe(result(["en", "en", "ta", "ta"])) == "mixed"
    assert detected.observe(result(["en-IN"] * 4)) == "en"


def test_pcm_metrics_preserve_stt_input_and_do_not_retain_audio(monkeypatch):
    from pipecat.services.deepgram.stt import DeepgramSTTService

    received = []
    pcm = struct.pack("<4h", 1000, -1000, 32124, 0)
    quiet = struct.pack("<4h", 0, -20, 0, 20)

    async def accept(_, audio):
        received.append(audio)
        yield None

    monkeypatch.setattr(DeepgramSTTService, "run_stt", accept)
    app = settings()
    call = Conversation(ConversationRequest(to=ALLOWED), 180, False, False)
    stt, *_ = build_services(app, call, FluxSpeech(app))

    async def send():
        async for _ in stt.run_stt(pcm):
            pass
        async for _ in stt.run_stt(quiet):
            pass

    asyncio.run(send())
    assert received == [pcm, quiet]
    levels = call.public()["inbound_audio_levels"]
    assert levels["samples"] == 8 and levels["codec_full_scale_samples"] == 1
    assert levels["active_rms_dbfs"] > levels["quiet_rms_dbfs"]
    assert not call.audio
    assert InboundAudioLevels().public() is None


def test_finalized_segment_during_a_pause_waits_for_the_turn_analyzer(monkeypatch):
    from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
    from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy

    async def test():
        strategy = TurnAnalyzerUserTurnStopStrategy(turn_analyzer=SimpleNamespace())
        stops = []

        async def report():
            stops.append("complete")

        monkeypatch.setattr(strategy, "report_user_turn_stopped", report)
        strategy._vad_user_speaking = True
        await strategy.process_frame(TranscriptionFrame("Please check", "", "", finalized=True))
        assert stops == []
        await strategy.process_frame(InterimTranscriptionFrame("the appointment", "", ""))
        assert not strategy._transcript_finalized
        strategy._turn_complete = True
        await strategy.process_frame(TranscriptionFrame("the appointment after lunch", "", "", finalized=True))
        assert stops == ["complete"]

    asyncio.run(test())
