import asyncio
import base64
import json
from collections import deque
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

from app.api.sana_microphone import snapshot
from app.voice import pipeline
from app.voice.history import prepare_caller_turn
from app.voice.recording_consent import spoken_decision
from benchmarks.voice_lab import sana_phase3_stt
from benchmarks.voice_lab.sana_phase3_stt import ADAPTERS, configure_keyterms, word_errors
from tests.test_interviews import session


IDENTITY_CASES = (
    ("Yes.", "yes"), ("Speaking.", "yes"), ("Yeah, that's me.", "yes"), ("Correct.", "yes"),
    ("Yes, tell me.", "yes"), ("Yes, please tell me.", "yes"), ("Yep, go ahead.", "yes"),
    ("Hello, yes, speaking.", "yes"), ("Uh, yes, that's me.", "yes"), ("This is Kishore.", "yes"),
    ("Yes, you are speaking with Kishore.", "yes"), ("Kishore here.", "yes"), ("Kishore speaking.", "yes"),
    ("My name is Kishore.", "yes"), ("I'm Kishore.", "yes"), ("Yes, Kishore.", "yes"),
    ("No, this is someone else.", "no"), ("Wrong number.", "no"), ("This is not Kishore.", "no"),
    ("That's not me.", "no"), ("No.", "no"), ("Yes, Kishore is my brother.", "unclear"),
    ("This is Kishore's brother.", "unclear"), ("Yes, I'm Kiran.", "unclear"),
    ("Yes, he's here. I'll get him.", "unclear"), ("Yes, but not me.", "unclear"),
    ("Yes, no.", "unclear"), ("Yes, this is a wrong number.", "unclear"),
    ("Yes, Kishore is not available.", "unclear"), ("Maybe.", "unclear"), ("Not sure.", "unclear"),
    ("Yeah, I guess.", "unclear"), ("Kishore?", "unclear"), ("Is this for Kishore?", "unclear"),
    ("Please wait one minute.", "unclear"), ("Kishore", "unclear"), ("Hello.", "connection_check"),
    ("Uh, um.", "unclear"), ("", "unclear"), ("Who is calling?", "who_is_calling"),
)


@pytest.mark.parametrize(("reply", "expected"), IDENTITY_CASES)
def test_phase3_opening_classifies_synthetic_identity_text(reply, expected):
    state = session().interview
    state.application = state.application.model_copy(update={"candidate_name": "Kishore"})
    assert state.gate_decision(reply) == expected


@pytest.mark.parametrize(("reply", "expected"), [
    ("Yes, I can continue.", "yes"), ("Yes, tell me.", "yes"), ("I am free now.", "yes"),
    ("Yes if it takes only a minute.", "unclear"), ("Could you explain what this is about?", "purpose_question"),
    ("Call me later.", "unavailable"), ("No, thank you.", "no"), ("", "unclear"),
])
def test_phase3_participation_is_separate(reply, expected):
    assert session("availability").interview.gate_decision(reply) == expected


@pytest.mark.parametrize(("reply", "expected"), [
    ("Yes, you can record.", "granted"), ("Yes if it is only audio.", "unclear"),
    ("", "unclear"), ("Do not record this call.", "declined"),
])
def test_phase3_recording_permission(reply, expected):
    assert spoken_decision(reply) == expected


def test_cross_question_preserves_candidate_evidence_without_advancing_the_planner():
    call = session("requirements")
    question = {"role": "user", "content": "I designed the APIs and added retry tests. How do you handle deployment?"}
    context = prepare_caller_turn(call, LLMContext([question]), question).messages[0]["content"]
    assert "APIs" in call.interview.latest_evidence
    planner = json.loads(context.split("\n", 2)[1])
    assert planner["candidate_question_pending"] and planner["next_jd_requirement"] is None
    assert question["content"] in context


def test_candidate_correction_takes_priority_without_rewriting_the_numbers():
    call = session("requirements")
    message = {"role": "user", "content": "The team wrote twelve tests. Actually, I personally wrote seven and my colleague wrote five."}
    context = prepare_caller_turn(call, LLMContext([message]), message).messages[0]["content"]
    planner = json.loads(context.split("\n", 2)[1])
    assert planner["candidate_correction_pending"] and planner["next_jd_requirement"] is None
    assert message["content"] in context


def test_diagnostic_text_is_opt_in_local_only_and_absent_from_public_call():
    call = session()
    call.speech_audit = deque(maxlen=2)
    call.audit_speech("provider_final", text="ordinary caller speech")
    assert not call.speech_audit
    call.interview.local_microphone = True
    for text in ("first", "second", "third"):
        call.audit_speech("provider_final", text=text)
    assert [event["text"] for event in snapshot(call)["speech_audit"]] == ["second", "third"]
    assert "speech_audit" not in call.public(live=True)
    assert not call.can_retain_transcript and not call.audio


def test_packet_metrics_count_gaps_and_drop_duplicate_inbound_chunks():
    async def check():
        call = session()
        serializer = pipeline.TrackedPlivoSerializer(call)
        await serializer.setup(SimpleNamespace(audio_in_sample_rate=8000))
        serializer.accepting_audio = True
        for chunk, size, expected in ((7, 160, True), (9, 80, True), (9, 160, False)):
            frame = await serializer.deserialize(json.dumps({
                "event": "media", "streamId": call.stream_id,
                "media": {"track": "inbound", "chunk": chunk, "payload": base64.b64encode(b"\xff" * size).decode()},
            }))
            assert bool(frame) == expected
        assert call.diagnostics["inbound_missing_chunks"] == 1
        assert call.diagnostics["inbound_non_20ms_packets"] == 1
        assert call.diagnostics["inbound_duplicate_or_out_of_order"] == 1
    asyncio.run(check())


def test_provider_adapters_decode_distinct_event_protocols():
    nova, flux, sarvam = (ADAPTERS[key] for key in ("nova-baseline", "flux", "sarvam"))
    assert "/v1/listen" in nova.uri(8000, "mulaw") and "endpointing=600" in nova.uri(8000, "mulaw")
    assert "/v2/listen" in flux.uri(8000, "mulaw") and flux.packet_ms == 80
    assert "/speech-to-text-realtime/ws" in sarvam.uri(8000, "mulaw")
    assert json.loads(sarvam.frame(b"\xff")) == {"event": "audio_input", "audio": "/w=="}
    assert nova.final({"type": "Results", "is_final": True, "channel": {"alternatives": [{"transcript": "yes"}]}}) == ("yes", False)
    assert flux.final({"type": "TurnInfo", "event": "EagerEndOfTurn", "transcript": "yes"}) is None
    assert flux.final({"type": "TurnInfo", "event": "EndOfTurn", "transcript": "yes"}) == ("yes", True)
    assert sarvam.final({"event": "transcript.final", "text": "yes"}) == ("yes", True)
    assert word_errors("I wrote seven tests", "I wrote eleven tests")["wer"] == .25


def test_nova_requires_an_acknowledgement_that_matches_the_configured_terms():
    class Socket:
        async def send(self, data):
            assert json.loads(data) == {"type": "Configure", "keyterms": ["PostgreSQL"]}

        async def recv(self):
            return json.dumps({"type": "ConfigureSuccess", "keyterms": []})

    with pytest.raises(RuntimeError, match="different vocabulary"):
        asyncio.run(configure_keyterms(Socket(), ("PostgreSQL",)))


def test_flux_silence_can_end_cleanly_without_a_recognized_turn(monkeypatch):
    async def replay():
        ended = asyncio.Event()

        class Socket:
            async def send(self, frame):
                if isinstance(frame, str):
                    assert json.loads(frame) == {"type": "CloseStream"}
                    ended.set()

            async def __aiter__(self):
                yield '{"type":"Connected"}'
                await ended.wait()

        @asynccontextmanager
        async def local_socket(*_args, **_kwargs):
            yield Socket()

        monkeypatch.setattr(sana_phase3_stt, "connect", local_socket)
        result = await sana_phase3_stt.transcribe(ADAPTERS["flux"], b"\xff" * 640, "synthetic", 8000, "mulaw", ())
        assert result["transcript"] == "" and result["endpoint_after_stream_start_ms"] == []

    asyncio.run(replay())
