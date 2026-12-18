"""Exercise question continuity with synthetic STT and mocked provider transports."""

import base64
import json
import struct
from asyncio import sleep
from time import perf_counter_ns

import pytest
from fastapi.testclient import TestClient
from google.genai.models import AsyncModels
from google.genai.types import Candidate, Content, GenerateContentResponse, Part
from pipecat.frames.frames import (
    InputAudioRawFrame, InterimTranscriptionFrame, TranscriptionFrame,
    VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessor

from app.main import create_app
from app.telephony.base import ConnectionCheck, VerificationState
from app.voice import pipeline
from app.voice.interview import analyze_candidate_turn, interview_report
from app.voice.performance import latency_summary_ns
from tests.test_conversations import STREAM_ID, callback, provider_response, signed, start_fields
from tests.test_arjun_phase353 import commit
from tests.test_interviews import BODY, HEADERS, configured, session


@pytest.mark.parametrize(("phrase", "intent"), [
    ("Um, would you mind repeating the last bit?", "repeat"),
    ("Could I hear the question once more, please?", "repeat"),
    ("The tail end got cut off.", "repeat"),
    ("Once more, please.", "repeat"),
    ("The previous question, kindly.", "repeat"),
    ("Could you say the last part a little slower?", "repeat"),
    ("I didn't catch what you asked about verification.", "repeat"),
    ("What exactly do you mean by test coverage here?", "clarify"),
    ("Could you walk me through what you're asking?", "clarify"),
    ("Can we skip this one?", "skip"),
    ("I repeat that test before every release.", "answer"),
    ("Before deploying, I ran the integration test again.", "answer"),
    ("I missed the deadline for testing the API.", "answer"),
    ("The connection dropped out when the API returned 504.", "answer"),
    ("If the client asks me to repeat the test, I rerun it.", "answer"),
    ("Could you explain the benefits package for this role?", "question"),
])
def test_unseen_question_intents(phrase, intent):
    result = analyze_candidate_turn(phrase, pending_question="Which tests did you use to verify the CRM API?")
    observed = ("repeat" if result.repeat_requested else "clarify" if result.question_clarification else
                "skip" if result.skip_requested else "question" if result.questions else "answer")
    assert observed == intent
    assert bool(result.statements) == (intent == "answer")


def test_unpunctuated_compound_turn_retains_both_parts():
    result = analyze_candidate_turn("could you go over the last question once more which company are you calling from",
                                    pending_question="What did you implement in PostgreSQL?")
    assert result.repeat_requested
    assert result.questions == ("which company are you calling from",)
    assert not result.statements
    mixed = analyze_candidate_turn("I wrote integration tests. Could you repeat the last part? What team is this for?",
                                   pending_question="Which tests ran in CI and why?")
    assert mixed.repeat_requested and mixed.statements == ("I wrote integration tests.",)
    assert mixed.questions == ("What team is this for?",)
    reversed_order = analyze_candidate_turn("which company are you calling from could you repeat that question",
                                             pending_question="What did you implement in PostgreSQL?")
    assert reversed_order.repeat_requested and reversed_order.questions == ("which company are you calling from",)


def test_authorized_report_excludes_repetition_and_retains_independent_answer():
    call = session("skills")
    state = call.interview
    state.agreement, call.consent, state.tracked_answer_turns = "agreed", "granted", True
    original = "How did you use the APIs?"
    state.heard_question(original)
    question = state.outstanding_question
    state.remember_candidate_questions(("What is the team's exact schedule?",))
    repeat = "Could I hear the last part once more?"
    answer = "I added input validation to the ticket API. Would you repeat the question? Have I been selected?"
    call.transcript = [
        call.add_text("assistant", original, "played") | {
            "interview_question": True, "interviewer_question_id": question.id, "interviewer_question_text": original,
        },
        call.add_text("customer", repeat, "final"),
        call.add_text("assistant", original, "played") | {"interview_question": False},
        call.add_text("customer", answer, "final"),
    ]
    replay = commit(call, repeat, segments=(2,))
    assert replay.replay_question is question and not replay.technical_question
    assert state.pending_questions and not state.committed_answers
    mixed = commit(call, answer, segments=(4,))
    assert mixed.replay_question is question and mixed.application_reply
    assert "decision" in mixed.application_reply.lower()
    assert state.outstanding_question is question and state.questions_asked == 1
    report = interview_report(call)
    assert len(report["questions_and_answers"]) == 1
    assert report["questions_and_answers"][0]["question"] == original
    assert [item["transcript_index"] for item in report["questions_and_answers"][0]["answers"]] == [4]


def test_question_retains_exact_deepak_text_across_mocked_media(monkeypatch, tmp_path, provider, capsys):
    responses = iter([
        ["Yes, speaking."],
        ["Yes, I have ten minutes."],
        ["I built a CRM system for support tickets."],
        ["Um, could you go over", "the last bit once more please?"],
        ["Do you mean unit tests or integration tests?"],
        ["The tail end got cut off."],
        ["Could you say the question again? Which company are you calling from?"],
        ["Would you run that by me again? How big is the team?"],
        ["I repeat the integration test before releases to check duplicate tickets."],
        ["Can we skip this one?"],
        ["Could you ask it again? Please don't call me again."],
    ])
    outputs = iter([
        "INTERVIEW I see. Which tests did you use to verify the CRM API?",
        "INTERVIEW I don't have confirmed details on team size. How did you deploy Redis?",
        "INTERVIEW Right, before each release. What did you use to monitor errors?",
        "INTERVIEW How did you handle authentication?",
    ])
    model_calls, deepak = [], []

    class RecognitionFixture(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if not isinstance(frame, InputAudioRawFrame) or not any(frame.audio):
                await self.push_frame(frame, direction)
                return
            parts = next(responses)
            await self.push_frame(VADUserStartedSpeakingFrame(start_secs=.16))
            await self.push_frame(InterimTranscriptionFrame(parts[0], "fixture", "now"))
            await self.push_frame(frame, direction)
            await self.push_frame(VADUserStoppedSpeakingFrame())
            for index, part in enumerate(parts):
                await sleep(.04)
                result = TranscriptionFrame(part, "fixture", "now", finalized=index == len(parts) - 1)
                result.metadata.update(frame.metadata)
                result.interruptible = False
                await self.push_frame(result)

    async def generate(_client, *, model, contents, config):
        model_calls.append(contents[-1].parts[0].text)
        text = next(outputs)

        async def chunks():
            yield GenerateContentResponse(candidates=[Candidate(content=Content(
                role="model", parts=[Part(text=text)],
            ))])

        return chunks()

    async def synthesize(_speech, model, text):
        deepak.append((model, text))
        yield struct.pack("<h", 650) * 320

    monkeypatch.setattr(AsyncModels, "generate_content_stream", generate)
    monkeypatch.setattr(pipeline.FluxSpeech, "stream", synthesize)
    monkeypatch.setattr(pipeline, "build_services", lambda settings, call, speech: (
        RecognitionFixture(), pipeline.build_gemini(settings, call),
        pipeline.DeepgramFluxTTSService(settings, speech, call),
    ))
    provider.handler = provider_response
    settings = configured(tmp_path, sana_live_enabled=True, sana_organization="Example Systems",
                          sana_tts_english_model="flux-deepak-en")
    app = create_app(settings=settings, http_transport=provider.transport())
    manager = app.state.conversations
    manager.interview_provider_checks = {name: ConnectionCheck(VerificationState.VERIFIED, "offline")
                                         for name in ("deepgram_stt", "deepgram_tts", "gemini")}
    original = "Which tests did you use to verify the C R M API?"
    with TestClient(app) as client:
        started = client.post("/api/interviews", json=BODY | {"recording_mode": "disabled"}, headers=HEADERS)
        assert started.status_code == 202, started.json()
        call = manager.get(started.json()["id"])
        state = call.interview
        assert callback(client, "answer", call.id).status_code == 200
        path = f"/ws/telephony/plivo/{call.id}"
        with client.websocket_connect(path, headers=signed(path)) as websocket:
            websocket.send_json(start_fields())

            def checkpoint():
                for _ in range(700):
                    event = websocket.receive()
                    assert event["type"] == "websocket.send", (call.disconnect_reason, call.error, call.diagnostics)
                    packet = json.loads(event["text"])
                    if packet["event"] == "checkpoint":
                        return packet["name"]
                pytest.fail("No playback checkpoint")

            def ack(name):
                websocket.send_json({"event": "playedStream", "streamId": STREAM_ID, "name": name})

            def speak():
                payload = base64.b64encode(b"\x90" * 160).decode()
                websocket.send_json({"event": "media", "media": {"payload": payload}})

            ack(checkpoint())
            speak()
            ack(checkpoint())
            speak()
            ack(checkpoint())
            assert not model_calls
            speak()
            stale = checkpoint()
            question = state.outstanding_question
            assert deepak[-2:] == [("flux-deepak-en", "I see."), ("flux-deepak-en", original)]
            assert len(model_calls) == 1 and '"acknowledge_completed_answer":true' in model_calls[0]
            assert question.spoken == original and not question.acknowledged
            assert state.questions_asked == 1
            prior_evidence = [item.public() for item in state.requirements]
            speak()
            replay = checkpoint()
            ack(stale)
            ack(replay)
            ack(replay)
            assert len(model_calls) == 1
            assert deepak[-1] == ("flux-deepak-en", original)
            speak()
            ack(checkpoint())
            assert " ".join(text for _, text in deepak[-2:]) == (
                "Either type of test is fine. Tell me which you used and what it checked."
            )
            speak()
            ack(checkpoint())
            assert deepak[-1][1] == original
            speak()
            ack(checkpoint())
            assert deepak[-2:] == [
                ("flux-deepak-en", "I'm calling on behalf of Example Systems."),
                ("flux-deepak-en", original),
            ]
            assert len(model_calls) == 1
            speak()
            ack(checkpoint())
            assert len(model_calls) == 2 and "How big is the team?" in model_calls[-1]
            assert '"acknowledge_completed_answer":false' in model_calls[-1]
            assert deepak[-2:] == [
                ("flux-deepak-en", "I don't have confirmed details on team size."),
                ("flux-deepak-en", original),
            ]
            assert state.outstanding_question is question and state.questions_asked == 2
            assert [item.public() | {"played_question_count": 0} for item in state.requirements] == [
                item | {"played_question_count": 0} for item in prior_evidence
            ]
            speak()
            ack(checkpoint())
            assert state.outstanding_question.id > question.id
            assert deepak[-2:] == [
                ("flux-deepak-en", "Right, before each release."),
                ("flux-deepak-en", "What did you use to monitor errors?"),
            ]
            assert '"acknowledge_completed_answer":true' in model_calls[-1]
            speak()
            ack(checkpoint())
            assert deepak[-1][1] == "How did you handle authentication?"
            speak()
            ack(checkpoint())
            assert call.opted_out and call.disconnect_reason == "opt_out"
            assert call.consent == "not_requested" and not call.audio and not call.transcript
            assert len(model_calls) == 4
            assert [text for _, text in deepak].count(original) == 5
            assert [text for _, text in deepak].count("I see.") == 1
            websocket.send_json({"event": "stop", "streamId": STREAM_ID})

    repeat_turns = [turn for turn in call.performance.turns.values() if turn.replay_question is question]
    assert len(repeat_turns) == 4
    assert all(turn.interviewer_question_id == question.id and turn.outcome == "completed" for turn in repeat_turns)
    assert call.diagnostics["ignored_playback_events"] >= 2
    plain_repeats = [turn for turn in repeat_turns if turn.response_source == "application"]
    assert all("gemini_started" not in turn.marks for turn in plain_repeats)
    generated_answers = [turn for turn in call.performance.turns.values()
                         if turn.input_intent == "answer" and "gemini_started" in turn.marks and "audio_sent" in turn.marks]
    assert len(generated_answers) == 2
    with capsys.disabled():
        print("Phase 3.5.5 mocked repeat latency", json.dumps({
            label: latency_summary_ns([turn.marks[end] - turn.marks["user_finalized"] for turn in plain_repeats])
            for label, end in (("finalized_to_intent", "intent_classified"), ("finalized_to_first_audio_write", "audio_sent"))
        }))
        print("Phase 3.5.9 mocked acknowledgment-to-wire check", json.dumps(latency_summary_ns([
            turn.marks["audio_sent"] - turn.marks["user_finalized"] for turn in generated_answers
        ])))


def test_question_intent_processing_latency(capsys):
    question = "Which tests did you use to verify the CRM API?"
    examples = ("May I hear the last bit again?", "That last part got cut off.", "Could you clarify that?",
                "Can we skip this one?", "What team is the role in?", "I run a regression test after each deploy.")
    samples = []
    for _ in range(200):
        for text in examples:
            start = perf_counter_ns()
            analyze_candidate_turn(text, pending_question=question)
            samples.append(perf_counter_ns() - start)
    with capsys.disabled():
        ordered = sorted(samples)
        print("Phase 3.5.5 intent-only latency", json.dumps({
            "n": len(ordered), "median_us": ordered[len(ordered) // 2] / 1000,
            "p95_us": ordered[int(.95 * len(ordered)) - 1] / 1000,
        }))
