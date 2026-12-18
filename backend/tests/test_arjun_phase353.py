"""Offline checks at the interview router, media boundary and report builder."""

import asyncio
import json
from array import array
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import AggregatedTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext

from app.voice import pipeline
from app.voice.history import prepare_caller_turn
from app.voice.interview import analyze_candidate_turn, interview_report
from app.voice.interview_recording import StereoRecording
from app.voice.performance import VoicePerformance
from app.voice.phase_audit import VoicePhaseAudit
from tests.conftest import make_settings
from tests.test_interviews import acknowledge_gate, gate_result, replay_gate_pcm, session, setup_gate_replay


def commit(call, text, *, segments=()):
    turn = call.performance.begin()
    message = {"role": "user", "content": text}
    turn.user_message_id = id(message)
    prepare_caller_turn(call, LLMContext([message]), message, transcript_segments=segments)
    return turn


@pytest.mark.parametrize(("company", "practice", "expected"), [
    ("Example Systems", False, "I'm calling on behalf of Example Systems."),
    ("Wipro", True, "Wipro is the company in this practice interview."),
    (None, False, "I don't have a verified recruiting company to share for this screening."),
])
def test_company_routes_to_exact_deepak_input(monkeypatch, company, practice, expected):
    async def check():
        call = session("skills")
        state = call.interview
        state.identity = "confirmed_by_caller"
        state.organization = company
        state.organization_verified = bool(company)
        state.personal_test = practice
        settings = make_settings(deepgram_api_key="offline", sana_tts_english_model="flux-deepak-en")
        turn = commit(call, "Okay. So what company are you calling from? What's the exact role are you looking for?")
        assert turn.application_reply.startswith(expected)
        assert "Full Stack Developer" in turn.application_reply
        assert len(turn.candidate_question_ids) == 2
        captures = []

        async def capture(_speech, model, text):
            captures.append((model, text))
            yield bytes(320)

        async def noop(*_args, **_kwargs):
            pass

        async def send_text(service, frame, context_id):
            assert [chunk async for chunk in service.run_tts(frame.text, context_id)]

        monkeypatch.setattr(pipeline.FluxSpeech, "stream", capture)
        monkeypatch.setattr(pipeline.TTSService, "_handle_aggregated_text", send_text)
        tts = pipeline.DeepgramFluxTTSService(settings, pipeline.FluxSpeech(settings), call)
        for name in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_tts_usage_metrics"):
            monkeypatch.setattr(tts, name, noop)
        turn.response_source = "application"
        tts.reply_id = turn.id
        await tts._handle_aggregated_text(AggregatedTextFrame(turn.application_reply, "sentence"), "offline")
        assert captures == [("flux-deepak-en", turn.application_reply)]
    asyncio.run(check())


def test_interrupted_question_survives_and_duplicate_ack_is_ignored():
    async def check():
        call = session("skills")
        serializer = pipeline.TrackedPlivoSerializer(call)
        await serializer.setup(SimpleNamespace(audio_in_sample_rate=8000))
        first = commit(call, "What's the package of this role?")
        assert "salary" in first.application_reply
        first.finish("cancelled", "interrupted")
        recovery = commit(call, "Can you hear me on your side?")
        assert recovery.acknowledge_connection and recovery.candidate_question_ids == first.candidate_question_ids
        assert recovery.application_reply == first.application_reply
        for name, turn in (("stale", first), ("current", recovery), ("current", recovery)):
            if name not in serializer.pending and turn.outcome != "completed":
                serializer.pending[name] = {"_turn_id": turn.id, "_context_text": turn.application_reply}
            await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": name}))
            if turn is first:
                assert call.interview.pending_questions
        assert not call.interview.pending_questions
        assert call.diagnostics["playback_acknowledged"] == 1
    asyncio.run(check())


def test_repeat_and_conflicting_technical_answer_use_the_same_topic():
    call = session("skills")
    call.interview.heard_question("How did you handle data consistency in MongoDB?")
    turn = commit(call, "Sorry. Can you say one more time?")
    assert turn.replay_question is call.interview.outstanding_question
    assert turn.replay_question.spoken == "How did you handle data consistency in MongoDB?"
    assert not call.interview.latest_evidence
    answer = "I use a Python framework, which is called TypeScript."
    analysis = analyze_candidate_turn(answer)
    assert analysis.statements == (answer,)
    assert analysis.needs_review
    assert commit(call, answer).application_reply == "What framework did you use for the Python backend?"


def test_pending_question_keeps_the_latest_clarifying_answer_in_model_context():
    call = session("skills")
    commit(call, "What would I work on in the first month?")
    latest = {"role": "user", "content": "I meant the backend API work."}
    turn = call.performance.begin()
    turn.user_message_id = id(latest)
    payload = prepare_caller_turn(call, LLMContext([latest]), latest).get_messages()[0]["content"]
    reference = json.JSONDecoder().raw_decode(payload.split("\n", 1)[1])[0]
    assert reference["unanswered_candidate_request"] == "What would I work on in the first month?"
    assert payload.endswith(latest["content"])


def test_report_uses_the_committed_turn_with_its_original_segment_references():
    call = session("skills")
    state = call.interview
    state.agreement, call.consent = "agreed", "granted"
    state.tracked_answer_turns = True
    call.transcript = [
        call.add_text("assistant", "How did you use the APIs?", "played"),
        call.add_text("customer", "Sorry, can you come again?", "final"),
        call.add_text("customer", "Okay. That makes sense.", "final"),
        call.add_text("customer", "Which company are you calling from?", "final"),
        call.add_text("customer", "I built the FastAPI routes", "final"),
        call.add_text("customer", "for retrying ticket updates.", "final"),
    ]
    for index in [2, 3, 4]:
        commit(call, call.transcript[index - 1]["text"], segments=(index,))
    commit(call, "I built the FastAPI routes for retrying ticket updates.", segments=(5, 6))
    report = interview_report(call)
    assert report["questions_and_answers"][0]["answers"][0]["transcript_indices"] == [5, 6]
    assert len(report["questions_and_answers"][0]["answers"]) == 1
    assert [item["transcript_index"] for item in report["technical_evidence"]] == [5]


@pytest.mark.parametrize(("acknowledged", "reason"), [(True, "provider_hangup"), (False, "media_disconnected")])
def test_screening_completion_and_farewell_survive_transport_end(monkeypatch, acknowledged, reason):
    async def check():
        call, monitor, serializer, _, _, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.phase, state.agreement, call.consent = "candidate_questions", "agreed", "granted"
        call.transcript = [call.add_text("assistant", "How did you use APIs?", "played"),
                           call.add_text("customer", "I built a ticket route that validates requests.", "final")]
        state.last_question = "Do you have any questions about the role?"
        assert state.candidate_finished("No. No. I don't have any questions. So are you complete your process? Call?")
        await monitor.close_interview("interview_candidate_finished", "Thanks for chatting with me today. Take care!")
        await monitor.close_interview("interview_target_reached", "Second goodbye")
        assert prompts == ["sana_closing"]
        if acknowledged:
            serializer.pending["closing"] = {"_closing": True}
            await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": "closing"}))
        call.end(reason)
        report = interview_report(call)
        assert report["status"] == "complete"
        assert report["completion_reason"] == "interview_candidate_finished"
        assert report["farewell_delivery"] == ("acknowledged" if acknowledged else "unconfirmed")
        assert report["transport_end_reason"] == reason
    asyncio.run(check())


def test_bursty_outbound_recording_does_not_move_inbound_or_extend_wall_time():
    timeline = StereoRecording(0)
    incoming = array("h", [1000] * 160).tobytes()
    outgoing = array("h", [2000] * 160).tobytes()
    for i in range(50):
        timeline.add(incoming, (i + 1) * 20_000_000, outbound=False)
        if i == 9:
            for _ in range(20):
                timeline.add(outgoing, 200_000_000, outbound=True, generation=0)
    pcm = array("h", timeline.finish(1_000_000_000))
    assert len(pcm) == 16_000
    assert set(pcm[::2]) == {1000}
    assert pcm[1::2].count(2000) == 3200


def test_timing_uses_same_turn_and_generation_and_matches_gate_attempts():
    perf = VoicePerformance(epoch=0)
    perf.speech["speech_end"] = 100_000_000
    old = perf.begin()
    old.finish("cancelled", "interrupted")
    perf.audio_written(old, 0, 300_000_000)
    assert "audio_sent" not in old.marks
    barge = perf.interrupt(0)
    perf.speech["speech_end"] = barge["interrupt_accepted"] + 500_000_000
    current = perf.begin()
    current.generation = 1
    perf.audio_written(current, 0, perf.speech.get("speech_end", 0))
    sent = current.marks["speech_end"] + 2_000_000_000
    perf.audio_written(current, 1, sent)
    actual = perf.public()["latency"]
    assert actual["end_to_end"]["n"] == 1 and actual["end_to_end"]["median_ms"] == 2000
    assert actual["interruption_to_replacement_write"]["median_ms"] == 2500
    assert "confirmed_first_write" not in actual
    audit = VoicePhaseAudit(0)
    audit.gate(2, "availability", "last_final", stamp=10, attempt=1)
    audit.gate(2, "availability", "aggregation_finished", stamp=20, attempt=2)
    assert audit.public()["latency"]["opening_final_to_aggregation"]["n"] == 0


@pytest.mark.parametrize(("parts", "decision"), [
    (("We can start", "now itself"), "agreed"),
    (("Yes, I can spare ten minutes",), "agreed"),
    (("I've got ten minutes", "but not right now"), "unavailable"),
    (("Sure, proceed", "if it isn't recorded"), "pending"),
])
def test_unfamiliar_split_availability_keeps_recording_separate(monkeypatch, parts, decision):
    async def check():
        call, monitor, serializer, stt, clock, _ = setup_gate_replay(monkeypatch)
        call.interview.phase, call.interview.identity = "availability", "confirmed_by_caller"
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_permission", clock, 5)
        for number, text in enumerate(parts):
            start = 5.2 + number * .55
            await replay_gate_pcm(call, monitor, serializer, clock, start, 20, voiced=True)
            await stt._on_message(gate_result(text, start, .35, speech_final=True))
            assert call.interview.agreement == "pending"
        await replay_gate_pcm(call, monitor, serializer, clock, clock.now + .02, 70)
        await monitor.check_interview_gate(clock.now)
        assert call.interview.agreement == decision and call.consent == "pending"
        assert not call.transcript and not call.audio
    asyncio.run(check())


def test_interim_qualification_missing_from_final_cannot_become_agreement(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, _ = setup_gate_replay(monkeypatch)
        call.interview.phase, call.interview.identity = "availability", "confirmed_by_caller"
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_permission", clock, 5)
        await replay_gate_pcm(call, monitor, serializer, clock, 5.2, 30, voiced=True)
        await stt._on_message(gate_result("I've got ten minutes but not right now", 5.2, .5, final=False))
        await stt._on_message(gate_result("I've got ten minutes", 5.2, .5, speech_final=True))
        await replay_gate_pcm(call, monitor, serializer, clock, clock.now + .02, 70)
        await monitor.check_interview_gate(clock.now)
        assert call.interview.agreement == "pending"
        assert any(event["reason"] == "recognition_requires_confirmation" for event in call.opening_evidence)
        assert call.consent == "pending" and not call.transcript
    asyncio.run(check())


def test_screening_status_question_does_not_end_the_availability_gate(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        call.interview.phase, call.interview.identity = "availability", "confirmed_by_caller"
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_permission", clock, 5)
        await stt._on_message(gate_result("Is this screening complete?", 5.2, .5, speech_final=True))
        assert call.interview.agreement == "pending" and call.interview.phase == "availability"
        assert not monitor.closing and prompts == ["sana_permission", "sana_permission"]
    asyncio.run(check())


def test_model_cannot_send_a_second_question_or_unverified_affiliation_to_tts(monkeypatch):
    async def check():
        call = session("skills")
        turn = call.performance.begin()
        spoken = []

        async def capture(_service, frame, _context_id):
            spoken.append(frame.text)

        monkeypatch.setattr(pipeline.TTSService, "_handle_aggregated_text", capture)
        settings = make_settings(deepgram_api_key="offline")
        tts = pipeline.DeepgramFluxTTSService(settings, pipeline.FluxSpeech(settings), call)
        tts.reply_id = turn.id
        for phrase in ("I'm calling on behalf of Fictional Inc.", "How did you validate those requests? How did you deploy it?",
                       "What did you monitor in production?", "The interview is complete."):
            await tts._handle_aggregated_text(AggregatedTextFrame(phrase, "sentence"))
        assert spoken == ["How did you validate those requests?"]
    asyncio.run(check())
