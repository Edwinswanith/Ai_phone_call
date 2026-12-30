"""Replay the recorded intent sequence with synthetic interview data."""

import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import AggregatedTextFrame
from pipecat.frames.frames import TranscriptionFrame

from app.voice import pipeline
from app.voice.interview import interview_report
from tests.conftest import make_settings
from tests.test_arjun_phase355 import commit
from tests.test_interviews import session


def test_answer_repair_connection_repeat_and_cross_questions_stay_independent():
    call = session("skills")
    state = call.interview
    state.heard_question("How did you use APIs?")
    first = state.outstanding_question
    uncertain = "I built a fictional till dashboard. I integrated thirty APIs."
    call.consent = "granted"
    call.transcript = [call.add_text("customer", uncertain, "final") | {"recognition_needs_review": True}]
    turn = commit(call, uncertain, segments=(1,))
    assert "repeat the main point" in turn.application_reply
    assert state.outstanding_question is first
    connection = commit(call, "So why are you silent? Are you there?")
    assert connection.replay_question is first and not state.pending_questions
    waiting = commit(call, "Which libraries does your team use?")
    assert waiting.candidate_question_ids
    answer = commit(call, "I built the ticketing schema and indexed its main lookup.")
    assert answer.input_intent == "answer" and not answer.candidate_question_ids and not state.pending_questions
    state.heard_question("How did you structure the collections?")
    repeat = commit(call, "Sorry. Come again?")
    assert repeat.replay_question is state.outstanding_question and repeat.replay_question.id != first.id
    permission = commit(call, "Okay. So can I ask one question for you?")
    assert permission.input_intent == "ask_permission" and not permission.candidate_question_ids
    salary = commit(call, "So may I know the package of this roll?")
    assert "salary" in salary.application_reply
    status = commit(call, "So are you done done your part?")
    assert status.application_reply == "We're still in the screening."


@pytest.mark.parametrize(("spoken", "expected"), [
    ("What is the purpose of this call?", "I'm calling about the Full Stack Developer role."),
    ("Can you explain this role and job responsibilities?", "We'll discuss your experience with"),
    ("Can you tell me more about the role?", "The screening is for the Full Stack Developer role."),
    ("What are the responsibilities of this job?", "We'll discuss your experience with"),
    ("Is the interview over?", "We're still in the screening."),
    ("What is the job conclusion?", "Are you asking whether this interview is finished or about the hiring decision?"),
    ("What is the hiring decision?", "I can't confirm a shortlist or hiring decision from this screening."),
])
def test_caller_question_takes_priority_over_outstanding_interview_question(spoken, expected):
    call = session("skills")
    state = call.interview
    state.heard_question("How did you use APIs?")
    pending = state.outstanding_question
    question_count = state.questions_asked
    turn = commit(call, spoken)
    assert expected in turn.application_reply
    assert state.outstanding_question is pending and state.questions_asked == question_count
    assert not turn.replay_question


@pytest.mark.parametrize(("spoken", "expected"), [
    ("How did I do in this interview?", "I can't give you a score"),
    ("Can you give me feedback on my performance?", "The hiring team makes that assessment."),
    ("How was my interview so far?", "I can't give you a score"),
    ("How was my performance during this call?", "I can't give you a score"),
    ("What's the conclusion about my interview performance?", "The hiring team makes that assessment."),
    ("How much time do we have left?", "We have about 6 minutes left."),
    ("How much time left?", "We have about 6 minutes left."),
    ("How long have we been on this call?", "We've been on the call for about 4 minutes."),
    ("What is the interview conclusion?", "whether this interview is finished or about the hiring decision"),
    ("What is the conclusion of this interview?", "whether this interview is finished or about the hiring decision"),
    ("How did I do? Is the interview over?", "We're still in the screening."),
])
def test_feedback_and_time_take_priority_over_the_next_question(spoken, expected):
    call = session("skills")
    call.started_monotonic = time.monotonic() - 240
    state = call.interview
    state.heard_question("How did you use APIs?")
    pending = state.outstanding_question
    turn = commit(call, spoken)
    assert expected in turn.application_reply
    assert state.outstanding_question is pending and turn.hold_interviewer_question
    assert not turn.replay_question and not turn.technical_question
    if spoken.startswith("How did I do?"):
        assert "I can't give you a score" in turn.application_reply


def test_answer_plus_next_question_resolves_only_current_question_on_ack(monkeypatch):
    async def check():
        call = session("skills")
        state = call.interview
        turn = commit(call, "What type of API work would I do in the first month?")
        assert turn.candidate_question_ids
        async def capture(*_args, **_kwargs):
            pass

        settings = make_settings(deepgram_api_key="offline")
        tts = pipeline.DeepgramFluxTTSService(settings, pipeline.FluxSpeech(settings), call)
        monkeypatch.setattr(pipeline.TTSService, "_handle_aggregated_text", capture)
        tts.reply_id = turn.id
        await tts._handle_aggregated_text(AggregatedTextFrame(
            "The role description mentions APIs. How did you organize your collections?", "sentence"), "offline")
        question = state.outstanding_question
        assert question.text == "How did you organize your collections?"
        assert turn.candidate_answer_spoken and turn.interviewer_question_id == question.id
        serializer = pipeline.TrackedPlivoSerializer(call)
        await serializer.setup(SimpleNamespace(audio_in_sample_rate=8000))
        serializer.pending["new"] = {"_turn_id": turn.id, pipeline.INTERVIEW_QUESTION_ID: question.id}
        ack = json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": "new"})
        await serializer.deserialize(ack)
        await serializer.deserialize(ack)
        assert state.questions_asked == 1 and question.acknowledged and not state.pending_questions

    asyncio.run(check())


def test_first_transmitted_and_voiced_audio_are_measured_separately():
    call = session("skills")
    turn = call.performance.begin()
    call.performance.audio_written(turn, turn.generation, 100_000_000)
    call.performance.audio_written(turn, turn.generation, 160_000_000, voiced=True)
    assert turn.marks["audio_sent"] == 100_000_000
    assert turn.marks["voiced_audio_sent"] == 160_000_000


def test_endpoint_cannot_commit_while_caller_is_still_speaking(monkeypatch):
    async def check():
        strategy = pipeline.DeepgramTurnStop(endpointing_ms=600, final_grace_seconds=.15,
                                             turn_analyzer=SimpleNamespace())
        committed = []

        async def commit_active():
            committed.append(strategy._text)

        monkeypatch.setattr(strategy, "report_user_turn_stopped", commit_active)
        strategy._turn_complete = strategy._vad_user_speaking = True
        await strategy._handle_transcription(TranscriptionFrame("The first part", "test", "offline", finalized=True))
        assert not committed
        strategy._vad_user_speaking = False
        await strategy._handle_transcription(TranscriptionFrame("of the answer", "test", "offline", finalized=True))
        assert committed == ["of the answer"]  # Pipecat's user aggregator retains both finalized segments.

    asyncio.run(check())


def test_four_delivered_questions_keep_stable_report_references_through_the_replayed_sequence(monkeypatch):
    async def check():
        call = session("skills")
        state = call.interview
        state.agreement, call.consent, state.tracked_answer_turns = "agreed", "granted", True
        serializer = pipeline.TrackedPlivoSerializer(call)
        await serializer.setup(SimpleNamespace(audio_in_sample_rate=8000))
        settings = make_settings(deepgram_api_key="offline")
        tts = pipeline.DeepgramFluxTTSService(settings, pipeline.FluxSpeech(settings), call)

        async def send_to_synthetic_tts(*_args, **_kwargs):
            pass

        monkeypatch.setattr(pipeline.TTSService, "_handle_aggregated_text", send_to_synthetic_tts)

        async def acknowledge(turn, question, sequence):
            name = str(sequence)
            serializer.pending[name] = call.add_text("assistant", question.spoken, "played") | {
                "_turn_id": turn.id, "_retain": True, pipeline.INTERVIEW_QUESTION_ID: question.id,
            }
            await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": name}))

        rows = [
            ("What did you build with APIs?", "I built a fictional CRM with roughly thirty APIs."),
            ("How did you design the database?", "I used MongoDB and stored the sales data in it."),
            ("How did you structure your collections?", "I separated the billing, inventory, and sales collections."),
            ("How did you handle relationships between collections?", "I referenced inventory identifiers from billing records."),
        ]
        turn = call.performance.begin()
        ids = []
        for number, (wording, answer) in enumerate(rows, 1):
            tts.reply_id = turn.id
            await tts._handle_aggregated_text(AggregatedTextFrame(wording, "sentence"), "offline")
            question = state.outstanding_question
            ids.append(question.id)
            await acknowledge(turn, question, number)
            if number in {2, 3}:
                repeat = commit(call, "Sorry. Could you say that again?")
                assert repeat.replay_question is question and repeat.replay_question.spoken == question.spoken
                await acknowledge(repeat, question, number + 10)
            call.transcript.append(call.add_text("customer", answer, "final"))
            turn = commit(call, answer, segments=(len(call.transcript),))
            assert turn.input_intent == "answer" and not turn.candidate_question_ids
        assert len(set(ids)) == state.questions_asked == 4
        report = interview_report(call)
        assert [row["question"] for row in report["questions_and_answers"]] == [q for q, _ in rows]
        assert all(len(row["answers"]) == 1 for row in report["questions_and_answers"])

    asyncio.run(check())


def test_all_seventeen_reconstructed_turns_do_not_reuse_an_unrelated_question():
    call = session("skills")
    state = call.interview
    state.agreement, call.consent = "agreed", "granted"
    state.heard_question("What did you build using APIs?")
    cases = [
        ("I built a fictional booking CRM with thirty APIs.", "answer"),
        ("Why did you ask me to wait after my answer?", "candidate_question"),
        ("So why are you silent? Are you there?", "connection_check"),
        ("Yeah. I I done with my part. I I save the answer.", "answer_finished"),
        ("I used MongoDB for my project.", "answer"),
        ("I stored all the sales in MongoDB.", "answer"),
        ("The database had separate collections.", "answer"),
        ("Sorry. Come again?", "repeat"),
        ("Are you there?", "connection_check"),
        ("Could you say that question again?", "repeat"),
        ("I separated billing, inventory, and product sales into different collections.", "answer"),
        ("Sorry. Come again?", "repeat"),
        ("Okay. So can I ask one question for you?", "ask_permission"),
        ("So may I know the package of this roll?", "candidate_question"),
        ("So may I know the package of this roll?", "candidate_question"),
        ("Okay. Okay.", "acknowledgment"),
        ("So are you done done your part?", "candidate_question"),
    ]
    questions_after = {1: "How did you design the database?", 7: "How did you structure the collections?",
                       11: "How did billing and inventory reference each other?"}
    for number, (text, intent) in enumerate(cases, 1):
        if number == 1:
            call.transcript.append(call.add_text("customer", text, "final") | {"recognition_needs_review": True})
        turn = commit(call, text, segments=(1,) if number == 1 else ())
        assert turn.input_intent == intent, (number, turn.input_intent)
        if number == 1:
            assert "repeat the main point" in turn.application_reply
        if number in {5, 6, 7, 11, 16}:
            assert not turn.candidate_question_ids
        if number in {8, 10, 12}:
            assert turn.replay_question is state.outstanding_question
        if number in {14, 15}:
            assert "salary" in turn.application_reply
        if number == 17:
            assert turn.application_reply == "We're still in the screening."
        if number in questions_after:
            state.heard_question(questions_after[number])
    assert state.questions_asked == 4
