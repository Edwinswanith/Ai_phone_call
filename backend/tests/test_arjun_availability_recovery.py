"""Question-aware availability and its per-phase response clock."""

import asyncio
import json

import pytest

from app.voice.interview import AvailabilityWindow, InterviewGateReply
from app.voice.recording_consent import spoken_decision
from tests.test_interviews import acknowledge_gate, gate_result, replay_gate_pcm, session, setup_gate_replay


@pytest.mark.parametrize(("question", "phrase", "decision"), [
    ("have_time", "I do", "yes"), ("have_time", "Yes, yes, I do", "yes"),
    ("have_time", "I don't", "unavailable"), ("have_time", "Yes, I am", "unclear"),
    ("can_talk", "Yes, I can", "yes"), ("can_talk", "I can't", "unavailable"),
    ("can_talk", "I do", "unclear"), ("ready", "Yes, I am", "yes"),
    ("ready", "I'm not", "unavailable"), ("good_time", "Yes, it is", "yes"),
    ("good_time", "It isn't", "unavailable"), ("good_time", "Yes, I do", "unclear"),
    ("have_time", "I have ten minutes and thirty seconds", "yes"),
    ("good_time", "I've got eleven minutes", "yes"), ("ready", "I have 630 seconds", "yes"),
    ("have_time", "I only have 10 minutes and 30 seconds", "yes"),
    ("have_time", "I have ten minutes", "unclear"),
    ("have_time", "Yes, I do, but not now", "unavailable"),
    ("can_talk", "Yes, I can, if you don't record", "unclear"),
    ("ready", "Yeah, I am, I think", "unclear"), ("good_time", "Yes, it is?", "unclear"),
    ("have_time", "No, thanks", "no"), ("have_time", "Hello?", "connection_check"),
    ("have_time", "Are you there?", "connection_check"), ("have_time", "Can you still hear me now?", "connection_check"),
    ("have_time", "Hello, are you still on the line?", "connection_check"),
    ("have_time", "Hello, tell me what this job is about?", "unclear"),
])
def test_availability_uses_the_question_and_actual_requested_duration(question, phrase, decision):
    state = session("availability").interview
    state.availability_question = question
    state.target_seconds = 630
    assert state.gate_decision(phrase) == decision
    assert "10 minutes and 30 seconds" in state.availability_invitation()


@pytest.mark.parametrize(("question", "seconds", "phrase", "decision", "reason"), [
    ("have_time", 600, "Yes, I can talk for ten minutes.", "yes", "explicit_agreement"),
    ("can_talk", 600, "Yes, I can chat for 10 minutes.", "yes", "explicit_agreement"),
    ("good_time", 600, "Yep, we can speak for the next ten minutes, thank you.", "yes", "explicit_agreement"),
    ("can_talk", 600, "Yeah, yes, I can continue with the interview for about ten minutes.", "yes", "explicit_agreement"),
    ("can_talk", 600, "Yes, I can chat now for ten minutes.", "yes", "explicit_agreement"),
    ("ready", 600, "I'm available to talk for ten minutes.", "yes", "explicit_agreement"),
    ("ready", 630, "Sure, I'm available for ten minutes and thirty seconds.", "yes", "explicit_agreement"),
    ("can_talk", 600, "Yes, for ten minutes.", "yes", "explicit_agreement"),
    ("can_talk", 600, "For ten minutes.", "unclear", "no_clear_agreement"),
    ("can_talk", 630, "Yes, I can talk for ten minutes.", "unclear", "insufficient_availability"),
    ("have_time", 600, "Yes, I can only talk for five minutes.", "unclear", "insufficient_availability"),
    ("have_time", 600, "Yes, I can chat for tin minutes.", "unclear", "unknown_availability_duration"),
    ("can_talk", 600, "Yes, I can talk for ten minutes if you don't record.", "unclear", "conditional_reply"),
    ("can_talk", 600, "Yes, I can talk for ten minutes. I think.", "unclear", "question_or_uncertainty"),
    ("can_talk", 600, "Yes, I can talk for ten minutes?", "unclear", "question_or_uncertainty"),
    ("have_time", 600, "No, I can talk for ten minutes.", "no", "explicit_refusal"),
    ("can_talk", 600, "Yes, I can talk for ten minutes. But not now.", "unavailable", "not_available"),
    ("can_talk", 600, "Yes, my last interview took ten minutes.", "unclear", "no_clear_agreement"),
])
def test_timed_participation_uses_the_agreement_and_duration(question, seconds, phrase, decision, reason):
    state = session("availability").interview
    state.availability_heard_question = question
    state.target_seconds = seconds
    assert state.classify_gate(phrase) == (decision, reason)
    if decision == "yes":
        assert spoken_decision(phrase) == "unclear"


def test_availability_grace_is_bounded_and_never_authorizes_a_playback_ack():
    window = AvailabilityWindow(35, 36)
    assert window.acknowledge(2, "initial")
    assert window.begin_followup(3, 2, recovery=False, replay=False)
    assert window.acknowledge(5, "clarification", 2) and window.deadline == 23
    assert window.begin_followup(19, 3, recovery=True, replay=False) and window.deadline == 25
    assert window.acknowledge(24.5, "recovery", 3) and window.deadline == 34.5
    assert not window.acknowledge(25, "recovery", 3)
    late_voice = InterviewGateReply(first_voice_at=34.6, last_voice_at=34.7)
    assert window.cutoff(34.7, late_voice) == 34.5
    in_flight = InterviewGateReply(first_voice_at=34.2, last_voice_at=34.6)
    assert window.cutoff(34.7, in_flight) == 36
    assert not window.acknowledge(34.7, "recovery", 3)
    assert window.cutoff(36, InterviewGateReply()) == 36


@pytest.mark.parametrize("last_segment", ["I do", "I can talk for ten minutes"])
def test_split_availability_advances_once_and_requires_recording_notice(monkeypatch, last_segment):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await stt._on_message(gate_result("Yes, speaking", 2.1, .5, speech_final=True))
        await acknowledge_gate(call, serializer, "sana_permission", clock, 5)
        await replay_gate_pcm(call, monitor, serializer, clock, 5.20, 18, voiced=True)
        await stt._on_message(gate_result("Yes", 5.2, .2, speech_final=True))
        assert call.interview.agreement == "pending"
        await replay_gate_pcm(call, monitor, serializer, clock, 5.56, 42, voiced=True)
        await stt._on_message(gate_result(last_segment, 5.43, .95, speech_final=True))
        await replay_gate_pcm(call, monitor, serializer, clock, 6.40, 65)
        await monitor.check_interview_gate(clock.now)
        assert call.interview.phase == "recording" and call.consent == "pending"
        assert not call.can_retain_transcript and prompts == ["sana_identity", "sana_permission", "recording_consent"]
        await stt._on_message(gate_result("Yes, record this call", 7.8, .12, speech_final=True))
        assert call.consent == "pending"
        await acknowledge_gate(call, serializer, "recording_consent", clock, 8)
        await stt._on_message(gate_result("Yes, you can record", 8.2, .7, speech_final=True))
        assert call.consent == "granted" and prompts[-1] == "sana_question"
        assert sum(event["event"] == "gate_transition" and event["gate"] == "availability"
                   for event in call.opening_evidence) == 1

    asyncio.run(check())


@pytest.mark.parametrize("ack", ["current", "stale", "missing_id", "missing", "expired", "accepted_reply"])
def test_availability_clock_survives_recovery_replay_and_late_finals(monkeypatch, ack):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.phase = "availability"
        state.identity = "confirmed_by_caller"
        await monitor.play_interview_gate()
        window = state.availability_window
        await acknowledge_gate(call, serializer, "sana_permission", clock, 2)
        clock.now = 3
        await stt._on_message(gate_result("Maybe", 2.5, .4, speech_final=True))
        await acknowledge_gate(call, serializer, "sana_permission", clock, 5)
        assert window.deadline == 23
        clock.now = 21
        await stt._on_message(gate_result("Are you there?", 20, .5, speech_final=True))
        recovery_prompt = state.gate_prompt_id
        clock.now = 21.2
        await monitor.replay_opening_prompt(reason="interrupted_prompt")
        assert state.gate_prompt_id != recovery_prompt and window.recovered and window.deadline == 27
        if ack in {"current", "accepted_reply"}:
            # This checkpoint arrives after the original response window, but within the reserved playback time.
            await acknowledge_gate(call, serializer, "sana_permission", clock, 25)
            assert window.deadline == 35
            if ack == "accepted_reply":
                clock.now = 34.8
                await stt._on_message(gate_result("Yes, I can talk for ten minutes", 33, 1.5, speech_final=True))
                assert state.agreement == "agreed" and state.phase == "recording"
                assert prompts[-1] == "recording_consent" and call.consent == "pending"
                assert not call.can_retain_transcript
                await acknowledge_gate(call, serializer, "recording_consent", clock, 36)
                await stt._on_message(gate_result("Yes, you can record", 36.5, .5, speech_final=True))
                assert call.consent == "granted" and prompts.count("sana_question") == 1
                assert sum(event["event"] == "gate_transition" and event["gate"] == "availability"
                           for event in call.opening_evidence) == 1
                return
            await acknowledge_gate(call, serializer, "sana_permission", clock, 26)
            assert window.deadline == 35
            for when, phrase in [(28, "Hello?"), (29, "Can you hear me?")]:
                clock.now = when
                await stt._on_message(gate_result(phrase, when - .5, .4, speech_final=True))
            assert prompts.count("sana_permission") == 4 and prompts.count("sentence") == 1
            assert window.deadline == 35 and window.repeated_check_acknowledged
        elif ack == "expired":
            await acknowledge_gate(call, serializer, "sana_permission", clock, 27)
            assert state.gate_played_at is None and window.deadline == 27
        elif ack in {"stale", "missing_id"}:
            clock.now = 25
            serializer.pending["old"] = {"_fixed_source": "sana_permission",
                                         "_prompt_id": recovery_prompt if ack == "stale" else None}
            await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": "old"}))
            assert state.gate_played_at is None and window.deadline == 27
        clock.now = window.deadline
        await stt._on_message(gate_result("Yes", clock.now - .4, .3, speech_final=True))
        assert state.agreement == "pending"  # A final at the expired cutoff cannot advance.
        await monitor.check_interview_gate(clock.now)
        assert monitor.closing and state.agreement == "unanswered" and call.consent == "pending"
        assert "recording_consent" not in prompts

    asyncio.run(check())


def test_availability_does_not_play_a_recovery_question_near_the_stage_limit(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.phase, state.identity = "availability", "confirmed_by_caller"
        await monitor.play_interview_gate()
        window = state.availability_window
        await acknowledge_gate(call, serializer, "sana_permission", clock, 34)
        clock.now = 42
        await stt._on_message(gate_result("Maybe", 41, .5, speech_final=True))
        await acknowledge_gate(call, serializer, "sana_permission", clock, 46)
        assert window.deadline == window.limit == 61
        clock.now = 47
        await stt._on_message(gate_result("Are you there?", 46.5, .4, speech_final=True))
        assert not window.recovered and prompts == ["sana_permission", "sana_permission", "sentence"]
        assert window.deadline == 61 and not call.can_retain_transcript
        clock.now = 60
        await stt._on_message(gate_result("Yes, it is", 59, .5, speech_final=True))
        assert state.agreement == "agreed" and prompts[-1] == "recording_consent"

    asyncio.run(check())
