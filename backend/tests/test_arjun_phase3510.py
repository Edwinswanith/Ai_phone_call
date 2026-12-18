"""Availability regressions reconstructed from privacy-safe call timings."""

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest
from pipecat.processors.frame_processor import FrameDirection

from tests.test_arjun_phase357 import feed_final
from tests.test_arjun_opening_lifecycle import capture_deepak
from tests.test_interviews import acknowledge_gate, replay_gate_pcm, session, setup_gate_replay


@pytest.mark.parametrize("phrase", [
    "Yes, I have a 10 minutes.", "I have about ten minutes.", "I have around 10 minutes.",
    "I can chat roughly ten minutes.", "I've got 10 mins.", "I have ten minutes, sir.",
    "I have half an hour.", "I can spare the next twelve minutes.",
    "Yes, that works for me.", "I have at least ten minutes.",
    "I have an hour.", "No worries, I have ten minutes.",
    "This time works for me.", "I can stay for at least twelve mins.",
    "I've got an hour free now.", "No worries. We can speak for at least eleven minutes.",
])
def test_equivalent_sufficient_durations(phrase):
    assert session("availability").interview.classify_gate(phrase)[0] == "yes"


@pytest.mark.parametrize("reply", ["Yes", "That works for me"])
def test_short_or_contextual_agreement_cannot_confirm_a_connection_check(reply):
    state = session("availability").interview
    assessment = state.assess_opening(f"Can you hear me? {reply}")
    assert assessment.decision.reason == "connection_acknowledgment_only"
    assert [question.kind for question in assessment.questions] == ["connection_check"]


def test_short_confirmation_binds_to_fresh_acknowledged_availability_question(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.identity, state.phase = "confirmed_by_caller", "availability"
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_permission", clock, 2)
        await feed_final(stt, clock, 5, 4, 4.5, "Are you there?")
        await feed_final(stt, clock, 6, 5.6, 5.8, "Yes")
        assert state.agreement == "pending"
        await acknowledge_gate(call, serializer, "sana_permission", clock, 9)
        await feed_final(stt, clock, 11, 10, 10.5, "Yeah")
        assert state.agreement == "agreed" and prompts.count("recording_consent") == 1
        assert call.consent == "pending" and not call.can_retain_transcript

    asyncio.run(check())


def test_unknown_interim_cannot_poison_complete_final(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, _ = setup_gate_replay(monkeypatch)
        call.interview.identity, call.interview.phase = "confirmed_by_caller", "availability"
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_permission", clock, 2)
        await feed_final(stt, clock, 4, 3, 3.7, "Yes, I have tin minutes", final=False)
        await feed_final(stt, clock, 5, 3, 4.2, "Yes, I have ten minutes")
        assert call.interview.agreement == "agreed"

    asyncio.run(check())


def test_unclear_duration_after_initial_clarification_gets_one_bounded_reprompt(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.identity, state.phase = "confirmed_by_caller", "availability"
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_permission", clock, 2)
        await feed_final(stt, clock, 5, 3, 4.5, "Maybe")
        await acknowledge_gate(call, serializer, "sana_permission", clock, 8)
        await feed_final(stt, clock, 11, 9, 10.5, "Yes, I have tin minutes")
        assert prompts.count("sana_permission") == 3
        assert "just to confirm" in state.gate_response_prompt
        await acknowledge_gate(call, serializer, "sana_permission", clock, 15)
        await feed_final(stt, clock, 18, 16, 17.5, "Yes, I have tin minutes")
        assert prompts.count("sana_permission") == 3 and state.agreement == "pending"

    asyncio.run(check())


@pytest.mark.parametrize(("phrase", "reason"), [
    ("I have only around five minutes", "insufficient_availability"),
    ("I can chat roughly forty five secs", "insufficient_availability"),
    ("I have a quarter of an hour", "explicit_agreement"),
    ("I have tin mins", "unknown_availability_duration"),
    ("Yes, approximately ten minutes, only if it is unrecorded", "conditional_reply"),
    ("Yes. I have ten minutes. Actually, not now.", "not_available"),
    ("I have about ten minutes, I think", "question_or_uncertainty"),
    ("I have ten minutes and one sec", "explicit_agreement"),
    ("I have about ten minutes and tin secs", "unknown_availability_duration"),
    ("No, I have ten minutes", "explicit_refusal"),
    ("I have at least five minutes", "insufficient_availability"),
    ("No worries, I have ten minutes only if it is unrecorded", "conditional_reply"),
    ("That works for me, I think", "question_or_uncertainty"),
    ("That works for me. Actually, not now.", "not_available"),
    ("No worries. No, I have ten minutes", "explicit_refusal"),
    ("No worries, no, I have ten minutes", "explicit_refusal"),
    ("I have at least ten minutes, but I can’t chat now", "not_available"),
    ("I have at most five minutes", "no_clear_agreement"),
    ("I have at least tin minutes", "unknown_availability_duration"),
    ("No worries", "acknowledgment_only"),
])
def test_duration_normalization_preserves_safety_evidence(phrase, reason):
    assert session("availability").interview.classify_gate(phrase)[1] == reason


@pytest.mark.parametrize(("initial", "second_confirmation", "early_final_at"), [
    ("Yes I have about ten minutes", True, 39.2),
    ("Yes I have about tin minutes", True, 39.2),
    ("Yes I have about tin minutes", False, 39.2),
    ("Yes I have about tin minutes", False, 47.9),
])
def test_1109_timing_and_deepak_inputs_with_prior_consent(monkeypatch, initial, second_confirmation, early_final_at):
    async def check():
        call, monitor, serializer, stt, clock, _ = setup_gate_replay(monkeypatch)
        captured = capture_deepak(monkeypatch, call, monitor)
        call.recording_mode = "prior_consent"
        call.prior_consent_at = "documented-offline"
        monitor.manager.recipients = SimpleNamespace(prior_recording_consent=lambda _number: call.prior_consent_at)
        clock.now = 1.110
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 4.313)
        await feed_final(stt, clock, 6.797, 5.6, 5.82, "Yes")
        assert call.interview.identity == "confirmed_by_caller"
        assert call.interview.phase == "recording" and call.consent == "pending"
        assert "As agreed, I'll save" in captured[-1][1]
        await acknowledge_gate(call, serializer, "recording_consent", clock, 10)
        assert call.consent == "granted" and call.interview.agreement == "pending"
        await acknowledge_gate(call, serializer, "sana_permission", clock, 18.922)
        await replay_gate_pcm(call, monitor, serializer, clock, 20.3, 41, voiced=True)
        await replay_gate_pcm(call, monitor, serializer, clock, 21.12, 41)
        await feed_final(stt, clock, 21.938, 20.3, 21.65, initial)
        await replay_gate_pcm(call, monitor, serializer, clock, 21.94, 55)
        clock.now = 23.032
        await monitor.check_interview_gate(clock.now)
        if "tin" in initial:
            assert call.interview.agreement == "pending"
            assert captured[-1] == ("flux-deepak-en", "Sorry, just to confirm the time. Do you have about 10 minutes to chat?")
            await acknowledge_gate(call, serializer, "sana_permission", clock, 25.844)
            await feed_final(stt, clock, 29.297, 27., 28.34, "I can hear your voice")
            await feed_final(stt, clock, 30.766, 30.4, 31.26, "")
            await feed_final(stt, clock, 35.797, 33.7, 34.38, "Are you there?")
            assert captured[-1] == ("flux-deepak-en", "I'm here. Can you chat for 10 minutes now?")
            # A mismatched checkpoint cannot rebind a short confirmation.
            stale = {"_fixed_source": "sana_permission", "_prompt_id": call.interview.gate_prompt_id - 1}
            serializer.pending["stale"] = stale
            await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": "stale"}))
            assert not call.interview.availability_window.fresh_question_acknowledged
            await acknowledge_gate(call, serializer, "sana_permission", clock, 38.813)
            window = call.interview.availability_window
            deadline = window.deadline
            prompt_id = call.interview.gate_prompt_id
            # Provider delivers this final after playback, but its speech began during playback.
            gate_position = stt.gate_position
            monkeypatch.setattr(stt, "gate_position", lambda start, end: gate_position(start, end) | {
                "sana_audio_received_at": 38.600,
            })
            await feed_final(stt, clock, early_final_at, 38.6, 38.9, "Yes")
            assert call.interview.agreement == "pending"
            monkeypatch.setattr(stt, "gate_position", gate_position)
            assert window.deadline == deadline == pytest.approx(48.813)
            assert call.interview.gate_prompt_id == prompt_id
            if not second_confirmation:
                feedback = ("flux-deepak-en", "Sorry, we overlapped. Please confirm you have 10 minutes.")
                action = call.opening_evidence[-1]["reason"]
                spoken = captured[-1]
                if early_final_at == 39.2:
                    assert clock.now == early_final_at
                    # Replay the old final and 800 ms of low-level telephone-band noise.
                    await feed_final(stt, clock, 39.8, 38.6, 38.9, "Yes")
                    payload = base64.b64encode(bytes((0xF4, 0x74)) * 80).decode()
                    packet = json.dumps({
                        "event": "media", "streamId": call.stream_id, "media": {"payload": payload},
                    })
                    for index in range(40):
                        clock.now = 40 + .02 * index
                        frame = await serializer.deserialize(packet)
                        await monitor.process_frame(frame, FrameDirection.DOWNSTREAM)
                    assert action == "early_confirmation_feedback"
                    assert spoken == feedback and captured.count(feedback) == 1
                else:
                    assert action == "early_confirmation_feedback_unavailable"
                    assert feedback not in captured
                clock.now = deadline
                await monitor.check_interview_gate(clock.now)
                assert call.interview.agreement == "unanswered"
                assert call.disconnect_reason == "candidate_confirmation_unclear"
                assert call.consent == "granted" and call.interview.questions_asked == 0
                return
            await feed_final(stt, clock, 48.5, 47.5, 48.1, "Yeah")
        assert call.interview.agreement == "agreed"
        assert call.consent == "granted" and call.can_retain_transcript
        assert sum(e["gate"] == "availability" and e["event"] == "gate_transition" for e in call.opening_evidence) == 1
        assert sum("As agreed, I'll save" in words for _, words in captured) == 1

    asyncio.run(check())
