"""Offline replay of the 17:22 opening, using synthetic STT text and a monotonic clock."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.voice.interview import AvailabilityWindow
from tests.test_interviews import acknowledge_gate, gate_result, replay_gate_pcm, session, setup_gate_replay


async def feed_final(stt, clock, at, start, end, text, *, final=True):
    clock.now = at
    await stt._on_message(gate_result(text, start, end - start, word_end=end, final=final, speech_final=final))


async def reach_1722_availability(call, monitor, serializer, stt, clock):
    clock.now = 1.125
    await monitor.play_interview_gate()
    await acknowledge_gate(call, serializer, "sana_identity", clock, 4.016)
    await replay_gate_pcm(call, monitor, serializer, clock, 5.563, 61, voiced=True)
    await replay_gate_pcm(call, monitor, serializer, clock, 6.783, 91)
    await feed_final(stt, clock, 7.922, 5.7, 7.130, "Yes, this is Robin Test speaking.")
    clock.now = 8.594
    await monitor.check_interview_gate(clock.now)
    assert call.interview.identity == "confirmed_by_caller"
    if call.recording_mode == "prior_consent":
        await acknowledge_gate(call, serializer, "recording_consent", clock, 12)
    await acknowledge_gate(call, serializer, "sana_permission", clock, 22.610)


def test_reported_elliptical_reply_at_exact_1722_timing_advances_once(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        call.recording_mode = "prior_consent"
        call.prior_consent_at = "2026-12-17T09:00:00Z"
        monitor.manager.recipients = SimpleNamespace(prior_recording_consent=lambda _number: call.prior_consent_at)
        await reach_1722_availability(call, monitor, serializer, stt, clock)
        await replay_gate_pcm(call, monitor, serializer, clock, 22.844, 53, voiced=True)
        await replay_gate_pcm(call, monitor, serializer, clock, 23.904, 61)
        await feed_final(stt, clock, 24.407, 23.0, 24.180, "Yes, I have.")
        clock.now = 25.110
        await monitor.check_interview_gate(clock.now)
        assert call.interview.agreement == "agreed", call.opening_evidence[-3:]
        assert prompts.count("recording_consent") == 1 and call.consent == "granted"
        await feed_final(stt, clock, 25.8, 23.0, 24.180, "Yes, I have.")
        assert call.can_retain_transcript and prompts.count("sana_question") == 1
        assert sum(e["gate"] == "availability" and e["event"] == "gate_transition" for e in call.opening_evidence) == 1

    asyncio.run(check())


def test_1722_event_times_settle_unmatched_interim_and_keep_later_finals_separate(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        await reach_1722_availability(call, monitor, serializer, stt, clock)

        async def pcm(start, count, voiced=False):
            await replay_gate_pcm(call, monitor, serializer, clock, start, count, voiced=voiced)

        async def tick(at):
            clock.now = at
            await monitor.check_interview_gate(at)

        await pcm(22.844, 53, True)
        await pcm(23.904, 61)
        await feed_final(stt, clock, 24.407, 23.0, 24.180, "I need details.")
        await tick(25.110)
        await acknowledge_gate(call, serializer, "sana_permission", clock, 28.485)
        await pcm(28.594, 66, True)
        await pcm(29.914, 68)
        await feed_final(stt, clock, 30.985, 28.6, 30.750, "I was checking the job details", final=False)
        await feed_final(stt, clock, 31.141, 28.6, 30.610, "I was checking the job details.")
        assert not call.interview.gate_reply.has_complete_text
        await pcm(31.274, 96)
        await tick(33.150)
        assert call.opening_evidence[-2]["reason"] == "unfinalized_availability_segment"
        assert call.interview.availability_prompt_kind == "resume"
        await acknowledge_gate(call, serializer, "sana_permission", clock, 35.5)
        await pcm(36.063, 55, True)
        await pcm(37.163, 101)
        await feed_final(stt, clock, 38.375, 36.1, 37.930, "Why are you calling?")
        await tick(39.157)
        assert prompts[-1] == "sentence"  # Factual acknowledgment with the single recovery already used.
        await acknowledge_gate(call, serializer, "sentence", clock, 42.422)
        await feed_final(stt, clock, 43.672, 43.9, 44.210, "")
        await pcm(43.860, 100, True)
        await pcm(45.860, 105)
        await feed_final(stt, clock, 47.172, 43.9, 46.850, "I thought somebody else would call me today.")
        await tick(47.954)
        await tick(48.704)
        decisions = [e for e in call.opening_evidence if e["gate"] == "availability" and e["event"] == "classification"]
        assert [e["word_count"] for e in decisions] == [3, 6, 4, 8]
        assert call.interview.agreement == "unanswered" and "recording_consent" not in prompts

    asyncio.run(check())


def test_post_clarification_answer_has_its_own_acknowledged_response_window(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        await reach_1722_availability(call, monitor, serializer, stt, clock)
        await feed_final(stt, clock, 25.110, 23, 24.180, "I need details.")
        await acknowledge_gate(call, serializer, "sana_permission", clock, 28.485)
        old_prompt = call.interview.gate_prompt_id
        await feed_final(stt, clock, 39.157, 36.063, 37.930, "I am unsure. Why are you calling?")
        state = call.interview
        window = state.availability_window
        assert state.availability_prompt_kind == "resume" and prompts[-1] == "sana_permission"
        assert "10 minutes" in state.gate_response_prompt and state.application.role in state.gate_response_prompt
        clock.now = 42.422
        serializer.pending["stale"] = {"_fixed_source": "sana_permission", "_prompt_id": old_prompt}
        await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": "stale"}))
        assert window.deadline == pytest.approx(46.485)
        await acknowledge_gate(call, serializer, "sana_permission", clock, 42.453)
        assert window.deadline == pytest.approx(52.453)
        await acknowledge_gate(call, serializer, "sana_permission", clock, 45)
        assert window.deadline == pytest.approx(52.453)
        clock.now = 48.704
        await monitor.check_interview_gate(clock.now)
        assert state.agreement == "pending" and not monitor.closing
        await feed_final(stt, clock, 52.100, 51, 51.9, "It is, thank you.")
        assert state.agreement == "agreed" and prompts.count("recording_consent") == 1

    asyncio.run(check())


@pytest.mark.parametrize("text", ["Yes.", "Yes, I am listening.", "Yes. Can you still hear me?"])
def test_audibility_ack_does_not_confirm_participation(monkeypatch, text):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        await reach_1722_availability(call, monitor, serializer, stt, clock)
        await feed_final(stt, clock, 25, 23, 24, "Can you hear me?")
        await feed_final(stt, clock, 26.5, 25.8, 26.3, text)  # Overlap with the recovery question.
        assert call.interview.agreement == "pending" and "recording_consent" not in prompts
        await acknowledge_gate(call, serializer, "sana_permission", clock, 29)
        await feed_final(stt, clock, 31, 30, 30.5, text)
        if text == "Yes.":
            assert call.interview.agreement == "agreed" and prompts.count("recording_consent") == 1
            return
        assert call.interview.agreement == "pending" and "recording_consent" not in prompts
        await acknowledge_gate(call, serializer, "sana_permission", clock, 32)
        await feed_final(stt, clock, 33.5, 33, 33.4, "Sure, I can chat for ten minutes now itself.")
        assert call.interview.agreement == "agreed" and prompts.count("recording_consent") == 1

    asyncio.run(check())


def test_long_stt_gap_does_not_merge_two_turns_or_erase_a_qualification(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        await reach_1722_availability(call, monitor, serializer, stt, clock)
        await feed_final(stt, clock, 24.2, 23.8, 24.1, "Only if it's five minutes", final=False)
        await feed_final(stt, clock, 24.407, 23.8, 24.0, "Only if it's five minutes.")
        await feed_final(stt, clock, 31.05, 30.0, 30.800, "Yes, I have", final=False)
        await feed_final(stt, clock, 31.141, 30.0, 30.610, "Yes, I have.")
        assert not call.interview.gate_reply.has_complete_text
        await feed_final(stt, clock, 31.25, 30.0, 30.800, "Yes, I have.")
        outcomes = [e for e in call.opening_evidence if e["gate"] == "availability"]
        assert any(e["event"] == "turn_separated" for e in outcomes)
        assert any(e["reason"] == "recognition_requires_confirmation" and e["word_count"] == 3 for e in outcomes)
        assert call.interview.agreement == "pending" and "recording_consent" not in prompts

    asyncio.run(check())


# These examples exercise held-out wording and wrong-question bindings without
# using the production classifier to generate the labels.
@pytest.mark.parametrize(("question", "text", "accept"), [
    ("have_time", "Well, yes sir, I have the time.", True),
    ("have_time", "We do, actually.", True),
    ("have_time", "Actually, we have time now.", True),
    ("have_time", "We have twelve minutes to speak.", True),
    ("have_time", "Yes ma'am, we do.", True),
    ("have_time", "I've set aside a quarter of an hour.", True),
    ("can_talk", "Yes, ma'am, we can.", True),
    ("can_talk", "We can chat now itself.", True),
    ("ready", "Certainly, we are. Which position is this?", True),
    ("good_time", "Actually, it is, thank you.", True),
    ("have_time", "I have. What is the company name?", True),
    ("have_time", "Yes. I have an appointment now.", False),
    ("have_time", "I have time tomorrow morning.", False),
    ("can_talk", "I have, thank you.", False),
    ("good_time", "Yes, I can.", False),
    ("ready", "Yes, I do.", False),
    ("have_time", "I have, provided nobody records the call.", False),
    ("have_time", "I have maybe five minutes.", False),
    ("good_time", "Yes. No, I need to leave now.", False),
    ("can_talk", "Yes, I can, but not right now.", False),
    ("ready", "I am not, sir.", False),
    ("good_time", "It is not.", False),
    ("have_time", "Yes, I have. I do not.", False),
    ("have_time", "Yes. Why is this taking so long?", False),
    ("have_time", "Can you hear me on your side?", False),
    ("have_time", "Yes. Can you hear me on your side?", False),
    ("have_time", "Okay, I have some time, but only four minutes.", False),
    ("have_time", "I think I have.", False),
])
def test_availability_holdout_accepts_only_contextual_agreement(question, text, accept):
    state = session("availability").interview
    state.availability_heard_question = question
    assert (state.classify_gate(text)[0] == "yes") == accept


@pytest.mark.parametrize(("text", "accept"), [
    ("Yes, I have a time.", True),
    ("Yes, I have a time. Yes, proceed.", True),
    ("Yes I have a time yes proceed", True),
    ("Yes, I have a time, and yes proceed, yeah.", True),
    ("Um, okay. We have enough time now. Let's begin.", True),
    ("We've got time now itself, please go ahead.", True),
    ("Yeah, you may carry on with the interview.", True),
    ("Go ahead. Um.", True),
    ("Yes, I have a time but only if there's no recording.", False),
    ("We have time, yes proceed, but only for two minutes.", False),
    ("Yes, I have a time. Actually, call me back later.", False),
    ("Yes, proceed. I'm on another call right now.", False),
    ("She said yes proceed", False),
    ("Okay, I heard your question.", False),
    ("Yes proceed?", False),
])
def test_availability_agreement_composes_without_ignoring_qualifications(text, accept):
    state = session("availability").interview
    assert (state.assess_opening(text).decision.kind == "yes") == accept


@pytest.mark.parametrize(("text", "accept"), [
    ("Yes, I have ten minutes.", True),
    ("Well, yes, we have twelve minutes to chat.", True),
    ("Yeah, I have time to chat now.", True),
    ("For ten minutes.", False),
    ("Yes, I have five minutes.", False),
    ("Yeah, I heard you.", False),
    ("Yeah.", False),
])
def test_connection_recovery_preserves_explicit_time_commitment(text, accept):
    state = session("availability").interview
    state.availability_heard_question = "can_talk"
    state.availability_window = AvailabilityWindow(35, 60, connection_check_seen=True)
    assert (state.assess_opening(text).decision.kind == "yes") == accept


@pytest.mark.parametrize(("suffix", "accepted"), [
    ("yes proceed yeah", True),
    ("all right carry on", True),
    ("yes but only for two minutes", False),
    ("yes as long as we don't record", False),
])
def test_split_spoken_agreement_reaches_first_question_only_when_unqualified(monkeypatch, suffix, accepted):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        call.recording_mode = "prior_consent"
        call.prior_consent_at = "2026-12-17T09:00:00Z"
        monitor.manager.recipients = SimpleNamespace(prior_recording_consent=lambda _number: call.prior_consent_at)
        await reach_1722_availability(call, monitor, serializer, stt, clock)
        clock.now = 24.407
        await stt._on_message(gate_result("Yes I have a time", 23, 1.180, speech_final=False))
        assert call.interview.agreement == "pending"
        await feed_final(stt, clock, 25.110, 24.2, 24.9, suffix)
        assert (call.interview.agreement == "agreed") == accepted
        assert call.consent == "granted" and call.can_retain_transcript
        assert prompts.count("recording_consent") == 1
        assert prompts.count("sana_question") == int(accepted)

    asyncio.run(check())
