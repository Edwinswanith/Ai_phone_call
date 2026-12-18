"""Offline regressions for the Arjun identity gate before participation and recording."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection

from tests.test_interviews import acknowledge_gate, gate_result, replay_gate_pcm, setup_gate_replay


@pytest.mark.parametrize(("phrase", "decision"), [
    ("Yes.", "yes"),
    ("Yeah.", "yes"),
    ("Yes, yeah, yep, yup.", "yes"),
    ("Yes, yes, yes.", "yes"),
    ("Yeah, yeah, I am.", "yes"),
    ("Yes, I am here.", "yes"),
    ("Yeah, I'm here, sir.", "yes"),
    ("Yes, yeah, and yes, I am right here, can you hear me?", "yes"),
    ("Yep, I'm on the line now.", "yes"),
    ("Yes, speaking.", "yes"),
    ("Yeah, Anika Rao here.", "yes"),
    ("Yeah, yes, and yeah, Anika Rao K. here.", "yes"),
    ("Yes, that's me.", "yes"),
    ("Yes, this is Anika Rao.", "yes"),
    ("It's Anika Rao speaking.", "yes"),
    ("Yes, myself Anika Rao.", "yes"),
    ("You're speaking to Anika Rao, sir.", "yes"),
    ("Well, uh, yep, and yup, I’m speaking, thank you.", "yes"),
    ("Yeah, yeah, I am, ma’am.", "yes"),
    ("Hello, yeah, and yes, that is me, please.", "yes"),
    ("Yes, yep, that's me, thanks, thank you.", "yes"),
    ("Yep, yep, Anika Rao V. here.", "unclear"),
    ("Yes, yeah, I'm Anika Das.", "unclear"),
    ("It's Anika Das speaking.", "unclear"),
    ("Yes, myself Anika Rao's brother.", "unclear"),
    ("Yes, Anika Rao is here.", "unclear"),
    ("I'm here.", "unclear"),
    ("Yes, I'm here, but I'm her brother.", "unclear"),
    ("Yeah, I'm here. I can put them on.", "unclear"),
    ("Yes, I'm here if this is for Anika Rao.", "unclear"),
    ("Yes, I can talk for ten minutes.", "unclear"),
    ("Yes, yes, Anika Rao is my sister.", "unclear"),
    ("I'm her brother. Yes, Anika is home.", "unclear"),
    ("Yes, yeah, that's not me.", "unclear"),
    ("No, this isn't Anika Rao.", "no"),
    ("No, you've got the wrong number.", "no"),
    ("Yeah, yeah, I think so.", "unclear"),
    ("Yeah, yeah, is this for Anika Rao?", "unclear"),
    ("Yes, if you mean Anika Rao.", "unclear"),
    ("Yeah, maybe.", "unclear"),
    ("Well, I’m, uh…", "unclear"),
    ("Yeah, yeah, I’m…", "unclear"),
    ("Okay, yes, and I'm not sure.", "unclear"),
    ("Okay, okay.", "unclear"),
])
def test_phase351_identity_routes_complete_affirmations_and_rejects_other_speakers(monkeypatch, phrase, decision):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.application = state.application.model_copy(update={"candidate_name": "Anika Rao K."})
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 3.703)
        clock.now = 6.360
        final = gate_result(phrase, 4.55, 1.8, speech_final=True)
        await stt._on_message(final)
        await stt._on_message(final)
        assert [e["decision"] for e in call.opening_evidence if e["event"] == "classification"] == [decision]
        assert state.agreement == "pending" and call.consent == "pending"
        assert not call.can_retain_transcript and not call.audio and not call.transcript
        assert not call.diagnostics.get("gemini_turns_started") and "recording_consent" not in prompts
        if decision == "yes":
            assert state.phase == "availability" and state.identity == "confirmed_by_caller"
            assert prompts == ["sana_identity", "sana_permission"]
        elif decision == "no":
            assert state.phase == "closing" and state.identity == "unconfirmed"
            assert call.disconnect_reason == "candidate_identity_unconfirmed"
        else:
            assert state.phase == "identity" and state.identity == "pending"
            assert prompts == ["sana_identity", "sana_identity"]

    asyncio.run(check())


@pytest.mark.parametrize(("first_reply", "requires_name", "cue"), [
    ("I didn't hear the name.", False, "Can you confirm you're the person I asked for?"),
    ("Who is calling?", True, "Could you confirm your full name?"),
])
def test_identity_connection_check_resumes_same_question_with_one_acknowledged_window(
    monkeypatch, first_reply, requires_name, cue,
):
    async def check():
        call, monitor, serializer, stt, clock, _ = setup_gate_replay(monkeypatch)
        state = call.interview
        state.application = state.application.model_copy(update={"candidate_name": "Anika Rao"})
        speech = []

        async def capture(frame):
            speech.append((frame.text_type, frame.text))

        monkeypatch.setattr(monitor, "speak", capture)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        clock.now = 3.8
        await stt._on_message(gate_result(first_reply, 2.3, .7, speech_final=True))
        await acknowledge_gate(call, serializer, "sana_identity", clock, 5)
        assert state.identity_name_required is requires_name
        prompt_id = state.gate_prompt_id
        deadline = monitor.opening_reply_cutoff(clock.now)

        clock.now = 6.5
        await stt._on_message(gate_result("This is Anika Das.", 5.5, .6, speech_final=True))
        assert state.identity == "pending" and speech[-1] == ("sentence", "I still need to confirm who I'm speaking with.")
        clock.now = 8.5
        await stt._on_message(gate_result("Can you hear me?", 7.4, .6, speech_final=True))
        assert speech[-1][1] == f"I'm here. I can hear you. {cue}"
        assert speech[-1][0] == "sana_identity"
        recovery_prompt = state.gate_prompt_id
        assert recovery_prompt > prompt_id and monitor.opening_reply_cutoff(clock.now) == deadline
        clock.now = 10
        serializer.pending["identity-recovery"] = {"_fixed_source": "sana_identity", "_prompt_id": recovery_prompt}
        await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": call.stream_id,
                                                 "name": "identity-recovery"}))
        clock.now = 10.5
        await stt._on_message(gate_result("Hello?", 9.4, .4, speech_final=True))
        assert speech[-1][1] == "I'm still here."
        assert state.gate_prompt_id == recovery_prompt and monitor.opening_reply_cutoff(clock.now) == deadline
        if requires_name:
            clock.now = 12.5
            await stt._on_message(gate_result("Yes, I am here.", 11.4, .4, speech_final=True))
            assert state.phase == "identity" and state.identity == "pending"
        clock.now = 14.5
        await stt._on_message(gate_result("It's Anika Rao speaking.", 13.4, .7, speech_final=True))
        assert state.identity == "confirmed_by_caller" and state.phase == "availability"
        assert sum(text_type == "sana_permission" for text_type, _ in speech) == 1
        assert state.agreement == "pending" and call.consent == "pending"
        assert not call.can_retain_transcript and not call.audio and not call.transcript

    asyncio.run(check())


@pytest.mark.parametrize(("suffix", "advances"), [
    ("yeah, I am.", True), ("yeah, I'm here.", True),
    ("that's not me.", False), ("I'm Anika Das.", False),
])
def test_phase351_short_pause_and_duplicate_endpoint_cannot_become_an_isolated_yes(monkeypatch, suffix, advances):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        call.interview.application = call.interview.application.model_copy(update={"candidate_name": "Anika Rao"})
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await replay_gate_pcm(call, monitor, serializer, clock, 2.10, 12, voiced=True)
        prefix = gate_result("Yeah, yeah", 2.10, .24, speech_final=True)
        await stt._on_message(prefix)
        await replay_gate_pcm(call, monitor, serializer, clock, 2.34, 38)
        await monitor.check_interview_gate(clock.now)
        assert call.interview.identity == "pending" and prompts == ["sana_identity"]
        await replay_gate_pcm(call, monitor, serializer, clock, 3.10, 18, voiced=True)
        await stt._on_message(gate_result(suffix, 3.10, .36, final=False))
        await replay_gate_pcm(call, monitor, serializer, clock, 3.46, 64)
        await stt._on_message(prefix)
        await monitor.check_interview_gate(clock.now)
        assert prompts == ["sana_identity"]  # The newer interim has yet to become final.
        await stt._on_message(gate_result(suffix, 3.10, .36, speech_final=True))
        await replay_gate_pcm(call, monitor, serializer, clock, 4.74, 34)
        await monitor.check_interview_gate(clock.now)
        assert prompts == ["sana_identity", "sana_permission" if advances else "sana_identity"]
        assert (call.interview.identity == "confirmed_by_caller") == advances
        assert call.consent == "pending" and not call.audio

    asyncio.run(check())


@pytest.mark.parametrize("correction", ["Yeah, yeah, I am.", "Yeah, yeah, I'm another person."])
def test_phase351_clarification_waits_for_a_final_near_deadline(monkeypatch, correction):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        clock.now = 3.4
        await stt._on_message(gate_result("I'm not sure", 2.5, .5, speech_final=True))
        await acknowledge_gate(call, serializer, "sana_identity", clock, 5)
        clock.now = 6.5
        await stt._on_message(gate_result("I didn't hear the name", 5.5, .8, speech_final=True))
        assert call.interview.identity == "pending" and not monitor.closing
        await replay_gate_pcm(call, monitor, serializer, clock, 22.0, 26, voiced=True)
        await stt._on_message(gate_result(correction, 22, .5, final=False))
        await replay_gate_pcm(call, monitor, serializer, clock, 22.52, 50)
        await monitor.check_interview_gate(clock.now)
        assert prompts == ["sana_identity", "sana_identity", "sentence"] and not monitor.closing
        await stt._on_message(gate_result(correction, 22, .5, speech_final=True))
        await replay_gate_pcm(call, monitor, serializer, clock, 23.52, 36)
        await monitor.check_interview_gate(clock.now)
        if correction == "Yeah, yeah, I am.":
            assert call.interview.identity == "confirmed_by_caller" and prompts.count("sana_permission") == 1
        else:
            await monitor.check_interview_gate(25.01)
            assert monitor.closing and call.interview.identity == "unconfirmed"
            assert call.disconnect_reason == "candidate_confirmation_unclear" and "sana_permission" not in prompts
        assert call.consent == "pending" and "recording_consent" not in prompts

    asyncio.run(check())


def test_phase351_late_identity_frames_cannot_confirm_participation_during_playback_clear(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await stt._on_message(gate_result("I didn't hear that", 2.4, .7, speech_final=True))
        state = call.interview
        assert state.gate_clarified and state.gate_question_heard and state.gate_played_at is None
        identity_prompt_id = state.gate_prompt_id
        serializer.writer = SimpleNamespace(has_output=lambda: True)

        async def identity_final():
            frame = TranscriptionFrame("Yeah, yeah, I am.", "candidate", "offline", finalized=True)
            frame.metadata["sana_gate_prompt"] = identity_prompt_id
            await monitor.process_frame(frame, FrameDirection.DOWNSTREAM)

        async def clear():
            assert state.phase == "availability" and state.gate_prompt_id != identity_prompt_id
            await identity_final()

        monkeypatch.setattr(monitor, "broadcast_interruption", clear)
        await identity_final()
        assert prompts == ["sana_identity", "sana_identity", "sana_permission"]
        assert state.identity == "confirmed_by_caller" and state.agreement == "pending" and call.consent == "pending"

    asyncio.run(check())
