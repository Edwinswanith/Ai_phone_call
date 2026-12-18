"""Offline opening evidence regressions and labeled participation samples."""

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest

from app.voice.phase_audit import VoicePhaseAudit
from app.voice.pipeline import GateAudioSpan
from app.voice.playback import MEDIA_WRITE, MediaWrite, PlivoWrites
from tests.test_arjun_opening_lifecycle import capture_deepak
from tests.test_arjun_phase357 import feed_final
from tests.test_interviews import acknowledge_gate, gate_result, session, setup_gate_replay


INVESTIGATION = [
    (True, "Ha, yes, go ahead."), (True, "Yeah, I am free only."),
    (True, "Sure, we can discuss now itself."), (True, "No issues, please continue."),
    (True, "No issues, I have ten minutes."), (True, "Yes, ten minutes is there."),
    (True, "I have a good fifteen mins right now."), (True, "Um, sure, go ahead then."),
    (True, "Now itself is fine for me."), (True, "No worries, I can spare the next twelve minutes."),
    (True, "Yes, please carry on. Which company is calling?"),
    (True, "Yeah, that works for me. What is this call about?"),
    (True, "I have at least twenty five minutes."), (True, "I have got half an hour."),
    (True, "Yes, yes, we can speak now itself."), (True, "I am available to talk now."),
    (True, "I can speak for the next twenty minutes, madam."),
    (False, "Ha, yes, but only after lunch."), (False, "No issues if there is no recording."),
    (False, "Yes, maybe I can stay."), (False, "I have only nine minutes."),
    (False, "Can you hear me? Yes."), (False, "Go ahead if it will take five minutes."),
    (False, "I cannot talk now. Yes, I heard you."), (False, "No. We can talk tomorrow."),
    (False, "Yes, fourteen seconds."), (False, "No issues. Actually, I cannot continue."),
    (False, "That is fine?"), (False, "I have no time now."), (False, "Please stop calling me."),
    (False, "Ten minutes?"), (False, "Yes I am ready but I do not want to continue."),
]
HOLDOUT = [
    (True, "Ah, we can discuss the role now itself."),
    (True, "No issue, I can spare a good twelve mins."),
    (True, "I am available only now."),
    (True, "Twenty minutes are there."),
    (True, "Now itself works for us."),
    (True, "Yes, I'm free. Can you explain the role first?"),
    (False, "Ah, I am free only after my meeting."),
    (False, "No issues."),
    (False, "No problem."),
    (False, "No issue, I have a good three minutes only."),
    (False, "I am only free if you can make it brief."),
    (False, "Yes, can you hear me?"),
    (False, "No, I can discuss later."),
    (False, "I have a good fifteen minutes, I think."),
]


@pytest.mark.parametrize(("accepted", "spoken"), INVESTIGATION + HOLDOUT)
def test_availability_corpus(accepted, spoken):
    assert (session("availability").interview.classify_gate(spoken)[0] == "yes") is accepted


async def open_availability(monkeypatch):
    call, monitor, serializer, stt, clock, _ = setup_gate_replay(monkeypatch)
    captured = capture_deepak(monkeypatch, call, monitor)
    call.interview.identity, call.interview.phase = "confirmed_by_caller", "availability"
    await monitor.play_interview_gate()
    await acknowledge_gate(call, serializer, "sana_permission", clock, 2)
    return call, monitor, serializer, stt, clock, captured


@pytest.mark.parametrize("negative", [
    "No", "I have only five minutes", "I don't have time", "I'm not sure", "Yes if the interview is short",
])
@pytest.mark.parametrize("layout", ["same", "overlap", "cumulative", "separate", "reversed"])
def test_final_adverse_evidence_cannot_be_erased(monkeypatch, negative, layout):
    async def check():
        call, _, _, stt, clock, _ = await open_availability(monkeypatch)
        first = (3., 3.8)
        second = {
            "same": first, "overlap": (3.1, 4.1), "cumulative": (3., 4.1),
            "separate": (4., 4.4), "reversed": (3., 4.1),
        }[layout]
        if layout == "reversed":
            await feed_final_segment(stt, clock, 4.2, *second, "Yes, I can talk")
            await feed_final_segment(stt, clock, 4.3, *first, negative)
            await feed_final(stt, clock, 4.4, *second, "Yes, I can talk")
        else:
            await feed_final_segment(stt, clock, 4.2, *first, negative)
            await feed_final(stt, clock, 4.5, *second, "Yes, I can talk")
        assert call.interview.agreement != "agreed"
        assert call.consent == "pending" and not call.can_retain_transcript

    asyncio.run(check())


async def feed_final_segment(stt, clock, at, start, end, text, *, confidence=.98, word_confidence=None, endpoint=False):
    clock.now = at
    event = gate_result(text, start, end - start, word_end=end, speech_final=endpoint)
    alternative = event.channel.alternatives[0]
    words = [word.model_copy(update={"confidence": word_confidence}) for word in alternative.words]
    event.channel.alternatives[0] = alternative.model_copy(update={"confidence": confidence, "words": words})
    await stt._on_message(event)


@pytest.mark.parametrize(("interim", "final", "start", "confidence", "accepted"), [
    ("No", "No worries, I have ten minutes.", 3., .98, True),
    ("No", "No problem, go ahead.", 3., .98, True),
    ("No", "No worries, I have ten minutes.", 3.5, .98, False),
    ("No", "Yes, I can talk.", 3., .98, False),
    ("No", "No problem, go ahead.", 3., .54, False),
    ("No I can't", "No problem, go ahead.", 3., .98, False),
    ("Yes if", "Yes, I can talk.", 3., .98, False),
])
def test_interim_reconciliation_is_limited_to_covered_courtesy(monkeypatch, interim, final, start, confidence, accepted):
    async def check():
        call, _, _, stt, clock, _ = await open_availability(monkeypatch)
        await feed_final(stt, clock, 3.4, 3., 3.3, interim, final=False)
        await feed_final_segment(stt, clock, 4.1, start, 3.9, final, confidence=confidence, endpoint=True)
        assert (call.interview.agreement == "agreed") is accepted
        assert call.consent == "pending" and not call.can_retain_transcript

    asyncio.run(check())


@pytest.mark.parametrize("last_generation", [3, 4])
def test_courtesy_revision_requires_the_same_playback_generation(monkeypatch, last_generation):
    async def check():
        call, _, _, stt, clock, _ = await open_availability(monkeypatch)
        prompt = call.interview.gate_prompt_id
        stt._gate_audio.extend([
            GateAudioSpan(24000, 27200, 3., prompt, True, False, generation=3),
            GateAudioSpan(27200, 32000, 3.4, prompt, True, False, generation=last_generation),
        ])
        await feed_final(stt, clock, 3.4, 3., 3.3, "No", final=False)
        await feed_final(stt, clock, 4.1, 3., 3.9, "No worries, I have ten minutes.")
        assert (call.interview.agreement == "agreed") is (last_generation == 3)
        assert call.consent == "pending"

    asyncio.run(check())


@pytest.mark.parametrize(("first", "second", "word", "accepted"), [
    (.54, .98, .98, True), (.98, .54, .98, False), (.98, .98, .54, False),
])
def test_confidence_revision_updates_one_unsettled_segment(monkeypatch, first, second, word, accepted):
    async def check():
        call, _, _, stt, clock, _ = await open_availability(monkeypatch)
        await feed_final_segment(stt, clock, 4., 3., 3.8, "Yes, I can talk", confidence=first)
        await feed_final_segment(stt, clock, 4.1, 3., 3.8, "Yes, I can talk",
                                 confidence=second, word_confidence=word, endpoint=True)
        await feed_final(stt, clock, 4.2, 3., 3.8, "Yes, I can talk")
        assert (call.interview.agreement == "agreed") is accepted
        assert sum(e["event"] == "gate_transition" and e["gate"] == "availability"
                   for e in call.opening_evidence) == int(accepted)
        assert call.consent == "pending" and not call.can_retain_transcript

    asyncio.run(check())


@pytest.mark.parametrize("last_reply", [None, 19, 25])
def test_settled_unclear_reply_after_recovery_gets_feedback_or_closes(monkeypatch, last_reply):
    async def check():
        call, monitor, serializer, stt, clock, captured = await open_availability(monkeypatch)
        await feed_final(stt, clock, 5, 4, 4.6, "Maybe")
        await acknowledge_gate(call, serializer, "sana_permission", clock, 8)
        await feed_final(stt, clock, 12, 11, 11.6, "Are you there?")
        await acknowledge_gate(call, serializer, "sana_permission", clock, 15)
        deadline = call.interview.availability_window.deadline
        feedback = ("flux-deepak-en", "I couldn't confirm the timing. Please tell me if you have 10 minutes now.")
        if last_reply != 25:
            await feed_final(stt, clock, 17, 16, 16.6, "I might be able to")
            assert captured[-1] == feedback
        assert call.interview.availability_window.deadline == deadline
        if last_reply is None:
            clock.now = deadline
            await monitor.check_interview_gate(clock.now)
        else:
            await feed_final(stt, clock, last_reply, last_reply - 1, last_reply - .4, "I cannot say yet.")
            assert monitor.closing
        assert call.disconnect_reason == "candidate_confirmation_unclear"
        assert captured[-1] == ("flux-deepak-en", "I'll let you go for now. Thanks for your time.")
        assert captured.count(feedback) == (0 if last_reply == 25 else 1)
        assert call.consent == "pending"

    asyncio.run(check())


def test_first_voiced_packet_is_measured_without_voice_turn():
    async def check():
        call = session("availability")
        audit = call.performance.phase_audit = VoicePhaseAudit(call.performance.epoch)
        response = audit.queue_response("sana_permission", 0, 2, attempt=3)

        async def send_text(_):
            pass

        serializer = SimpleNamespace(call=call, has_queued_audio=False)
        writer = PlivoWrites(SimpleNamespace(send_text=send_text), serializer)
        token = MEDIA_WRITE.set(MediaWrite(0, audit_response_id=response))
        try:
            for sample in (0xFF, 0xA0):
                payload = base64.b64encode(bytes([sample]) * 160).decode()
                await writer.send_text(json.dumps({"event": "playAudio", "media": {"payload": payload}}))
                if sample == 0xFF:
                    assert "first_voiced_outbound_audio" not in audit.application_responses[response].marks
        finally:
            MEDIA_WRITE.reset(token)
        marks = audit.application_responses[response].marks
        row = audit.public()["application_responses"][0]
        assert (row["id"], row["prompt_id"], row["attempt"], row["generation"]) == (response, 2, 3, 0)
        assert marks["first_outbound_audio"] < marks["first_voiced_outbound_audio"]
        assert "playback_ack" not in marks

    asyncio.run(check())


def test_reconciled_participation_does_not_start_recording_before_notice(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, _ = setup_gate_replay(monkeypatch)
        spoken = capture_deepak(monkeypatch, call, monitor)
        call.recording_mode = "prior_consent"
        call.prior_consent_at = "documented-offline"
        monitor.manager.recipients = SimpleNamespace(prior_recording_consent=lambda _number: call.prior_consent_at)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await feed_final(stt, clock, 3, 2.2, 2.8, "Yes, speaking. Who are you?")
        assert call.interview.identity == "confirmed_by_caller"
        assert call.interview.agreement == "pending" and call.consent == "pending"
        assert not call.can_retain_transcript and not call.audio
        assert spoken[-1][0] == "flux-deepak-en" and spoken[-1][1].startswith("As agreed, I'll save")
        await acknowledge_gate(call, serializer, "recording_consent", clock, 4)
        assert call.consent == "granted" and call.interview.agreement == "pending"
        await acknowledge_gate(call, serializer, "sana_permission", clock, 5)
        await feed_final(stt, clock, 6.4, 6, 6.3, "No", final=False)
        await feed_final(stt, clock, 7, 6, 6.8, "No worries, I have ten minutes.")
        await feed_final(stt, clock, 7.1, 6, 6.8, "No worries, I have ten minutes.")
        assert call.interview.agreement == "agreed" and call.consent == "granted"
        assert [e["gate"] for e in call.opening_evidence if e["event"] == "gate_transition"] == [
            "identity", "recording", "availability",
        ]
        assert spoken[-1][0] == "flux-deepak-en" and "?" in spoken[-1][1]

    asyncio.run(check())

