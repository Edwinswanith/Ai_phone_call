"""Identity reliability against synthetic STT and Plivo playback events."""

import asyncio
import json
from math import ceil
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import TTSAudioRawFrame, TTSStartedFrame
from pipecat.processors.frame_processor import FrameDirection

from app.voice.interview import identity_decision
from app.voice.pipeline import AudioBacklog, GateAudioSpan, OutputMonitor
from tests.test_interviews import acknowledge_gate, gate_result, replay_gate_pcm, session, setup_gate_replay


@pytest.mark.parametrize(("reply", "decision"), [
    ("Yes, I am here?", "yes"),
    ("Yes, that's me?", "yes"),
    ("I am.", "yes"),
    ("Uh, yeah, that's right?", "yes"),
    ("You've got the right person?", "yes"),
    ("No problem, that's me?", "yes"),
    ("Yes, I am here? Can you hear me?", "yes"),
    ("It's Anika Rao speaking?", "yes"),
    ("Yep sir, I'm here only.", "yes"),
    ("Am I Anika Rao?", "unclear"),
    ("Anika Rao?", "unclear"),
    ("No problem.", "unclear"),
    ("Yes, I think this is Anika Rao.", "unclear"),
    ("Sure, Anika Rao is here. I'll get her.", "unclear"),
    ("Yes, I'm Anika Das?", "unclear"),
    ("Yes. Sorry, I'm Anika Das.", "unclear"),
    ("Yeah, I'm here if you mean Anika Rao.", "unclear"),
    ("Yes, speaking? But no, this is the wrong number.", "no"),
    ("Hello, can you hear me?", "connection_check"),
    ("Yes, I can chat for ten minutes.", "unclear"),
])
def test_identity_evidence_does_not_depend_on_automatic_question_marks(reply, decision):
    state = session().interview
    state.application = state.application.model_copy(update={"candidate_name": "Anika Rao"})
    assert state.gate_decision(reply) == decision


def test_speech_benchmark_can_classify_the_raw_and_normalized_response():
    assert identity_decision("Yes, I am here?", "yes i am here", "Anika Rao") == ("yes", "explicit_confirmation")


async def finish_reply(call, monitor, serializer, stt, clock, phrase, voice_at, final_at, decision_at):
    await replay_gate_pcm(call, monitor, serializer, clock, voice_at, 23, voiced=True)
    quiet_at = voice_at + .46
    await replay_gate_pcm(call, monitor, serializer, clock, quiet_at, int((final_at - quiet_at) / .02) + 1)
    clock.now = final_at
    await stt._on_message(gate_result(phrase, voice_at, .44, speech_final=True))
    await replay_gate_pcm(call, monitor, serializer, clock, final_at, int((decision_at - final_at) / .02) + 1)
    clock.now = decision_at
    await monitor.check_interview_gate(decision_at)


async def checkpoint(call, serializer, clock, name, time, prompt_id):
    clock.now = time
    serializer.pending[name] = {"_fixed_source": "sana_identity", "_prompt_id": prompt_id}
    await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": name}))


def test_1628_style_identity_recovery_accepts_late_confirmation_after_empty_final(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.application = state.application.model_copy(update={"candidate_name": "Anika Rao"})
        clock.now = 1.032
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 4.266)
        # These utterances are synthetic. The live call did not preserve words.
        await finish_reply(call, monitor, serializer, stt, clock, "Maybe?", 5.157, 6.641, 7.282)
        assert state.gate_clarified and state.identity == "pending"
        clarification_id = state.gate_prompt_id
        await acknowledge_gate(call, serializer, "sana_identity", clock, 10.704)
        await finish_reply(call, monitor, serializer, stt, clock, "Good afternoon.", 11.157, 13.235, 14.032)
        assert state.identity == "pending"
        original_deadline = monitor.opening_reply_cutoff(clock.now)
        await finish_reply(call, monitor, serializer, stt, clock, "Can you hear me?", 17.985, 20.000, 20.782)
        recovery_id = state.gate_prompt_id
        assert recovery_id > clarification_id
        assert prompts[-1] == "sana_identity"

        clock.now = 24.235
        await stt._on_message(gate_result("", 24.0, .96, speech_final=True))
        assert not state.gate_reply.has_complete_text
        await checkpoint(call, serializer, clock, "old-clarification", 25.9, clarification_id)
        assert monitor.opening_reply_cutoff(clock.now) == original_deadline
        await checkpoint(call, serializer, clock, "recovery", 26.2, recovery_id)
        extended_deadline = monitor.opening_reply_cutoff(clock.now)
        assert 35.0 < extended_deadline < 47
        await checkpoint(call, serializer, clock, "recovery-duplicate", 28.0, recovery_id)
        assert monitor.opening_reply_cutoff(clock.now) == extended_deadline

        clock.now = 30.782
        await monitor.check_interview_gate(clock.now)
        assert not monitor.closing
        await finish_reply(call, monitor, serializer, stt, clock, "Yes, I am here?", 31.0, 32.4, 33.2)
        assert state.identity == "confirmed_by_caller" and state.phase == "availability"
        assert state.agreement == "pending" and call.consent == "pending"
        assert not call.can_retain_transcript and not call.transcript and not call.audio
        assert sum(e["event"] == "gate_transition" and e["gate"] == "identity" for e in call.opening_evidence) == 1
        assert not call.diagnostics.get("gemini_turns_started")

    asyncio.run(check())


@pytest.mark.parametrize("delivery", ["current", "late", "missing", "stale_attempt"])
def test_identity_overlap_and_acknowledgment_are_bound_to_delivered_prompt(monkeypatch, delivery):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        await serializer.setup(SimpleNamespace(audio_in_sample_rate=8000))
        await monitor.play_interview_gate()
        identifier = state.gate_prompt_id
        state.identity_window.checkpoint = (4.0, None)
        stt._gate_audio.append(GateAudioSpan(32000, 35200, 4.0, identifier, False, False, identity_tail=True))
        clock.now = 4.4
        await stt._on_message(gate_result("Yes, speaking?", 4.04, .3, speech_final=True))
        assert state.identity == "pending" and state.gate_reply.has_complete_text
        if delivery == "current":
            await checkpoint(call, serializer, clock, "stale", 4.42, identifier - 1)
            assert state.gate_played_at is None
            await checkpoint(call, serializer, clock, "identity", 4.44, identifier)
            await replay_gate_pcm(call, monitor, serializer, clock, 4.46, 75)
            await monitor.check_interview_gate(clock.now)
            assert state.identity == "confirmed_by_caller" and prompts.count("sana_permission") == 1
        elif delivery == "late":
            await checkpoint(call, serializer, clock, "late", 5, identifier)
            await replay_gate_pcm(call, monitor, serializer, clock, 5.02, 75)
            await monitor.check_interview_gate(clock.now)
            assert not state.gate_reply.has_complete_text and state.identity == "pending"
        elif delivery == "missing":
            await replay_gate_pcm(call, monitor, serializer, clock, 4.42, 75)
            await monitor.check_interview_gate(clock.now)
            assert state.identity == "pending" and "sana_permission" not in prompts
        else:
            await checkpoint(call, serializer, clock, "initial", 5, identifier)
            stt._gate_audio.clear()
            await finish_reply(call, monitor, serializer, stt, clock, "Can you hear me?", 15, 16.2, 16.92)
            recovery_id = state.gate_prompt_id
            deadline = monitor.opening_reply_cutoff(clock.now)
            assert recovery_id > identifier
            state.gate_attempt += 1
            await checkpoint(call, serializer, clock, "superseded", 21.5, recovery_id)
            assert monitor.opening_reply_cutoff(clock.now) == deadline
            assert call.diagnostics["ignored_stale_identity_recovery_acks"] == 1
        assert call.consent == "pending" and not call.transcript

    asyncio.run(check())


def test_identity_empty_final_gets_one_reprompt_and_never_confirms(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await replay_gate_pcm(call, monitor, serializer, clock, 3, 24, voiced=True)
        await replay_gate_pcm(call, monitor, serializer, clock, 3.48, 42)
        clock.now = 4.32
        await stt._on_message(gate_result("", 3.0, .9, speech_final=True))
        await replay_gate_pcm(call, monitor, serializer, clock, 4.34, 110)
        await monitor.check_interview_gate(clock.now)
        assert prompts == ["sana_identity", "sana_identity"]
        assert call.diagnostics["sana_identity_empty_reply_reprompt"] == 1
        assert state.identity == "pending" and not state.gate_reply.has_complete_text
        cutoff = monitor.opening_reply_cutoff(clock.now)
        await checkpoint(call, serializer, clock, "expired", cutoff + .1, state.gate_prompt_id)
        assert monitor.opening_reply_cutoff(clock.now) == cutoff
        await monitor.check_interview_gate(clock.now)
        assert monitor.closing and state.identity == "unconfirmed" and call.consent == "pending"
        assert prompts.count("sana_identity") == 2 and "sana_permission" not in prompts

    asyncio.run(check())


def test_connection_check_near_expiry_allows_delivery_but_keeps_phase_cap(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await finish_reply(call, monitor, serializer, stt, clock, "Maybe?", 16, 17.4, 18.1)
        await acknowledge_gate(call, serializer, "sana_identity", clock, 20)
        old_deadline = monitor.opening_reply_cutoff(clock.now)
        assert old_deadline == 38
        await finish_reply(call, monitor, serializer, stt, clock, "Can you hear me?", 35.2, 36.6, 37.3)
        current_id = state.gate_prompt_id
        delivery_deadline = monitor.opening_reply_cutoff(clock.now)
        assert old_deadline < delivery_deadline < state.identity_window.limit
        await monitor.check_interview_gate(39)
        assert not monitor.closing
        await checkpoint(call, serializer, clock, "heard", 41.5, current_id)
        assert monitor.opening_reply_cutoff(clock.now) == state.identity_window.limit == 46
        await checkpoint(call, serializer, clock, "duplicate", 44, current_id)
        assert monitor.opening_reply_cutoff(clock.now) == 46
        await monitor.check_interview_gate(46)
        assert monitor.closing and state.identity == "unconfirmed" and prompts.count("sana_identity") == 3

    asyncio.run(check())


def test_identity_opt_out_wins_over_positive_evidence(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        recorded = []
        monitor.manager.store = type("Store", (), {"opt_out": staticmethod(recorded.append)})()
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        clock.now = 4
        await stt._on_message(gate_result("Yes, that's me? Please don't call me again.", 3, .85, speech_final=True))
        assert recorded and call.opted_out and call.disconnect_reason == "opt_out"
        assert call.interview.identity == "pending" and call.consent == "pending"
        assert prompts == ["sana_identity", "sana_closing"]

    asyncio.run(check())


def test_identity_latency_with_mocked_stt_and_first_tts_audio(monkeypatch, capsys):
    classifications, final_to_decision, decision_to_audio = [], [], []
    examples = ("Yes, I'm here?", "You've got the right person.", "It's Anika Rao speaking?", "Yep sir, I'm here only.")
    classifier = session().interview
    classifier.application = classifier.application.model_copy(update={"candidate_name": "Anika Rao"})
    for _ in range(300):
        for example in examples:
            began = perf_counter_ns()
            assert classifier.assess_opening(example).decision.kind == "yes"
            classifications.append((perf_counter_ns() - began) / 1e3)

    async def check():
        for index in range(16):
            call, monitor, serializer, stt, clock, _ = setup_gate_replay(monkeypatch)
            call.interview.application = classifier.application
            events = {}
            trace = call.trace_opening
            backlog = AudioBacklog()
            output = OutputMonitor(call, serializer, type("Wire", (), {"generation": 0})(), monitor, backlog)

            def observe(event, **details):
                events[event] = (clock.now, perf_counter_ns())
                trace(event, **details)

            async def speak(_frame):
                await output.process_frame(TTSStartedFrame(), FrameDirection.DOWNSTREAM)
                await asyncio.sleep(.003)
                await output.process_frame(TTSAudioRawFrame(bytes(320), 8000, 1), FrameDirection.DOWNSTREAM)

            monkeypatch.setattr(call, "trace_opening", observe)
            monkeypatch.setattr(monitor, "speak", speak)
            await monitor.play_interview_gate()
            await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
            final_at = 3.7 + index % 6 * .02
            decision_at = 4.71 + index % 4 * .05
            await finish_reply(call, monitor, serializer, stt, clock, examples[index % len(examples)], 3, final_at, decision_at)
            assert call.interview.identity == "confirmed_by_caller"
            final_to_decision.append((events["classification"][0] - events["final_received"][0]) * 1000)
            decision_to_audio.append((events["prompt_first_audio"][1] - events["classification"][1]) / 1e6)

    asyncio.run(check())

    def summary(samples):
        ordered = sorted(samples)
        return {"n": len(samples), "median": round(median(ordered), 2), "p95": round(ordered[ceil(len(samples) * .95) - 1], 2)}

    with capsys.disabled():
        print("Phase 3.5.6 latency", json.dumps({
            "classification_cpu_us": summary(classifications),
            "final_to_decision_mock_clock_ms": summary(final_to_decision),
            "decision_to_mock_audio_wall_ms": summary(decision_to_audio),
        }))
