"""Exercise opening decisions at the STT, playback and final speech boundaries."""

import asyncio
import base64
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import AggregatedTextFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection

from app.voice import pipeline
from tests.conftest import make_settings
from tests.test_interviews import acknowledge_gate, gate_result, replay_gate_pcm, setup_gate_replay


async def deliver(stt, clock, text, finish):
    clock.now = finish
    await stt._on_message(gate_result(text, finish - .55, .45, speech_final=True))


def capture_deepak(monkeypatch, call, monitor):
    settings = make_settings(deepgram_api_key="offline", sana_tts_english_model="flux-deepak-en")
    tts = pipeline.DeepgramFluxTTSService(settings, pipeline.FluxSpeech(settings), call)
    captured = []

    async def synthesize(_speech, model, text):
        captured.append((model, text))
        yield bytes(320)

    async def render(service, frame, context_id):
        assert [chunk async for chunk in service.run_tts(frame.text, context_id)]

    async def noop(*args, **kwargs):
        pass

    async def speak(frame):
        await tts._handle_aggregated_text(
            AggregatedTextFrame(frame.text, frame.text_type, raw_text=frame.text), str(len(captured)),
        )

    monkeypatch.setattr(pipeline.FluxSpeech, "stream", synthesize)
    monkeypatch.setattr(pipeline.TTSService, "_handle_aggregated_text", render)
    for metric in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_tts_usage_metrics"):
        monkeypatch.setattr(tts, metric, noop)
    monkeypatch.setattr(monitor, "speak", speak)
    return captured


async def starter_ack(call, serializer, text):
    serializer.pending["first"] = {
        "_fixed_source": "sana_question", "_prompt_id": call.interview.gate_prompt_id, "_context_text": text,
    }
    message = json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": "first"})
    await serializer.deserialize(message)
    await serializer.deserialize(message)


def test_stop_before_recording_notice_ack_prevents_a_late_start(monkeypatch):
    async def exercise():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        call.recording_mode = "prior_consent"
        call.prior_consent_at = "2026-12-17T08:00:00Z"
        revoked = []
        monitor.manager.recipients = SimpleNamespace(
            prior_recording_consent=lambda _number: None if revoked else call.prior_consent_at,
            clear_prior_consent=lambda *, number: revoked.append(number),
        )
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await deliver(stt, clock, "Yes, speaking.", 3)
        assert call.interview.phase == "recording" and call.consent == "pending"
        assert not call.can_retain_transcript and "sana_permission" not in prompts
        serializer.pending["old_notice"] = {
            "_fixed_source": "recording_consent", "_disclosure": True, "_prompt_id": call.interview.gate_prompt_id,
        }
        await deliver(stt, clock, "Stop recording.", 6)
        await serializer.deserialize(json.dumps({
            "event": "playedStream", "streamId": call.stream_id, "name": "old_notice",
        }))
        assert call.interview.phase == "availability" and call.consent == "declined"
        assert call.interview.agreement == "pending"
        assert revoked == [call.request.to] and not call.consent_prompt_played and not call.can_retain_transcript
        assert prompts == ["sana_identity", "recording_consent", "sana_permission"]

    asyncio.run(exercise())


def test_withdrawal_during_early_recorder_start_resumes_availability(monkeypatch):
    async def exercise():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        call.recording_mode = "prior_consent"
        call.record_audio = True
        call.prior_consent_at = "documented-offline"
        monitor.manager.recipients = SimpleNamespace(
            prior_recording_consent=lambda _number: call.prior_consent_at,
            clear_prior_consent=lambda **_kwargs: None,
        )

        async def stop_recording():
            pass

        monitor.buffer.start_recording = monitor.stop_saving
        monitor.buffer.stop_recording = stop_recording
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await deliver(stt, clock, "Yes, speaking.", 3)
        await acknowledge_gate(call, serializer, "recording_consent", clock, 4)
        assert call.consent == "withdrawn" and call.interview.agreement == "pending"
        assert call.interview.phase == "availability"
        assert prompts == ["sana_identity", "recording_consent", "sana_permission"]

    asyncio.run(exercise())


@pytest.mark.parametrize(("answer", "phase"), [
    ("No, thank you.", "closing"),
    ("Yes, but only if we finish in two minutes.", "availability"),
])
def test_documented_recording_permission_does_not_authorize_unconfirmed_participation(monkeypatch, answer, phase):
    async def exercise():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        call.recording_mode = "prior_consent"
        call.prior_consent_at = "2026-12-17T08:00:00Z"
        monitor.manager.recipients = SimpleNamespace(prior_recording_consent=lambda _number: call.prior_consent_at)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await deliver(stt, clock, "Yes, speaking.", 3)
        await acknowledge_gate(call, serializer, "recording_consent", clock, 3.5)
        await acknowledge_gate(call, serializer, "sana_permission", clock, 4)
        await deliver(stt, clock, answer, 5)
        assert call.interview.identity == "confirmed_by_caller" and call.interview.phase == phase
        assert call.interview.agreement != "agreed" and call.consent == "granted"
        assert call.recording_authorized_at and call.interview.questions_asked == 0
        assert "sana_question" not in prompts

    asyncio.run(exercise())


@pytest.mark.parametrize("split", [False, True])
def test_compound_dialogue_reaches_first_question_once(monkeypatch, split):
    async def exercise():
        call, monitor, serializer, stt, clock, _ = setup_gate_replay(monkeypatch)
        state = call.interview
        state.organization = "Example Systems"
        state.organization_verified = True
        captured = capture_deepak(monkeypatch, call, monitor)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        if split:
            await replay_gate_pcm(call, monitor, serializer, clock, 2.1, 20, voiced=True)
            prefix = gate_result("Yep Robin Test here", 2.1, .4, speech_final=True)
            await stt._on_message(prefix)
            await replay_gate_pcm(call, monitor, serializer, clock, 2.5, 15)
            await replay_gate_pcm(call, monitor, serializer, clock, 2.8, 22, voiced=True)
            final = gate_result("who am I speaking with", 2.8, .44, speech_final=True)
            await stt._on_message(final)
            await stt._on_message(prefix)
            await replay_gate_pcm(call, monitor, serializer, clock, 3.24, 72)
            await monitor.check_interview_gate(clock.now)
        else:
            await deliver(stt, clock, "Yep, Robin Test here. Who am I speaking with?", 3)
        assert state.identity == "confirmed_by_caller" and state.agreement == "pending"
        assert call.consent == "pending" and not call.can_retain_transcript
        assert captured[-1] == ("flux-deepak-en", "Hi, I'm Arjun, a virtual recruiter calling regarding your application "
                               "for the Full Stack Developer position at Example Systems. "
                               "Do you have about 10 minutes to chat?")

        await acknowledge_gate(call, serializer, "sana_permission", clock, 6)
        await deliver(stt, clock, "I can give you the next twelve minutes, then I need to leave. Which company is this?", 7)
        assert state.agreement == "agreed" and call.consent == "pending"
        assert captured[-1][1] == ("I'm calling on behalf of Example Systems. Separately, may I save this interview's audio "
                                   "and transcript? You can continue with the interview if you decline.")
        await acknowledge_gate(call, serializer, "recording_consent", clock, 9)
        await deliver(stt, clock, "What exactly will be saved?", 10)
        assert not call.can_retain_transcript and state.phase == "recording"
        assert captured[-1][1].startswith("The permission is to save this interview's audio and transcript.")
        await acknowledge_gate(call, serializer, "recording_consent", clock, 20)
        await deliver(stt, clock, "Yes, you can record.", 21)
        await deliver(stt, clock, "Yes, you can record.", 21.05)
        assert call.consent == "granted" and state.starter_pending and state.questions_asked == 0
        await starter_ack(call, serializer, captured[-1][1])
        assert not state.starter_pending and state.questions_asked == 1
        assert state.last_question == monitor.starter_question
        assert sum("Am I speaking with" in text for _, text in captured) == 1
        assert sum("Do you have about" in text for _, text in captured) == 1
        assert [e["reason"] for e in call.opening_evidence if e["event"] == "gate_transition"] == [
            "availability", "recording", "starter",
        ]
        assert sum(e["event"] == "starter_acknowledged" for e in call.opening_evidence) == 1
        assert not call.transcript and not call.audio and not call.diagnostics.get("gemini_turns_started")
        assert all(voice == "flux-deepak-en" for voice, _ in captured)

    asyncio.run(exercise())


@pytest.mark.parametrize(("answer", "decision"), [
    ("I’m free for the next quarter of an hour. Which organisation are you with?", "agreed"),
    ("Sure, we can speak now. Sorry, I have an appointment in five minutes.", "pending"),
    ("I can talk, provided you don't save this call.", "pending"),
    ("No, I can't stay on now. Are you still on the line?", "declined"),
])
def test_independent_availability_examples_use_the_duration_gate(monkeypatch, answer, decision):
    async def exercise():
        call, monitor, serializer, stt, clock, _ = setup_gate_replay(monkeypatch)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await deliver(stt, clock, "Speaking.", 3)
        await acknowledge_gate(call, serializer, "sana_permission", clock, 4)
        await deliver(stt, clock, answer, 5)
        assert call.interview.agreement == decision
        assert call.consent == "pending" and not call.can_retain_transcript

    asyncio.run(exercise())


def test_unverified_caller_question_and_late_opt_out(monkeypatch):
    async def exercise():
        call, monitor, serializer, stt, clock, _ = setup_gate_replay(monkeypatch)
        captured = capture_deepak(monkeypatch, call, monitor)
        opted_out = []
        monitor.manager.store = SimpleNamespace(opt_out=opted_out.append)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await deliver(stt, clock, "You've reached his flatmate. Who are you?", 3)
        assert call.interview.identity == "pending"
        assert "virtual recruiter" in captured[-1][1] and "Robin" not in captured[-1][1]
        assert "Full Stack Developer" not in captured[-1][1]
        await acknowledge_gate(call, serializer, "sana_identity", clock, 4)
        await deliver(stt, clock, "Yes, Robin Test here. Please don't call me again.", 5)
        assert call.disconnect_reason == "opt_out" and opted_out == [call.request.to]
        assert not call.can_retain_transcript and call.interview.agreement == "pending"

    asyncio.run(exercise())


def test_interruption_recovery_revalidates_after_receiving_a_final(monkeypatch):
    async def exercise():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await deliver(stt, clock, "I didn't hear the name.", 3)
        state = call.interview
        state.gate_interrupted_at = 3
        prompt_id = state.gate_prompt_id
        clock.now = 6
        writer = SimpleNamespace(has_output=lambda: True)
        serializer.writer = writer

        async def final_while_clearing():
            writer.has_output = lambda: False
            late = TranscriptionFrame("Yes, this is Robin Test.", "caller", "offline", finalized=True)
            late.metadata["sana_gate_prompt"] = prompt_id
            await monitor.process_frame(late, FrameDirection.DOWNSTREAM)

        monkeypatch.setattr(monitor, "broadcast_interruption", final_while_clearing)
        await monitor.check_interrupted_prompt(clock.now)
        assert prompts == ["sana_identity", "sana_identity", "sana_permission"]
        assert state.agreement == "pending" and call.consent == "pending"

    asyncio.run(exercise())


def test_expired_recording_and_first_question_ack_race(monkeypatch):
    async def exercise():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.phase, state.identity, state.agreement = "recording", "confirmed_by_caller", "agreed"
        await monitor.play_recording_notice()
        await acknowledge_gate(call, serializer, "recording_consent", clock, 2)
        await deliver(stt, clock, "Yes, you can record.", 11)
        assert call.consent == "pending"
        await monitor.check_consent_timeout(clock.now, make_settings())
        assert call.consent == "timed_out" and not call.can_retain_transcript and state.starter_pending
        forwarded = []

        async def forward(frame, direction):
            forwarded.append(frame)

        monkeypatch.setattr(monitor, "push_frame", forward)
        await monitor.process_frame(
            TranscriptionFrame("I deployed an API.", "caller", "offline", finalized=True), FrameDirection.DOWNSTREAM,
        )
        assert not forwarded and state.questions_asked == 0

        async def ack_while_clearing():
            await starter_ack(call, serializer, monitor.starter_question)

        monkeypatch.setattr(monitor, "broadcast_interruption", ack_while_clearing)
        await monitor.check_starter_playback(30)
        assert prompts == ["recording_consent", "sana_question"]
        assert state.questions_asked == 1 and not state.starter_pending

    asyncio.run(exercise())


@pytest.mark.parametrize("fixture_id", ["indian-english-01", "soft-speech-01"])
def test_reserved_synthetic_audio_and_matching_transcript_do_not_authorize(monkeypatch, fixture_id):
    async def exercise():
        directory = Path(__file__).resolve().parents[2] / "benchmarks" / "voice_lab" / "audio_fixtures"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        metadata = manifest["entries"][fixture_id]
        ffmpeg = make_settings().ffmpeg_path
        ulaw = subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-i", str(directory / metadata["file"]),
             "-ar", "8000", "-ac", "1", "-f", "mulaw", "-"],
            check=True, capture_output=True,
        ).stdout
        assert len(ulaw) > 160
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 2)
        await deliver(stt, clock, "Yes, speaking.", 3)
        await acknowledge_gate(call, serializer, "sana_permission", clock, 5)
        start = 5.2
        for offset in range(0, len(ulaw), 160):
            clock.now = start + offset / 8000
            payload = base64.b64encode(ulaw[offset:offset + 160].ljust(160, b"\xff")).decode("ascii")
            audio = await serializer.deserialize(json.dumps({
                "event": "media", "streamId": call.stream_id, "media": {"payload": payload},
            }))
            assert audio is not None
            await monitor.process_frame(audio, FrameDirection.DOWNSTREAM)
        duration = len(ulaw) / 8000
        await stt._on_message(gate_result(metadata["reference"], start, duration, speech_final=True))
        await replay_gate_pcm(call, monitor, serializer, clock, clock.now + .02, 72)
        await monitor.check_interview_gate(clock.now)
        assert call.interview.agreement == "pending" and call.consent == "pending"
        assert call.diagnostics["inbound_audio_frames"] >= len(ulaw) // 160
        assert "recording_consent" not in prompts and not call.can_retain_transcript

    asyncio.run(exercise())
