"""Offline Arjun availability, playback and candidate-facing wording checks."""

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import AggregatedTextFrame, TranscriptionFrame

from app.voice import pipeline
from app.voice.interview import interview_spoken_wording
from app.voice.opening_guard import OpeningGuard, identity_prefix
from app.voice.playback import PlivoWrites
from app.voice.recording_consent import spoken_decision
from tests.conftest import make_settings
from tests.test_interviews import acknowledge_gate, gate_result, replay_gate_pcm, session, setup_gate_replay


@pytest.mark.parametrize("lead", ["Okay, okay", "Alright", "Yep", "Sure", "No problem"])
@pytest.mark.parametrize("body", [
    "go ahead", "carry on", "please proceed with this interview", "tell me", "let's begin", "I’m ready to chat",
])
def test_availability_combines_natural_speech_units(lead, body):
    phrase = f"Um, {lead}, {body}. Thank you."
    assert session("availability").interview.gate_decision(phrase) == "yes"
    assert spoken_decision(phrase) == "unclear"


@pytest.mark.parametrize(("phrase", "decision"), [
    ("Okay, go on", "yes"), ("Go on", "yes"), ("Proceed", "yes"), ("Yes, continue", "yes"),
    ("Yeah, tell me", "yes"), ("Yes, please continue", "yes"), ("I'm ready", "yes"),
    ("Okay, let's start", "yes"), ("Sure, we can talk", "yes"), ("Yeah, I'm listening", "yes"),
    ("Um, O.K., then you may go right ahead", "yes"), ("I’m fine to chat right now, thanks", "yes"),
    ("I’m free now, go ahead then, please", "yes"), ("I'm ready, and let's begin", "yes"),
    ("Yep, we can certainly get started now", "yes"), ("Sure", "yes"),
    ("Okay, okay", "unclear"), ("I'm listening", "unclear"), ("Yep, if it's quick", "unclear"),
    ("Yeah, go ahead and delete the files", "unclear"), ("Sure, I think so", "unclear"),
    ("Sure, I only have two minutes to talk", "unclear"), ("Go ahead and call me tomorrow", "unavailable"),
    ("No problem, but not right now", "unavailable"), ("No, thanks", "no"),
    ("Yeah, I'm listening but I don't want to continue", "no"), ("No. Problem with my phone.", "no"),
    ("Are you automated?", "automation_question"), ("Who is calling?", "who_is_calling"),
])
def test_availability_intent_does_not_confuse_courtesy_with_agreement(phrase, decision):
    assert session("availability").interview.gate_decision(phrase) == decision


@pytest.mark.parametrize("segments", [
    [("Okay, go on", 31.5, 1.1, True)],
    [("Okay", 31.5, .25, True), ("go", 31.82, .12, False), ("on", 32.17, .18, True)],
    [("Okay", 31.5, .25, True), ("Okay", 31.5, .25, True), ("Okay, go on", 31.5, .85, True)],
])
def test_latest_call_replay_reaches_recording_after_split_availability(monkeypatch, segments):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_identity", clock, 4.656)
        await stt._on_message(gate_result("Yes", 6.1, .3, speech_final=True))
        assert call.interview.identity == "confirmed_by_caller"
        await acknowledge_gate(call, serializer, "sana_permission", clock, 23.078)
        await stt._on_message(gate_result("Okay", 25, .6, speech_final=True))
        await acknowledge_gate(call, serializer, "sana_permission", clock, 30.406)
        await replay_gate_pcm(call, monitor, serializer, clock, 31.5, 59, voiced=True)
        for text, start, duration, endpoint in segments:
            await stt._on_message(gate_result(text, start, duration, speech_final=endpoint))
            assert call.interview.agreement == "pending"
        await replay_gate_pcm(call, monitor, serializer, clock, 32.68, 67)
        await monitor.check_interview_gate(clock.now)
        assert call.interview.phase == "recording" and call.interview.agreement == "agreed"
        assert prompts.count("sana_permission") == 2 and prompts.count("recording_consent") == 1
        assert call.consent == "pending" and not call.audio and not call.transcript
        await acknowledge_gate(call, serializer, "recording_consent", clock, 35)
        await stt._on_message(gate_result("No, thank you", 35.5, .5, speech_final=True))
        assert call.interview.phase == "background" and prompts.count("sana_question") == 1
        assert call.consent == "declined" and not call.can_retain_transcript

    asyncio.run(check())


@pytest.mark.parametrize("recovers", [True, False])
def test_ambiguous_clarification_listens_until_the_response_deadline(monkeypatch, recovers):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        call.interview.phase = "availability"
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_permission", clock, 2)
        clock.now = 3
        await stt._on_message(gate_result("Okay", 2.5, .4, speech_final=True))
        await acknowledge_gate(call, serializer, "sana_permission", clock, 5)
        clock.now = 6
        await stt._on_message(gate_result("I'm listening", 5.5, .4, speech_final=True))
        await monitor.check_interview_gate(22.9)
        assert call.interview.agreement == "pending" and not monitor.closing
        assert prompts.count("sana_permission") == 2
        if recovers:
            await replay_gate_pcm(call, monitor, serializer, clock, 22.0, 26, voiced=True)
            await replay_gate_pcm(call, monitor, serializer, clock, 22.52, 55)
            await monitor.check_interview_gate(clock.now)
            assert not monitor.closing  # A reply in progress gets the bounded final-transcript grace.
            await stt._on_message(gate_result("Sure, let's begin", 22, .50, speech_final=True))
            await replay_gate_pcm(call, monitor, serializer, clock, 23.62, 32)
            await monitor.check_interview_gate(clock.now)
            assert call.interview.phase == "recording" and call.interview.agreement == "agreed"
        else:
            await monitor.check_interview_gate(23.01)
            assert monitor.closing and call.disconnect_reason == "candidate_confirmation_unclear"
        assert call.consent == "pending" and not call.audio

    asyncio.run(check())


def test_empty_endpoint_waits_for_a_delayed_availability_final(monkeypatch):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        call.interview.phase = "availability"
        call.consent = "disabled"
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, "sana_permission", clock, 2)
        await replay_gate_pcm(call, monitor, serializer, clock, 2.10, 16, voiced=True)
        await replay_gate_pcm(call, monitor, serializer, clock, 2.42, 25)
        await stt._on_message(gate_result("", 2.10, .32, speech_final=True))
        await replay_gate_pcm(call, monitor, serializer, clock, 2.92, 45)
        await monitor.check_interview_gate(clock.now)
        assert prompts.count("sana_permission") == 1 and call.interview.agreement == "pending"
        await stt._on_message(gate_result("Yep, carry on", 2.10, .32, speech_final=True))
        await replay_gate_pcm(call, monitor, serializer, clock, 3.82, 33)
        await monitor.check_interview_gate(clock.now)
        assert call.interview.agreement == "agreed" and call.interview.phase == "background"
        assert prompts.count("sana_question") == 1 and "recording_consent" not in prompts
        assert not call.can_retain_transcript

    asyncio.run(check())


@pytest.mark.parametrize("playback", ["acknowledged", "late", "interrupted", "missing", "echo"])
def test_availability_tail_requires_the_matching_prompt_checkpoint(monkeypatch, playback):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.phase = "availability"
        writer = PlivoWrites(SimpleNamespace(), serializer)
        await serializer.setup(SimpleNamespace(audio_in_sample_rate=8000))
        await monitor.play_interview_gate()
        state.availability_checkpoint = (2.0, writer.generation)
        serializer.pending["availability"] = {
            "_fixed_source": "sana_permission", "_prompt_id": state.gate_prompt_id, "_generation": writer.generation,
        }
        stt._connection = object()
        if playback == "echo":
            monkeypatch.setattr(writer, "is_exact_echo", lambda _payload: True)

        async def offline_audio(*_args):
            for frame in ():
                yield frame

        monkeypatch.setattr(pipeline.DeepgramSTTService, "run_stt", offline_audio)
        payload = base64.b64encode(b"\xa0\xa1" * 80).decode()
        message = json.dumps({"event": "media", "streamId": call.stream_id, "media": {"payload": payload}})
        for packet in range(16):
            clock.now = 2.1 + packet * .02
            frame = await serializer.deserialize(message)
            assert frame.metadata["sana_availability_tail"]
            token = pipeline.STT_AUDIO.set(frame.metadata)
            try:
                assert [output async for output in stt.run_stt(frame.audio)] == []
            finally:
                pipeline.STT_AUDIO.reset(token)
            await monitor.process_frame(frame, pipeline.FrameDirection.DOWNSTREAM)
        await stt._on_message(gate_result("All right, go right ahead", 0, .30, speech_final=True))
        assert state.gate_reply.has_complete_text == (playback != "echo")
        assert state.agreement == "pending"
        if playback == "interrupted":
            writer.output_pending = True
            assert writer.interrupt()
        clock.now = 2.55 if playback != "late" else 2.90
        if playback != "missing":
            await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": "availability"}))
        assert state.availability_tail_confirmed == (playback in {"acknowledged", "echo"})
        await replay_gate_pcm(call, monitor, serializer, clock, clock.now + .02, 68)
        await monitor.check_interview_gate(clock.now)
        if playback == "acknowledged":
            assert state.agreement == "agreed" and prompts.count("recording_consent") == 1
        else:
            assert state.agreement == "pending" and "recording_consent" not in prompts
        assert call.consent == "pending" and not call.transcript

    asyncio.run(check())


def test_interview_wording_leaves_candidate_technical_terms_intact():
    call = session("background")
    prefix = identity_prefix(call.request, interview=True)
    assert prefix is not None
    guard = OpeningGuard(prefix, interview=True)
    technical = "How did you evaluate the language model for the AI assistant you built?"
    assert interview_spoken_wording(technical) == technical
    assert interview_spoken_wording("What did you build as an AI engineer?") == "What did you build as an AI engineer?"
    assert interview_spoken_wording(f"I automatically generate these questions. {technical}") == technical
    assert guard.apply(f"I'm Arjun, a virtual recruiter calling about your application. {technical}") == technical
    assert guard.apply(f"This is an automated call. {technical}") == technical


def test_transcription_aside_is_removed_before_deepak_synthesis(monkeypatch):
    async def check():
        call = session("background")
        settings = make_settings(deepgram_api_key="offline", sana_tts_english_model="flux-deepak-en")
        tts = pipeline.DeepgramFluxTTSService(settings, pipeline.FluxSpeech(settings), call)
        captured = []

        async def synthesize(_speech, model, words):
            captured.append((model, words))
            yield bytes(320)

        async def noop(*_args, **_kwargs):
            pass

        monkeypatch.setattr(pipeline.FluxSpeech, "stream", synthesize)
        for metric in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_tts_usage_metrics"):
            monkeypatch.setattr(tts, metric, noop)

        question = "How did you use live transcription in your app?"
        notice = "As agreed, I'll save the audio and transcript of this interview for recruitment review."
        aside = " ".join(("I use", "live transcription."))
        assert interview_spoken_wording(f"{aside} {question}") == question
        assert interview_spoken_wording(f"Your speech is transcribed live. {notice}") == notice
        assert not [chunk async for chunk in tts.run_tts(aside, "aside")]
        assert [chunk async for chunk in tts.run_tts(f"{aside} {notice}", "notice")]
        assert [chunk async for chunk in tts.run_tts(f"I'm your virtual recruiter. {notice}", "role")]
        assert [chunk async for chunk in tts.run_tts(question, "question")]
        assert captured == [("flux-deepak-en", notice), ("flux-deepak-en", notice), ("flux-deepak-en", question)]

    asyncio.run(check())


@pytest.mark.parametrize("recording", ["granted", "declined", "prior_consent", "disabled"])
def test_authorized_live_opening_and_recording_wording_at_deepak_adapter(monkeypatch, recording):
    async def check():
        call = session()
        state = call.interview
        state.organization = "Example Systems"
        state.application = state.application.model_copy(update={"role": "AI/ML Engineer"})
        call.recording_mode = recording if recording in {"prior_consent", "disabled"} else "verbal_consent"
        if recording == "prior_consent":
            call.prior_consent_at = "2026-12-17T00:00:00Z"
        capture, opted_out, saved = [], [], []
        settings = make_settings(deepgram_api_key="offline", sana_tts_english_model="flux-deepak-en")

        async def noop(*_args, **_kwargs):
            pass

        async def synthesize(_speech, voice, text):
            capture.append((voice, text))
            yield bytes(320)

        async def receive_text(_tts, frame, context_id):
            assert [output async for output in _tts.run_tts(frame.text, context_id)]

        async def recording_started():
            saved.append(call.consent)

        monkeypatch.setattr(pipeline.FrameProcessor, "process_frame", noop)
        monkeypatch.setattr(pipeline.FluxSpeech, "stream", synthesize)
        monkeypatch.setattr(pipeline.TTSService, "_handle_aggregated_text", receive_text)
        tts = pipeline.DeepgramFluxTTSService(settings, pipeline.FluxSpeech(settings), call)
        for metric in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_tts_usage_metrics"):
            monkeypatch.setattr(tts, metric, noop)

        async def queue_frame(frame):
            await tts._handle_aggregated_text(AggregatedTextFrame(frame.text, frame.text_type, raw_text=frame.text),
                                              str(len(capture)))

        serializer = pipeline.TrackedPlivoSerializer(call)
        manager = SimpleNamespace(
            checkpoint=lambda _call: None,
            recipients=SimpleNamespace(prior_recording_consent=lambda _number: call.prior_consent_at,
                                       clear_prior_consent=lambda **_kwargs: None),
            store=SimpleNamespace(opt_out=lambda number: opted_out.append(number)),
        )
        monitor = pipeline.InputMonitor(call, serializer, manager,
                                        SimpleNamespace(start_recording=recording_started, stop_recording=noop))
        monitor.worker = SimpleNamespace(queue_frame=queue_frame)
        serializer.on_disclosure_played = monitor.on_disclosure_played
        monkeypatch.setattr(monitor, "broadcast_interruption", noop)
        await monitor.play_interview_gate()
        assert capture[-1][1].endswith("Am I speaking with Robin Test?")
        state.identity, state.phase = "confirmed_by_caller", "availability"
        await monitor.play_interview_gate()
        assert capture[-1][1] == ("Hi, I'm Arjun. I'm calling about your application for the "
                                  "A I/ML Engineer position at Example Systems. "
                                  "Do you have about 10 minutes to chat?")
        state.introduction_played = True
        await monitor.play_interview_gate(clarification=True, explain_automation=True)
        assert capture[-1][1] == "Yes, this is an automated call. Is now a good time to chat for 10 minutes?"
        state.agreement = "agreed"
        if recording == "disabled":
            call.consent = "disabled"
            await monitor.start_interview_questions()
            assert not any("May I save" in text for _, text in capture)
        else:
            state.phase = "recording"
            await monitor.play_recording_notice()
            assert not saved
            if recording == "prior_consent":
                assert capture[-1][1] == ("As agreed, I'll save the audio and transcript of this interview for recruitment review. "
                                          "Say 'stop recording' at any time.")
            else:
                assert capture[-1][1] == "Separately, may I save this interview's audio and transcript? You can continue with the interview if you decline."
            serializer.pending["notice"] = {"_disclosure": True, "_fixed_source": "recording_consent",
                                            "_prompt_id": state.gate_prompt_id}
            await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": "notice"}))
            if recording != "prior_consent":
                await monitor.resolve_consent(recording)
            assert bool(saved) == (recording != "declined")
        assert "What's a recent project where you used APIs?" in capture[-1][1]
        if recording in {"granted", "prior_consent"}:
            await monitor.stop_saving()
            assert call.consent == "withdrawn" and capture[-1][1] == "I've stopped recording. We'll continue without saving this call."
        await monitor.process_frame(TranscriptionFrame("Please don't call me again.", "candidate", "offline", finalized=True),
                                    pipeline.FrameDirection.DOWNSTREAM)
        assert opted_out == [call.request.to]
        assert capture[-1][1] == "I've noted your request. We won't call you again. Take care."
        assert all(voice == "flux-deepak-en" for voice, _ in capture)
        assert sum("I'm Arjun" in text for _, text in capture) == 1

    asyncio.run(check())
