"""Source-path tests using mocked provider SDKs and a local media transport."""

import asyncio
import base64
import json
import struct
from threading import Event
from types import SimpleNamespace

import pytest
from google.genai.models import AsyncModels
from google.genai.types import Candidate, Content, GenerateContentResponse, Part
from pipecat.audio import g711
from pipecat.frames.frames import (
    InputAudioRawFrame, InterimTranscriptionFrame, TranscriptionFrame, VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.voice import pipeline
from app.voice.phase_audit import MAX_PACKET_SAMPLES, VoicePhaseAudit, latency_summary_ns
from app.voice.playback import PlivoWrites
from tests.test_interviews import gate_result, session, setup_gate_replay
from tests.test_sana_microphone import URL, headers, microphone_client  # noqa: F401


def test_audit_latency_summary_is_bounded_and_never_invents_missing_measurements():
    audit = VoicePhaseAudit(0)
    for index in range(MAX_PACKET_SAMPLES + 1):
        audit.admit(320)
        audit.forward(index * 1000, index * 1000 + 50, index * 1000 + 100, 320)
    result = audit.public()
    assert result["admitted_pcm_bytes"] == result["forwarded_pcm_bytes"] == 320 * (MAX_PACKET_SAMPLES + 1)
    assert result["retained_packet_spans"] == MAX_PACKET_SAMPLES and result["omitted_packet_spans"] == 1
    assert result["latency"]["application_queue_to_playback_ack"] == latency_summary_ns([])
    assert latency_summary_ns([i * 1_000_000 for i in range(1, 21)]) == {
        "n": 20, "median_ms": 10.5, "p90_ms": 18.0, "p95_ms": 19.0, "max_ms": 20.0,
    }
    assert "phase_audit" not in session().performance.public()


def test_audit_incoming_mulaw_is_compared_with_stt_socket_bytes(monkeypatch):
    async def check():
        call, monitor, serializer, stt, _clock, _prompts = setup_gate_replay(monkeypatch)
        call.performance.phase_audit = VoicePhaseAudit(call.performance.epoch)
        await serializer.setup(SimpleNamespace(audio_in_sample_rate=8000))
        forwarded = []

        async def send(audio):
            forwarded.append(audio)

        stt._connection = SimpleNamespace(send_media=send)
        stt._sample_rate = 8000
        stt._measure_audio = True
        # These known G.711 codewords encode silence, alternating ±988, and codec full scale.
        first = bytes([0xCE, 0x4E]) * 80
        middle = b"\xff" * 80
        last = bytes([0x80, 0x00]) * 120

        async def forward(frame):
            await stt.process_audio_frame(frame, FrameDirection.DOWNSTREAM)
            await monitor.process_frame(frame, FrameDirection.DOWNSTREAM)

        async def packet(chunk, payload):
            result = await serializer.deserialize(json.dumps({
                "event": "media", "streamId": call.stream_id,
                "media": {"chunk": chunk, "payload": base64.b64encode(payload).decode()},
            }))
            if result:
                await forward(result)
            return result

        serializer.accepting_audio = False
        assert await packet(0, first) is None
        await serializer.start_audio(forward)
        assert await packet(1, first)
        assert await packet(1, last) is None
        assert await packet(3, middle)
        assert await packet(2, first) is None
        assert await packet(4, last)
        first_pcm = struct.pack("<hh", 988, -988) * 80
        assert forwarded == [first_pcm, first_pcm, bytes(160),
                             struct.pack("<hh", 32124, -32124) * 120]
        assert call.diagnostics["startup_audio_frames_forwarded"] == 1
        assert not call.diagnostics.get("startup_audio_frames_discarded")
        assert call.diagnostics["inbound_duplicate_or_out_of_order"] == 2
        assert call.diagnostics["inbound_missing_chunks"] == 1
        # Packet size is counted before ordering, so the 30 ms duplicate is included.
        assert call.diagnostics["inbound_non_20ms_packets"] == 3
        result = call.performance.phase_audit.public()
        assert result["admitted_pcm_bytes"] == result["forwarded_pcm_bytes"] == 1280
        assert result["forwarded_packets"] == 4
        assert result["latency"]["receive_to_stt_send_end"]["n"] == 4
        levels = call.inbound_levels.public()
        assert levels["codec_full_scale_samples"] == 240 and levels["samples"] == 640
        assert not any((call.audio, call.transcript, call.personal_trace))
        print("SANA_AUDIT_INBOUND " + json.dumps({"counts": call.diagnostics, "levels": levels, "phase_audit": result}))

    asyncio.run(check())


@pytest.mark.parametrize("missing", [None, "identity", "participation"])
def test_audit_cleared_prior_consent_notice_requires_a_fresh_checkpoint(monkeypatch, missing):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.phase = "recording"
        state.identity = "confirmed_by_caller"
        state.agreement = "agreed"
        call.recording_mode = "prior_consent"
        call.prior_consent_at = "synthetic prior authorization"
        monitor.manager.recipients = SimpleNamespace(prior_recording_consent=lambda _to: call.prior_consent_at)
        clears = []

        async def send_json(event):
            clears.append(event)

        writer = PlivoWrites(SimpleNamespace(send_json=send_json), serializer)
        await monitor.play_recording_notice()

        async def checkpoint(name):
            serializer.pending[name] = {"_disclosure": True, "_fixed_source": pipeline.CONSENT_PROMPT,
                                        "_generation": writer.generation, "_prompt_id": state.gate_prompt_id}

        async def received(name):
            await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": call.stream_id, "name": name}))

        await checkpoint("old")
        serializer.has_queued_audio = True
        clock.now = 2.0
        state.gate_interrupted_at = clock.now
        assert writer.interrupt()
        await writer.clear_task
        await received("old")
        await stt._on_message(gate_result("Yes.", .1, .1, speech_final=True))
        assert call.consent == "pending" and not call.consent_prompt_played and "sana_question" not in prompts
        clock.now += 1.5
        await monitor.check_consent_timeout(clock.now, SimpleNamespace(silence_hangup_seconds=30))
        assert prompts.count("recording_consent") == 2 and call.consent == "pending"
        await checkpoint("replacement")
        if missing == "identity":
            state.identity = "unconfirmed"
        elif missing == "participation":
            state.agreement = "pending"
        await received("replacement")
        await received("replacement")
        assert call.consent_prompt_played
        if missing:
            assert call.consent == "pending" and not call.can_retain_transcript and not call.recording_authorized_at
            assert "sana_question" not in prompts
        else:
            assert call.consent == "granted" and call.can_retain_transcript
            assert state.phase == "background"
            assert prompts.count("sana_question") == 1
        assert len(clears) == 1 and clears[0]["event"] == "clearAudio"
        assert not any((call.audio, call.transcript, call.personal_trace))

    asyncio.run(check())


def test_audit_microphone_correction_reaches_gemini_and_plays_after_clear(microphone_client, monkeypatch):
    client, app = microphone_client
    app.state.conversations.settings.sana_performance_trace_enabled = True
    utterances = iter((
        ("Yes, speaking.",), ("What is this call about?",), ("Are you there?",), ("Yes,", "I can."),
        ("Yes, you can record.",), ("Are you automated?",), ("I wrote twelve tests.",),
        ("Wait, I personally wrote seven tests, not twelve.",), ("I can explain the tests.",), ("Please stop the call.",),
        ("I can keep talking.",),
    ))
    technical = "How did those seven tests evaluate the language model in your AI assistant?"
    technical_tts = technical.replace("AI assistant", "A I assistant")
    raw = ("INTERVIEW What did you test?", "INTERVIEW Our team will be in touch about next steps. " + technical,
           "INTERVIEW I'm Arjun, a virtual recruiter calling about your application.")
    parsed = []
    guarded = []
    sent_to_tts = []
    requests = []
    calls = []
    completed_playback = []
    old_synthesis_cancelled = Event()
    closing_audio_received = Event()

    class Recognition(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if not isinstance(frame, InputAudioRawFrame) or not any(frame.audio):
                await self.push_frame(frame, direction)
                return
            segments = next(utterances)
            if segments == ("I can keep talking.",):
                closing_audio_received.set()
            await self.push_frame(VADUserStartedSpeakingFrame(start_secs=.16))
            await self.push_frame(InterimTranscriptionFrame(segments[0], "offline", "now"))
            await self.push_frame(frame, direction)
            await self.push_frame(VADUserStoppedSpeakingFrame())
            for index, text in enumerate(segments):
                final = TranscriptionFrame(text, "offline", "now", finalized=index == len(segments) - 1)
                final.interruptible = False
                await self.push_frame(final, direction)
            for _ in range(10):
                await self.push_frame(InputAudioRawFrame(bytes(1600), 8000, 1))

    async def generate(_sdk, *, model, contents, config):
        index = len(requests)
        requests.append((model, config.temperature, config.max_output_tokens, config.thinking_config.thinking_level,
                         [part.text for item in contents for part in item.parts if part.text]))

        async def chunks():
            await asyncio.sleep(.012)
            for fragment in (raw[index][:5], raw[index][5:]):
                yield GenerateContentResponse(candidates=[Candidate(content=Content(
                    role="model", parts=[Part(text=fragment)],
                ))])

        return chunks()

    async def synthesize(_transport, voice, text):
        sent_to_tts.append((voice, text))
        await asyncio.sleep(.015)
        if text == "What did you test?":
            try:
                yield struct.pack("<h", 1100) * 1600
                await asyncio.Future()
            finally:
                old_synthesis_cancelled.set()
        else:
            # Give listening during the closing a window before the final checkpoint.
            yield struct.pack("<h", 1900 if text == technical_tts else 600) * 480
            if "Goodbye" in text:
                await asyncio.sleep(.10)
                yield struct.pack("<h", 600) * 160

    feed = pipeline.InterviewReply.feed
    safe = pipeline.safe_interview_reply

    def trace_parsed(self, text):
        parsed_text = feed(self, text)
        if parsed_text:
            parsed.append(parsed_text)
        return parsed_text

    def trace_guarded(text, **options):
        safe_text = safe(text, **options)
        guarded.append(safe_text)
        return safe_text

    def services(settings, call, speech):
        calls.append(call)
        return Recognition(), pipeline.build_gemini(settings, call), pipeline.DeepgramFluxTTSService(settings, speech, call)

    monkeypatch.setattr(AsyncModels, "generate_content_stream", generate)
    monkeypatch.setattr(pipeline.FluxSpeech, "stream", synthesize)
    monkeypatch.setattr(pipeline.InterviewReply, "feed", trace_parsed)
    monkeypatch.setattr(pipeline, "safe_interview_reply", trace_guarded)
    monkeypatch.setattr(pipeline, "build_services", services)

    with client.websocket_connect(URL, headers=headers(app)) as connection:
        connection.send_text("start")
        stream = connection.receive_json()["streamId"]

        def receive_until(event):
            for _ in range(160):
                packet = connection.receive_json()
                if packet["event"] == event:
                    return packet
            raise AssertionError(f"Missing {event}")

        def send_speech():
            connection.send_bytes(b"\xd5" * 160)

        def play(label, *, heard=None, expected_technical_audio=False):
            if heard is None:
                heard = receive_until("playAudio")
            packets = [base64.b64decode(heard["media"]["payload"])]
            for _ in range(160):
                packet = connection.receive_json()
                if packet["event"] == "checkpoint":
                    name = packet["name"]
                    break
                if packet["event"] == "playAudio":
                    packets.append(base64.b64decode(packet["media"]["payload"]))
            else:
                raise AssertionError(f"Missing checkpoint for {label}")
            assert all(len(packet) == 160 for packet in packets)
            if expected_technical_audio:
                assert any(struct.unpack_from("<h", g711.ulaw_to_pcm(packet))[0] > 1600 for packet in packets)
            connection.send_json({"event": "playedStream", "streamId": stream, "name": name})
            completed_playback.append(label)

        play("identity")
        send_speech()
        play("introduction_and_availability")
        send_speech()
        play("availability_clarification")
        assert calls[0].interview.agreement == "pending" and not calls[0].transcript
        send_speech()
        play("availability_connection_recovery")
        assert calls[0].interview.agreement == "pending" and not requests
        send_speech()
        play("recording_request")
        assert calls[0].interview.agreement == "agreed" and calls[0].consent == "pending"
        assert not requests and not calls[0].transcript
        send_speech()
        play("first_technical_question")
        assert calls[0].consent == "granted"
        send_speech()
        play("automation_answer")
        assert not requests
        send_speech()
        stale_audio = receive_until("playAudio")["media"]["payload"]
        send_speech()
        assert receive_until("clearAudio")["streamId"] == stream
        connection.send_json({"event": "clearedAudio", "streamId": stream, "sequenceNumber": 1})
        replacement = receive_until("playAudio")
        assert replacement["media"]["payload"] != stale_audio
        play("generated_correction_follow_up", heard=replacement, expected_technical_audio=True)
        send_speech()
        play("recovery")
        send_speech()
        closing = receive_until("playAudio")
        send_speech()
        play("closing", heard=closing)
        assert closing_audio_received.wait(2)

    assert len(requests) == 3 and old_synthesis_cancelled.is_set()
    assert any("I personally wrote seven tests, not twelve" in part for part in requests[1][4])
    assert all(request[:4] == ("gemini-3.5-flash", .4, 512, "MINIMAL") for request in requests)
    assert any(technical_tts == text for _, text in sent_to_tts)
    assert any("Could you say that again?" == text for _, text in sent_to_tts)
    assert any("Yes, this is an automated call." == text for _, text in sent_to_tts)
    assert sum(text == "I'm here. Can you chat for 2 minutes now?" for _, text in sent_to_tts) == 1
    assert sum(event["event"] == "gate_transition" and event["gate"] == "availability"
               for event in calls[0].opening_evidence) == 1
    assert sum("I'm Arjun" in text for _, text in sent_to_tts) == 1
    assert not any("be in touch" in text for _, text in sent_to_tts)
    assert all(voice == "flux-deepak-en" for voice, _ in sent_to_tts)
    assert not any("Sana" in text for _, text in sent_to_tts)
    assert pipeline.SANA_SYSTEM_PROMPT.startswith("You are Arjun")
    assert not calls[0].audio
    result = calls[0].performance.public()
    trace = result["phase_audit"]
    assert any(row["label"] == "sana_identity" and "playback_ack" in row["marks_ms"]
               and "first_outbound_audio" in row["marks_ms"] and "first_synthesized_audio" in row["marks_ms"]
               for row in trace["application_responses"])
    assert "twelve tests" not in json.dumps(trace)
    print("SANA_AUDIT_PIPELINE " + json.dumps({
        "playback": completed_playback, "raw": raw, "parsed": parsed, "guarded": guarded,
        "tts_submissions": sent_to_tts, "gemini_requests": len(requests), "performance": result,
        "tts_codec": "synthetic linear16 to real application G.711 serializer", "telephone_calls": 0,
    }))
