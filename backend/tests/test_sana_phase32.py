"""Offline startup media and opening regressions using the existing Sana pipeline."""

import asyncio
import base64
import json
import struct
import sys
from threading import Event
from types import SimpleNamespace

import pytest
from pipecat.audio import g711
from pipecat.processors.frame_processor import FrameDirection

from app.voice import pipeline
from tests.test_interviews import acknowledge_gate, gate_result, setup_gate_replay
from tests.test_sana_microphone import URL, headers, microphone_client  # noqa: F401


async def media(call, serializer, chunk, raw, *, stream=None):
    return await serializer.deserialize(json.dumps({
        "event": "media", "streamId": stream or call.stream_id,
        "media": {"chunk": chunk, "payload": base64.b64encode(raw).decode()},
    }))


async def wire_stt(serializer, stt, monitor, forwarded):
    await serializer.setup(SimpleNamespace(audio_in_sample_rate=8000))

    async def send(audio):
        forwarded.append(audio)

    async def forward(frame):
        await stt.process_audio_frame(frame, FrameDirection.DOWNSTREAM)
        await monitor.process_frame(frame, FrameDirection.DOWNSTREAM)

    stt._connection = SimpleNamespace(send_media=send)
    stt._sample_rate = 8000
    return forward


@pytest.mark.parametrize("delay_ms", [0, 250, 500, 1000, 2000])
def test_sana_startup_preserves_exact_pcm_and_capture_prompt(monkeypatch, delay_ms):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        monkeypatch.setattr(pipeline.time, "perf_counter_ns", lambda: round(clock.now * 1e9))
        call.performance.phase_audit = pipeline.VoicePhaseAudit(call.performance.epoch)
        serializer.accepting_audio = False
        forwarded = []
        forward = await wire_stt(serializer, stt, monitor, forwarded)
        whole, rest = divmod(delay_ms, 20)
        sizes = [160] * whole + ([8 * rest] if rest else [])
        payloads = [bytes([0x90 + index % 37, 0x12 + index % 37]) * (size // 2)
                    for index, size in enumerate(sizes)]
        for index, raw in enumerate(payloads):
            clock.now = 1 + index * .02
            assert await media(call, serializer, index, raw) is None
        assert not forwarded
        clock.now = 1 + delay_ms / 1000
        await monitor.play_welcome()
        await serializer.start_audio(forward)
        expected = list(map(g711.ulaw_to_pcm, payloads))
        assert forwarded == expected
        assert not serializer.startup_audio and serializer.startup_pcm_bytes == 0
        assert serializer.accepting_audio
        await serializer.start_audio(forward)
        assert forwarded == expected
        assert [(span.start_sample, span.end_sample, span.received_at) for span in stt._gate_audio] == [
            (index * 160, index * 160 + size, 1 + index * .02) for index, size in enumerate(sizes)
        ]

        await acknowledge_gate(call, serializer, "sana_identity", clock, 4)
        if delay_ms:
            end = delay_ms / 1000
            assert stt.gate_position(0, end)["sana_gate_discard"] in {"previous_gate", "before_prompt"}
            await stt._on_message(gate_result("Yes, speaking.", 0, end, speech_final=True))
            assert call.interview.phase == "identity"
        clock.now = 4.20
        live = bytes([0xA0, 0x20]) * 80
        frame = await media(call, serializer, len(sizes), live)
        assert frame is not None
        await forward(frame)
        start = delay_ms / 1000
        assert stt.gate_position(start, start + .02) == {
            "sana_gate_prompt": call.interview.gate_prompt_id, "sana_audio_received_at": 4.20,
        }
        await stt._on_message(gate_result("Yes, speaking.", start, .02, speech_final=True))
        assert forwarded == [*expected, g711.ulaw_to_pcm(live)]
        assert call.interview.phase == "identity"
        for index in range(75):
            clock.now += .02
            silence_frame = await media(call, serializer, len(sizes) + 1 + index, b"\xff" * 160)
            assert silence_frame is not None
            await forward(silence_frame)
        await monitor.check_interview_gate(clock.now)
        assert call.interview.phase == "availability" and prompts.count("sana_permission") == 1
        assert not any((call.audio, call.transcript, call.personal_trace))
        counts = call.diagnostics
        assert counts.get("startup_audio_frames_received", 0) == len(sizes)
        assert not counts.get("startup_audio_frames_discarded")
        assert counts.get("startup_audio_frames_forwarded", 0) == len(sizes)
        assert counts.get("startup_audio_pcm_bytes_forwarded", 0) == delay_ms * 16
        assert counts.get("startup_audio_forward_delay_ms_max", 0) == delay_ms
        print("SANA32_STARTUP " + json.dumps({"delay_ms": delay_ms, "counts": counts,
              "receive_to_stt_send_end": call.performance.phase_audit.public()["latency"]["receive_to_stt_send_end"]}))

    asyncio.run(check())


@pytest.mark.parametrize("cancel", [False, True])
def test_sana_startup_handoff_preserves_fifo_and_clears_on_stop(monkeypatch, cancel):
    async def check():
        call, monitor, serializer, stt, _clock, _ = setup_gate_replay(monkeypatch)
        serializer.accepting_audio = False
        forwarded = []
        forward = await wire_stt(serializer, stt, monitor, forwarded)
        first, second, third = bytes([0xCE]) * 80, bytes([0xAA]) * 160, bytes([0xBE]) * 240
        assert await media(call, serializer, 1, first) is None
        assert await media(call, serializer, 2, third, stream="earlier-session") is None
        assert await media(call, serializer, 3, second) is None
        assert await media(call, serializer, 3, third) is None
        blocked, resume = asyncio.Event(), asyncio.Event()

        async def blocked_push(frame):
            await forward(frame)
            blocked.set()
            await resume.wait()

        drain = asyncio.create_task(serializer.start_audio(blocked_push))
        await asyncio.wait_for(blocked.wait(), 1)
        assert not serializer.accepting_audio
        assert await media(call, serializer, 4, third) is None
        if cancel:
            await serializer.deserialize(json.dumps({"event": "stop", "streamId": call.stream_id}))
        resume.set()
        await asyncio.wait_for(drain, 1)
        assert forwarded == list(map(g711.ulaw_to_pcm, [first] if cancel else [first, second, third]))
        assert serializer.accepting_audio is not cancel
        assert not serializer.startup_audio and serializer.startup_pcm_bytes == 0
        assert call.diagnostics["inbound_duplicate_or_out_of_order"] == 1
        assert call.diagnostics["inbound_missing_chunks"] == 1
        assert call.diagnostics.get("startup_audio_shutdown_frames", 0) == (2 if cancel else 0)

    asyncio.run(check())


@pytest.mark.parametrize(("size", "capacity"), [(160, 125), (1, 512)])
def test_sana_startup_bounds_duration_and_frame_count(monkeypatch, size, capacity):
    async def check():
        call, monitor, serializer, stt, _clock, _ = setup_gate_replay(monkeypatch)
        serializer.accepting_audio = False
        forwarded = []
        forward = await wire_stt(serializer, stt, monitor, forwarded)
        payloads = [bytes([index % 255]) * size for index in range(capacity + 2)]
        for index, raw in enumerate(payloads):
            assert await media(call, serializer, index, raw) is None
        assert len(serializer.startup_audio) == capacity
        assert serializer.startup_pcm_bytes == size * capacity * 2 <= 40_000
        assert call.diagnostics["startup_audio_overflow_frames"] == 2
        # Measure directly owned objects separately from the exact audio payload count.
        owned_bytes = sys.getsizeof(serializer.startup_audio) + sum(
            sys.getsizeof(frame) + sys.getsizeof(vars(frame)) + sys.getsizeof(frame.metadata)
            + sys.getsizeof(frame.audio) for frame in serializer.startup_audio
        )
        print("SANA32_MEMORY " + json.dumps({"packet_bytes": size, "frames": capacity,
              "pcm_bytes": serializer.startup_pcm_bytes, "directly_owned_bytes": owned_bytes}))
        await serializer.start_audio(forward)
        assert forwarded == list(map(g711.ulaw_to_pcm, payloads[:capacity]))
        assert serializer.startup_pcm_bytes == 0

    asyncio.run(check())


OPENINGS = [
    ("identity", "Yes, speaking."),
    ("identity", "Yes, this is Kishore."),
    ("identity", "Yes, you are speaking with Kishore."),
    ("availability", "Yes, I am available."),
    ("availability", "Yes, I would like to continue the call."),
    ("availability", "Yes, I can chat now."),
    ("availability", "Yes, now is a good time."),
    ("availability", "I'm free to chat."),
    ("availability", "I'm available to chat now."),
    ("availability", "Yes, I have ten minutes to chat."),
    ("availability", "Sure, we can continue."),
    ("availability", "Please go ahead."),
    ("availability", "Yes, I can talk now."),
    ("availability", "No problem, tell me."),
]


@pytest.mark.parametrize(("phase", "phrase"), OPENINGS)
@pytest.mark.parametrize("variant", ["complete", "split", "delayed", "short-pause", "long-pause", "playback",
                                     "clarification-overlap", "early", "late"])
def test_sana_opening_replies_across_segment_timing(monkeypatch, phase, phrase, variant):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.application = state.application.model_copy(update={"candidate_name": "Kishore"})
        state.phase = phase
        forward = await wire_stt(serializer, stt, monitor, [])
        source = "sana_identity" if phase == "identity" else "sana_permission"
        await monitor.play_interview_gate()
        chunk = 0
        position = 0.

        async def speech(text, at, *, final=True):
            nonlocal chunk, position
            clock.now = at
            frame = await media(call, serializer, chunk, bytes([0xA0]) * 320)
            assert frame is not None
            await forward(frame)
            start = position
            chunk += 1
            position = round(position + .04, 3)
            if variant == "delayed":
                await silence(55)
                assert state.phase == phase
            await stt._on_message(gate_result(text, start, .04, speech_final=final))

        async def silence(packets):
            nonlocal chunk, position
            for _ in range(packets):
                clock.now += .02
                frame = await media(call, serializer, chunk, b"\xff" * 160)
                assert frame is not None
                await forward(frame)
                chunk += 1
                position = round(position + .02, 3)
            await monitor.check_interview_gate(clock.now)

        if variant in {"early", "playback"}:
            serializer.has_queued_audio = variant == "playback"
            await speech(phrase, 1.2)
            assert state.phase == phase and len(prompts) == 1
            serializer.has_queued_audio = False
        await acknowledge_gate(call, serializer, source, clock, 2)
        if variant == "clarification-overlap":
            await speech("Uh, maybe?", 2.1)
            assert state.phase == phase and not state.gate_clarified
            await silence(75)
            assert state.gate_clarified and state.phase == phase
            serializer.has_queued_audio = True
        if variant in {"split", "short-pause", "long-pause"}:
            first, tail = phrase.split(" ", 1)
            await speech(first, 2.1, final=False)
            await silence({"split": 3, "short-pause": 13, "long-pause": 40}[variant])
            assert state.phase == phase
            await speech(tail, clock.now + .04)
        else:
            await speech(phrase, max(clock.now + .04, 6.5 if variant == "late" else 2.5))
        assert state.phase == phase
        await silence(75)
        next_prompt = "sana_permission" if phase == "identity" else "recording_consent"
        assert state.phase == ("availability" if phase == "identity" else "recording")
        assert prompts[-1] == next_prompt and prompts.count(next_prompt) == 1
        assert call.disconnect_reason is None and call.consent == "pending"
        assert not any((call.audio, call.transcript, call.personal_trace))

    asyncio.run(check())


@pytest.mark.parametrize(("phase", "reply"), [
    ("availability", "Okay."), ("availability", "Okay, thank you."),
    ("availability", "No, thank you."), ("availability", "I am not available."),
    ("availability", "Yes, if you call back later."), ("availability", "Maybe?"),
    ("availability", "Yes, I can chat now if this is brief."),
    ("availability", "Yes, I have five minutes to chat."), ("availability", "I can't chat now."),
    ("identity", "Yes, this is Arjun."), ("identity", "No, you're speaking with someone else."),
])
def test_sana_opening_does_not_advance_without_agreement(monkeypatch, phase, reply):
    async def check():
        call, monitor, serializer, stt, clock, prompts = setup_gate_replay(monkeypatch)
        state = call.interview
        state.application = state.application.model_copy(update={"candidate_name": "Kishore"})
        state.phase = phase
        await monitor.play_interview_gate()
        await acknowledge_gate(call, serializer, prompts[-1], clock, 2)
        await stt._on_message(gate_result(reply, 2.2, .3, speech_final=True))
        assert state.phase in {phase, "closing"}
        assert state.agreement != "agreed" and state.identity != "confirmed_by_caller"
        assert call.consent == "pending" and not call.transcript
        if reply.startswith("Okay"):
            assert state.gate_clarified and prompts == ["sana_permission", "sana_permission"]

    asyncio.run(check())


@pytest.mark.parametrize("outcome", ["ready", "failed", "disconnected"])
def test_sana_entire_pipeline_handles_slow_startup(microphone_client, monkeypatch, outcome):
    client, app = microphone_client
    calls, received, forwarded = [], [], []
    queued = Event()

    async def send(audio):
        forwarded.append(audio)

    async def connect(stt):
        # Let the real transport receive both packets while the STT StartFrame is waiting.
        assert await asyncio.to_thread(queued.wait, 3)
        if outcome == "ready":
            stt._connection = SimpleNamespace(send_media=send)

    async def disconnect(stt):
        stt._connection = None

    async def synthesize(_transport, _voice, _text):
        yield struct.pack("<h", 750) * 480

    original = pipeline.TrackedPlivoSerializer.deserialize

    async def capture(serializer, value):
        result = await original(serializer, value)
        if json.loads(value).get("event") == "media":
            received.append(result)
            if len(received) == 2 and outcome != "disconnected":
                queued.set()
        return result

    close_audio = pipeline.TrackedPlivoSerializer.close_audio

    def capture_close(serializer):
        close_audio(serializer)
        if outcome == "disconnected":
            queued.set()

    async def actual_pipeline(ws, manager, call):
        calls.append(call)
        await pipeline.run_pipeline(ws, manager, call)

    monkeypatch.setattr(pipeline.ConversationDeepgramSTT, "_connect", connect)
    monkeypatch.setattr(pipeline.ConversationDeepgramSTT, "_disconnect", disconnect)
    monkeypatch.setattr(pipeline.FluxSpeech, "stream", synthesize)
    monkeypatch.setattr(pipeline.TrackedPlivoSerializer, "deserialize", capture)
    monkeypatch.setattr(pipeline.TrackedPlivoSerializer, "close_audio", capture_close)
    app.state.conversation_pipeline = actual_pipeline
    first, last = b"\x95" * 160, b"\xc4" * 160

    with client.websocket_connect(URL, headers=headers(app)) as ws:
        ws.send_text("start")
        ready = ws.receive_json()
        assert ready["event"] == "ready"
        ws.send_bytes(first)
        ws.send_bytes(last)
        if outcome == "ready":
            played = False
            for _ in range(100):
                event = ws.receive_json()
                played |= event["event"] == "playAudio"
                if event["event"] == "checkpoint":
                    assert played
                    ws.send_json({"event": "playedStream", "streamId": ready["streamId"], "name": event["name"]})
                    break
            else:
                pytest.fail("Missing identity playback checkpoint")
        elif outcome == "failed":
            for _ in range(100):
                if ws.receive_json().get("finished"):
                    break
            else:
                pytest.fail("Missing startup failure completion")

    assert received == [None, None] and not calls[0].audio and not calls[0].transcript
    counts = calls[0].diagnostics
    assert counts["startup_audio_frames_buffered"] == 2
    if outcome == "ready":
        assert forwarded == [g711.ulaw_to_pcm(first), g711.ulaw_to_pcm(last)]
        assert counts["startup_audio_frames_forwarded"] == 2
    else:
        assert not forwarded and counts["startup_audio_shutdown_frames"] == 2
        if outcome == "failed":
            assert calls[0].disconnect_reason == "voice_startup_failed"
