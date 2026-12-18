"""Verify only the microphone-to-Deepgram diagnostic, with the SDK socket mocked."""

import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256

import pytest
from deepgram.listen.v1.client import AsyncV1Client
from deepgram.listen.v1.types import ListenV1Results
from pipecat.audio import g711
from starlette.websockets import WebSocketDisconnect

from app.voice import pipeline
from tests.test_sana_microphone import URL, headers, microphone_client  # noqa: F401


def provider_result(text, *, start, final):
    alternative = {"transcript": text, "words": [{"word": text.rstrip("!?"), "start": start,
                                                 "end": start + .013, "confidence": .73}]}
    return ListenV1Results.model_construct(channel={"alternatives": [alternative]},
                                          start=start, duration=.020, is_final=final, speech_final=final)


@pytest.fixture
def sdk(monkeypatch):
    opened = []
    sent = []

    class Socket:
        def __init__(self):
            self.incoming = asyncio.Queue()
            self.packet_count = 0

        async def send_media(self, audio):
            sent.append(audio)
            self.packet_count += 1
            if self.packet_count == 1:
                await self.incoming.put(provider_result("raw INT?", start=0, final=False))

        async def send_close_stream(self):
            await self.incoming.put(provider_result("rAw!?", start=0, final=True))
            await self.incoming.put(provider_result("Second?!", start=.040, final=True))
            await self.incoming.put(None)

        async def __aiter__(self):
            while (item := await self.incoming.get()) is not None:
                yield item

    @asynccontextmanager
    async def connect(_client, **kwargs):
        opened.append(kwargs)
        yield Socket()

    def forbidden(*_args, **_kwargs):
        pytest.fail("Speech diagnostics invoked an interview, Gemini, or TTS")

    monkeypatch.setattr(AsyncV1Client, "connect", connect)
    monkeypatch.setattr(pipeline, "run_pipeline", forbidden)
    monkeypatch.setattr(pipeline, "build_gemini", forbidden)
    monkeypatch.setattr(pipeline.FluxSpeech, "stream", forbidden)
    return opened, sent


def start(ws):
    ws.send_text("speech-baseline")
    assert ws.receive_json() == {"event": "quote", "estimated_usd": "0.03", "max_takes": 10,
                                 "max_seconds": 120, "max_total_seconds": 150, "model": "nova-3"}


def test_approved_speech_baseline_uses_only_stt_and_returns_exact_sdk_bytes(microphone_client, sdk):
    client, app = microphone_client
    app.state.conversations.settings.gemini_api_key = None
    configured = app.state.conversations.settings
    opened, sent = sdk
    clip = bytes([0x95, 0x15]) * 80 + b"\xff" * 160 + bytes([0xCA, 0x4A]) * 28
    expected = g711.ulaw_to_pcm(clip)
    with client.websocket_connect(URL, headers=headers(app)) as ws:
        start(ws)
        assert not opened
        ws.send_text("approve-deepgram-0.03")
        assert ws.receive_json() == {"event": "approved"}
        assert not opened
        ws.send_bytes(clip)
        raw = [ws.receive_json() for _ in range(3)]
        assert [item["text"] for item in raw] == ["raw INT?", "rAw!?", "Second?!"]
        assert [item["is_final"] for item in raw] == [False, True, True]
        assert raw[-1]["words"][0] == {"word": "Second", "confidence": .73, "start_ms": 40., "end_ms": 53.}
        assert ws.receive_bytes() == expected
        summary = ws.receive_json()
        assert summary["event"] == "complete"
        assert summary["received_packets"] == summary["forwarded_packets"] == 3 and not summary["dropped_packets"]
        assert summary["duration_ms"] == 47 and summary["sample_rate"] == 8000
        assert summary["pcm_matches"]
        assert summary["expected_pcm_sha256"] == summary["sdk_pcm_sha256"] == sha256(expected).hexdigest()
        assert summary["first_interim_ms"] >= 0 and summary["last_final_ms"] is not None
        assert summary["takes_remaining"] == 9
        assert summary["audio_samples_remaining"] == 150 * 8000 - len(clip)
    assert list(map(len, sent)) == [320, 320, 112]
    assert b"".join(sent) == expected
    assert len(opened) == 1
    assert opened[0]["encoding"] == "linear16" and opened[0]["sample_rate"] == "8000"
    assert opened[0]["language"] == "en-IN" and opened[0]["model"] == configured.deepgram_model
    assert opened[0]["endpointing"] == str(configured.stt_endpointing_ms)
    assert opened[0]["smart_format"] == "true" and opened[0]["interim_results"] == "true"
    assert "keyterm" not in opened[0] and not app.state.conversations.active


@pytest.mark.parametrize("fault", ["approval", "audio_limit"])
def test_speech_baseline_requires_exact_approval_and_bounded_clip(microphone_client, sdk, fault):
    client, app = microphone_client
    opened, sent = sdk
    with client.websocket_connect(URL, headers=headers(app)) as ws:
        start(ws)
        if fault == "approval":
            ws.send_text("approve-deepgram-0.02")
        else:
            ws.send_text("approve-deepgram-0.03")
            assert ws.receive_json() == {"event": "approved"}
            ws.send_bytes(bytes(120 * 8000 + 1))
        with pytest.raises(WebSocketDisconnect) as disconnected:
            ws.receive_json()
        assert disconnected.value.code == 1008
    assert not opened and not sent


def test_speech_baseline_limits_one_approval_to_ten_takes(microphone_client, sdk):
    client, app = microphone_client
    opened, _ = sdk
    with client.websocket_connect(URL, headers=headers(app)) as ws:
        start(ws)
        ws.send_text("approve-deepgram-0.03")
        assert ws.receive_json() == {"event": "approved"}
        for remaining in reversed(range(10)):
            ws.send_bytes(bytes([0x95]) * 80)
            assert all(ws.receive_json()["event"] == "result" for _ in range(3))
            assert len(ws.receive_bytes()) == 160
            assert ws.receive_json()["takes_remaining"] == remaining
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert len(opened) == 10


def test_speech_baseline_reports_packets_remaining_after_sdk_failure(microphone_client, sdk, monkeypatch):
    client, app = microphone_client
    _, sent = sdk
    open_mock = AsyncV1Client.connect

    @asynccontextmanager
    async def fail_after_first(client, **kwargs):
        async with open_mock(client, **kwargs) as socket:
            send = socket.send_media

            async def send_media(data):
                if sent:
                    raise OSError("mocked connection loss")
                await send(data)

            socket.send_media = send_media
            yield socket

    monkeypatch.setattr(AsyncV1Client, "connect", fail_after_first)
    packet = bytes([0x90]) * 160
    with client.websocket_connect(URL, headers=headers(app)) as ws:
        start(ws)
        ws.send_text("approve-deepgram-0.03")
        assert ws.receive_json() == {"event": "approved"}
        ws.send_bytes(packet * 3)
        assert ws.receive_json()["event"] == "result"
        assert ws.receive_bytes() == g711.ulaw_to_pcm(packet)
        summary = ws.receive_json()
        assert summary["failure"] and not summary["pcm_matches"]
        assert (summary["received_packets"], summary["forwarded_packets"], summary["dropped_packets"]) == (3, 1, 2)
        assert summary["takes_remaining"] == 9
