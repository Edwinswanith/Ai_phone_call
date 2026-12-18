import asyncio
import json
from types import SimpleNamespace

import pytest

from app.api.sana_microphone import parse_web_call
from app.voice import bridge_stt
from app.voice.bridge_stt import BridgeConnection, BridgeSTT, build_bridge_stt
from app.voice.web_call_options import catalog, defaults, resolve
from tests.conftest import make_settings

APPLICATION = {"candidate_name": "Anika Rao", "role": "Full Stack Developer", "target_duration_seconds": 120,
               "job_description": "Build APIs.", "resume_text": "Anika Rao. Python developer."}
LOUD = (b"\x00\x20" * 160)
QUIET = bytes(320)
KEYS = {"deepgram_api_key": "test-deepgram", "gemini_api_key": "test-gemini"}


def test_catalog_marks_options_without_an_api_key_unavailable():
    listed = catalog(make_settings(**KEYS, elevenlabs_api_key=None))
    by_id = {row["id"]: row for row in listed["stt"]}
    assert by_id["deepgram"]["available"] is True
    assert by_id["elevenlabs:scribe_v2_realtime"]["available"] is False
    assert listed["defaults"]["stt"] == "deepgram"
    assert any(row["id"] == listed["defaults"]["voice"] for row in listed["voice"])


def test_resolve_keeps_defaults_and_applies_listed_choices():
    settings = make_settings(**KEYS, elevenlabs_api_key="test-key")
    assert resolve(settings, None) == defaults(settings)
    chosen = resolve(settings, {"stt": "elevenlabs:scribe_v2_realtime", "voice": "flux-naveen-en"})
    assert chosen == defaults(settings) | {"stt": "elevenlabs:scribe_v2_realtime", "voice": "flux-naveen-en"}


@pytest.mark.parametrize(("requested", "expected"), [
    ("deepgram", "not valid"),
    ({"stt": 5}, "not valid"),
    ({"stt": "whisper"}, "listed speech-to-text"),
    ({"llm_model": "gpt-9"}, "listed language model"),
    ({"voice": "../../etc"}, "listed voice"),
    ({"stt": "elevenlabs:scribe_v2_realtime"}, "ElevenLabs API key"),
])
def test_resolve_rejects_unlisted_or_unavailable_choices(requested, expected):
    with pytest.raises(ValueError, match=expected):
        resolve(make_settings(**KEYS, elevenlabs_api_key=None), requested)


def test_web_call_start_carries_the_chosen_options():
    settings = make_settings(**KEYS)
    call = parse_web_call(settings, json.dumps({"mode": "web_call", "application": APPLICATION,
                                                "engine": {"voice": "flux-meena-en", "llm_model": "gemini-3.5-flash"}}))
    assert call.voice_options == defaults(settings) | {"voice": "flux-meena-en", "llm_model": "gemini-3.5-flash"}
    with pytest.raises(ValueError):
        parse_web_call(settings, json.dumps({"mode": "web_call", "application": APPLICATION, "engine": {"stt": "x"}}))


def test_build_bridge_refuses_a_choice_without_its_key():
    with pytest.raises(ValueError):
        build_bridge_stt(make_settings(elevenlabs_api_key=None), SimpleNamespace(interview=None),
                         "elevenlabs:scribe_v2_realtime")


class FakeTranscriber:
    name = "Fake"

    def __init__(self, fail: bool = False):
        self.fail, self.sent, self.commits, self.flushed, self.closed = fail, 0, 0, 0, False

    async def open(self, on_text, on_failure):
        if self.fail:
            raise ConnectionError("down")
        self.on_text = on_text

    async def send(self, pcm):
        self.sent += 1

    async def commit(self):
        self.commits += 1

    def flush(self):
        self.flushed += 1

    async def close(self):
        self.closed = True


class FakeCall:
    def __init__(self):
        self.counts, self.ended, self.error_component = [], None, None

    def count(self, name):
        self.counts.append(name)

    def end(self, reason, detail=None):
        self.ended = (reason, detail)


def bridge(transcriber: FakeTranscriber) -> tuple[BridgeSTT, FakeCall, list]:
    """Build the bridge without Deepgram's constructor: only the bridge's own behaviour is under test."""
    service, call, results = BridgeSTT.__new__(BridgeSTT), FakeCall(), []
    service._call, service._transcriber, service._bridge, service._connection = call, transcriber, None, None
    service._segment_start, service._last_end, service._idle_final = None, 0.0, None
    service._pending_text, service._last_final = "", ("", -bridge_stt.DUPLICATE_FINAL_SECONDS)

    async def collect(result):
        results.append(result)

    service._on_message = collect
    return service, call, results


def test_bridge_times_words_against_the_audio_that_was_sent():
    async def scenario():
        transcriber = FakeTranscriber()
        service, _, results = bridge(transcriber)
        await service._connect()
        connection = service._connection
        for packet in [QUIET] * 50 + [LOUD] * 25:
            await connection.send_media(packet)
        await transcriber.on_text("Yes Anika", False)
        for packet in [LOUD] * 25:
            await connection.send_media(packet)
        await transcriber.on_text("Yes, Anika here.", True)
        await transcriber.on_text("Yes, Anika here.", True)
        await connection.send_finalize(None)
        await service._disconnect()
        return transcriber, results

    transcriber, results = asyncio.run(scenario())
    assert [result.is_final for result in results] == [False, True]
    final = results[1]
    words = final.channel.alternatives[0].words
    assert [word.punctuated_word for word in words] == ["Yes,", "Anika", "here."]
    assert final.start == pytest.approx(1.0, abs=.05)
    assert words[-1].end == pytest.approx(2.0, abs=.05)
    assert all(first.end <= second.start + 1e-6 for first, second in zip(words, words[1:]))
    assert transcriber.sent == 100 and transcriber.commits == 1 and transcriber.closed


def test_bridge_ignores_short_noise_when_dating_the_start_of_speech():
    async def scenario():
        connection = BridgeConnection(FakeTranscriber())
        for packet in [LOUD, QUIET, LOUD, LOUD, QUIET]:
            await connection.send_media(packet)
        return connection

    assert asyncio.run(scenario()).voice_started_at is None


def test_bridge_finishes_text_that_stops_changing(monkeypatch):
    monkeypatch.setattr(bridge_stt, "IDLE_FINAL_SECONDS", .05)

    async def scenario():
        transcriber = FakeTranscriber()
        service, _, results = bridge(transcriber)
        await service._connect()
        for packet in [LOUD] * 10 + [QUIET] * 10:
            await service._connection.send_media(packet)
        await transcriber.on_text("Yes speaking", False)
        await asyncio.sleep(.15)
        return transcriber, results

    transcriber, results = asyncio.run(scenario())
    assert [result.is_final for result in results] == [False, True]
    assert transcriber.flushed == 1


def test_bridge_ends_the_call_when_the_provider_cannot_connect():
    async def scenario():
        service, call, _ = bridge(FakeTranscriber(fail=True))
        await service._connect()
        return service, call

    service, call = asyncio.run(scenario())
    assert service._connection is None
    assert call.ended[0] == "stt_provider_failure" and "Fake" in call.ended[1]
    assert call.error_component == "Speech to text"


def test_pipeline_builds_the_bridge_for_a_non_default_choice():
    from app.api.sana_microphone import web_call
    from app.voice.pipeline import build_stt

    settings = make_settings(**KEYS, elevenlabs_api_key="test-key")
    call = web_call(settings, APPLICATION, {"stt": "elevenlabs:scribe_v2_realtime"})
    assert isinstance(build_stt(settings, call), BridgeSTT)
    assert call.recognition["provider"] == "elevenlabs:scribe_v2_realtime"
    assert not isinstance(build_stt(settings, web_call(settings, APPLICATION)), BridgeSTT)
