import asyncio
import base64
import json
import struct
import subprocess
import time
from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace

import pytest
from google.genai import types
from pipecat.audio.g711 import pcm_to_ulaw

from app.config import Settings
from benchmarks.voice_baseline.simulator.fixtures import RATE, load, verify, write_wav
from benchmarks.voice_baseline.simulator.planning import Budget
from benchmarks.voice_lab import engines
from benchmarks.voice_lab import corpus, lab
from benchmarks.voice_lab.corpus import FIXTURES, NOTICES
from benchmarks.voice_lab.engines import LiveSession
from benchmarks.voice_lab.lab import approve, make_plan, read_catalog, select_cases
from benchmarks.voice_lab.reports import summarize
from benchmarks.voice_lab.simulator import LabPeer, schedule, wait_progress


def settings():
    return Settings(_env_file=None, gemini_model="gemini-3.5-flash", gemini_api_key="test-model-key",
                    deepgram_api_key="test-speech-key", recording_enabled=True)


def test_catalog_and_paired_quote():
    cases = read_catalog()
    manifest = verify(cases + NOTICES, FIXTURES)
    assert len(cases) == 50
    assert len(manifest["entries"]) == sum(len(case["turns"]) for case in cases + NOTICES)
    assert len(select_cases("standard", "all", ())) == 20
    assert len(select_cases("full", "all", ())) == 50
    quote = make_plan(settings())
    assert len(quote["cases"]) == 10
    assert [row["id"] for row in quote["cases"] if row["engine"] == "cascade"] == [
        row["id"] for row in quote["cases"] if row["engine"] == "native"
    ]
    assert approve(quote, quote["id"], quote["estimated_upper_cost_usd"]) > 0
    with pytest.raises(ValueError, match="positive"):
        approve(quote, quote["id"], "NaN")
    with pytest.raises(ValueError, match="changed"):
        approve(quote, make_plan(settings(), network="jitter")["id"], "999")
    with pytest.raises(ValueError, match="covering"):
        approve(quote, quote["id"], "0.01")


def test_native_excludes_unobservable_stages():
    quote = make_plan(settings(), stage="full")
    assert len(quote["excluded_native_component_triggers"]) == 2
    excluded = set(quote["excluded_native_component_triggers"])
    assert excluded == {"thinking-interrupt", "synthesis-interrupt"}
    assert all(row["id"] not in excluded for row in quote["cases"] if row["engine"] == "native")


def test_progress_extends_idle_deadline_without_extending_hard_stop():
    async def check():
        marker = []

        async def keep_progress():
            for _ in range(10):
                await asyncio.sleep(.02)
                marker.append(1)

        job = asyncio.create_task(keep_progress())
        start = time.monotonic()
        assert await wait_progress(lambda: len(marker) >= 3, lambda: len(marker), asyncio.Event(), start + .2, .05)
        assert await wait_progress(lambda: False, lambda: len(marker), asyncio.Event(), start + .14, .05) is None
        assert time.monotonic() - start < .21
        await job
    asyncio.run(check())


def test_schedule_holds_consent_and_drains_every_frame_before_next_turn(tmp_path, monkeypatch):
    import benchmarks.voice_lab.simulator as simulator

    monkeypatch.setattr(simulator, "OPENING_GUARD_SECONDS", .01)
    case = {"id": "local", "turns": [{"text": "first"}, {"text": "second"}]}
    entries = {}
    for number in (1, 2):
        name = f"local-{number:02}"
        write_wav(tmp_path / (name + ".wav"), struct.pack("<h", 1000) * 487)
        entries[name] = {"file": name + ".wav", "speech_start_sample": 0, "speech_end_sample": 487, "samples": 487}

    async def check():
        exchange = LiveSession({"language": "en"}, "normal", 1, {"max_seconds": 8, "request_limit": 4})
        peer = exchange.peer
        peer.opened.set()

        async def consume():
            for expected in (4, 8):
                while peer.delivered < expected:
                    await asyncio.sleep(.005)
                turn = exchange.performance.begin()
                turn.finish("completed")

        peer.checkpoints.add("opening")
        tasks = [asyncio.create_task(peer.caller()), asyncio.create_task(consume())]
        job = asyncio.create_task(schedule(case, peer, exchange, tmp_path, {"entries": entries}, 8))
        await asyncio.sleep(.05)
        assert peer.delivered == 0
        exchange.consent_prompt_played = True
        exchange.consent = "granted"
        try:
            assert await job == "completed"
            assert [(e["planned_frames"], e["sent_frames"]) for e in peer.events if e["event"] == "fixture_delivery"] == [(4, 4), (4, 4)]
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    asyncio.run(check())


def test_native_mock_session_runs_two_turns_and_saves_both_tracks(tmp_path, monkeypatch):
    class NativeProvider:
        def __init__(self):
            self.messages = asyncio.Queue()
            self.was_speaking = False
            self.utterances = 0
            self.mime_types = set()

        async def send_realtime_input(self, audio):
            self.mime_types.add(audio.mime_type)
            if any(audio.data):
                self.was_speaking = True
            elif self.was_speaking:
                self.was_speaking = False
                self.utterances += 1
                answer = f"Synthetic answer {self.utterances}."
                await self.messages.put(types.LiveServerMessage(server_content=types.LiveServerContent(
                    input_transcription=types.Transcription(text="Synthetic customer."),
                    output_transcription=types.Transcription(text=answer),
                    model_turn=types.Content(parts=[types.Part(inline_data=types.Blob(
                        data=struct.pack("<h", 2800) * 7200, mime_type="audio/pcm;rate=24000"))]),
                    turn_complete=True), usage_metadata=types.UsageMetadata(prompt_token_count=20, response_token_count=10)))

        async def receive(self):
            yield await self.messages.get()

    provider = NativeProvider()

    @asynccontextmanager
    async def connect(model, config):
        assert model == "gemini-3.8-live"
        assert config.response_modalities == ["AUDIO"] and config.output_audio_transcription is not None
        assert "Synthetic answer" not in config.system_instruction
        yield provider

    async def close():
        pass

    monkeypatch.setattr(engines.genai, "Client", lambda **kwargs: SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=connect), aclose=close)))
    case = {"id": "native", "language": "en", "turns": [{"text": "first"}, {"text": "second"}]}
    entries = {}
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    for name in ("notice-en-01", "native-01", "native-02"):
        write_wav(fixtures / (name + ".wav"), struct.pack("<h", 2600) * 3200)
        entries[name] = {"file": name + ".wav", "speech_start_sample": 0, "speech_end_sample": 3200, "samples": 3200}
    monkeypatch.setattr(engines, "fixture_directory", lambda _name: fixtures)
    cap = {"reservation": "0.30", "network": "normal", "max_seconds": 10, "request_limit": 4, "fixture": "synthetic-v1"}
    row, peer, save = asyncio.run(engines.GeminiLive().run(
        settings(), case, cap, tmp_path, {"entries": entries}, Budget(Decimal("1")), 3
    ))
    assert row["outcome"] == "completed", row
    assert row["customer_transcripts"] == ["Synthetic customer.", "Synthetic customer."]
    assert row["confirmed_assistant"] == ["Synthetic answer 1.", "Synthetic answer 2."]
    assert row["usage"]["input_tokens"] == 40 and peer.stale_after_clear == 0
    assert provider.mime_types == {"audio/pcm;rate=16000"}
    artifacts = save(tmp_path / "evidence", tmp_path / "transcript.json")
    assert load(tmp_path / "transcript.json")["generated_assistant"] == row["confirmed_assistant"]
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", artifacts["stereo"], "-f", "s16le", "-"])
    frames = list(struct.iter_unpack("<hh", data))
    assert any(abs(customer) > 1500 for customer, _ in frames)
    assert any(abs(assistant) > 1500 for _, assistant in frames)


def test_native_discards_preconsent_and_clears_interrupted_generation(tmp_path):
    async def check():
        state = LiveSession({"language": "en"}, "buffered", 1, {"max_seconds": 10, "request_limit": 4})
        assert state.save(settings(), tmp_path, tmp_path / "transcript.json") == {}
        state.performance.begin()
        interrupted = state.performance.active
        await state.speak(struct.pack("<h", 1000) * 160, interrupted)
        await state.stop_playback(interrupted)
        second = state.turn()
        await state.speak(struct.pack("<h", 2000) * 160, second)
        await state.event("checkpoint", name="fresh")
        for _ in range(36):
            await asyncio.sleep(.012)
            await state.peer.advance_playout()
        assert interrupted.outcome == "cancelled" and state.peer.stale_after_clear == 0
        assert state.peer.first_played.keys() == {second.id}
        assert state.peer.checkpoints == {"fresh"} and state.peer.played_audio == []
        assert summarize([{"engine": "native", "id": "test", "critical": ["stale playback"]}])["native"]["weighted_score"] is None
    asyncio.run(check())


def test_human_fixture_pack_is_explicit_and_pinned(tmp_path, monkeypatch):
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    for notice in NOTICES:
        name = notice["id"] + "-01.wav"
        (fixtures / name).write_bytes((FIXTURES / name).read_bytes())
    (fixtures / "manifest.json").write_bytes((FIXTURES / "manifest.json").read_bytes())
    monkeypatch.setattr(corpus, "FIXTURES", fixtures)
    source = tmp_path / "source"
    source.mkdir()
    write_wav(source / "purpose-01.wav", struct.pack("<h", 1800) * RATE)
    with pytest.raises(ValueError, match="consent"):
        corpus.import_human("human-local", source, "", ["purpose"])
    assert corpus.import_human("human-local", source, "Volunteer agreed to benchmark", ["purpose"]) == 4
    path = corpus.fixture_directory("human-local")
    quote = make_plan(settings(), scenarios=["purpose"], fixture="human-local")
    assert len(quote["cases"]) == 2
    assert all(case["fixture"] == "human-local" for case in quote["cases"])
    write_wav(path / "purpose-01.wav", struct.pack("<h", 300) * RATE)
    with pytest.raises(ValueError, match="changed"):
        make_plan(settings(), scenarios=["purpose"], fixture="human-local")


def test_stop_cancels_inflight_engine_and_finalizes_run(tmp_path, monkeypatch):
    plan = make_plan(settings(), engine="native", scenarios=["purpose"])
    original = read_catalog()
    monkeypatch.setattr(lab, "ROOT", tmp_path)
    monkeypatch.setattr(lab, "read_catalog", lambda: original)
    cancelled = []

    async def wait_forever(self, *_args, **_kwargs):
        (tmp_path / "results" / "test-run" / "stop").touch()
        try:
            await asyncio.sleep(15)
        finally:
            cancelled.append(True)

    monkeypatch.setattr(lab.GeminiLive, "run", wait_forever)
    result = asyncio.run(lab.run_plan(settings(), plan, Decimal("1"), "test-run"))
    assert result["status"] == "partial" and result["reason"] == "Stopped by the operator."
    assert not result["rows"] and cancelled == [True]
