"""Offline replay of the Phase 4B handoff and confidence boundary."""

import asyncio
import json
from pathlib import Path

import pytest
from pipecat.audio.g711 import pcm_to_ulaw
from pipecat.audio.vad.vad_analyzer import VADState

from app.services.mira_appointments import SqliteMiraRepository
from app.services.mira_gemini import MockMiraGemini, function_reply
from app.voice.mira_providers import recognition_result
from app.voice.mira_voice import MiraVoiceSession, VoiceEvent
from test_mira_live_providers import NOW, conversation, new_proposal

TEXT = "Could you check if doctor Ananya Deshmukh has any open appointments tomorrow?"
VOICE = pcm_to_ulaw((1800).to_bytes(2, "little", signed=True) * 160)
QUIET = b"\xff" * 160


class ReplayVad:
    def __init__(self, starts=36, ends=237):
        self.index, self.starts, self.ends = 0, starts, ends

    async def analyze_audio(self, _):
        self.index += 1
        return VADState.SPEAKING if self.starts <= self.index < self.ends else VADState.QUIET

    async def cleanup(self):
        pass


class OfflineNova:
    async def start(self, *_):
        pass

    async def send(self, _):
        pass

    async def finalize(self):
        pass

    async def close(self):
        pass


def packet(text=TEXT, *, onset=.16, end=4.16, coverage=4.7399373, low_word=None, final=True):
    words = text.split()
    step = (end - onset) / len(words)
    data = [{"word": word, "start": onset + index * step, "end": onset + (index + 1) * step,
             "confidence": .774 if word.rstrip("?,.!").casefold() == low_word else .98}
            for index, word in enumerate(words)]
    return recognition_result(json.dumps({
        "type": "Results", "start": 0, "duration": coverage, "is_final": final,
        "speech_final": final, "channel": {"alternatives": [{"transcript": text, "confidence": .97, "words": data}]},
    }))


@pytest.mark.parametrize(("onset", "low_word"), [(.16, None), (.50, "could"), (.16, "any"), (.78, None)])
def test_phase_4b_request_reaches_planner(tmp_path: Path, onset, low_word):
    async def scenario():
        repo = SqliteMiraRepository(tmp_path / "demo.sqlite3", lambda: NOW)
        engine = conversation(repo)
        events = []

        async def emit(event):
            events.append(event)

        voice = MiraVoiceSession(engine, emit, stt=OfflineNova(), settle=.015, final_wait=.12)
        voice.vad = ReplayVad()
        for index in range(1, 238):
            await voice.audio(VOICE if round(onset * 50) < index <= 208 else QUIET)
        await voice.from_provider(packet(onset=onset, low_word=low_word))
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("text") == TEXT for event in events if event["event"] == "final")
        assert any(event.get("intent") == "get_available_slots" for event in events)
        await voice.stop()

    asyncio.run(scenario())


def make_voice(tmp_path, verified=None):
    repo = SqliteMiraRepository(tmp_path / "replay.sqlite3", lambda: NOW)
    engine = conversation(repo, verified)
    events = []

    async def emit(event):
        events.append(event)

    return MiraVoiceSession(engine, emit, stt=OfflineNova(), settle=.025, final_wait=.15), events


async def start_span(voice, *, frames=237):
    voice.vad = ReplayVad()
    for index in range(1, frames + 1):
        await voice.audio(VOICE if 8 < index <= 208 else QUIET)


@pytest.mark.parametrize(("text", "low_word", "reason"), [
    (TEXT, "ananya", "low_confidence_doctor_or_detail"),
    (TEXT, "tomorrow", "low_confidence_date_or_time"),
    ("Can I come at eleven in the morning?", "eleven", "low_confidence_date_or_time"),
    ("Verify patient P030", "p030", "low_confidence_patient_verification"),
    ("Yes, book it", "yes", "low_confidence_appointment_authorization"),
])
def test_uncertain_critical_words_do_not_reach_planner_or_write(tmp_path, text, low_word, reason):
    async def scenario():
        voice, events = make_voice(tmp_path, "P030" if low_word == "yes" else None)
        if low_word == "yes":
            pending = await new_proposal(voice.engine)
            voice.engine.repo.acknowledge("operator", voice.engine.session_id, pending["id"], pending["generation"])
        await start_span(voice)
        await voice.from_provider(packet(text, low_word=low_word))
        await asyncio.wait_for(voice.pending_task, 1)
        turn = next(event for event in events if event["event"] == "turn_diagnostic")
        assert (turn["reason"], turn["gemini"]) == (reason, "not_invoked")
        assert not any(event.get("result") for event in events)
        await voice.stop()

    asyncio.run(scenario())


def test_duplicate_and_revised_interim_settle_once(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path)
        await start_span(voice)
        interim = packet("Could you check", end=1.1, coverage=1.2, final=False)
        await voice.from_provider(interim)
        await voice.from_provider(packet(onset=.22))
        task = voice.pending_task
        await voice.from_provider(packet(onset=.22))
        assert voice.pending_task is task
        await asyncio.wait_for(task, 1)
        await voice.from_provider(packet(onset=.22))
        assert sum(event["event"] == "turn_diagnostic" for event in events) == 1
        reasons = [event["reason"] for event in events if event["event"] == "recognition_diagnostic"]
        assert "duplicate_result" in reasons and "closed_audio_span" in reasons
        assert any(event.get("intent") == "get_available_slots" for event in events)
        await voice.stop()

    asyncio.run(scenario())


def test_early_prefix_without_local_audio_evidence_stays_rejected(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path)
        voice.vad = ReplayVad()
        for index in range(1, 238):
            await voice.audio(VOICE if 27 < index < 208 else QUIET)
        await voice.from_provider(packet())
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("reason") == "outside_utterance_audio" for event in events)
        assert any(event.get("reason") == "no_attributed_final" for event in events)
        assert not voice.engine.state.history
        await voice.stop()

    asyncio.run(scenario())


def test_prior_turn_and_cross_boundary_final_are_rejected(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path)
        await start_span(voice)
        await voice.from_provider(packet())
        await asyncio.wait_for(voice.pending_task, 1)
        for event in ("playback_started", "playback_voiced", "playback_finished"):
            await voice.event(VoiceEvent(event=event, playback_id=voice.playback_id, audio_kind="mock_audio"))
        voice.vad.starts, voice.vad.ends = 280, 410
        for index in range(238, 411):
            await voice.audio(VOICE if 268 <= index < 390 else QUIET)
        await voice.from_provider(packet())
        await voice.from_provider(packet("Past turn crossing the boundary", onset=4.0, end=6.2, coverage=7))
        await voice.from_provider(packet("Can you hear me", onset=5.36, end=7.7, coverage=8.2))
        await asyncio.wait_for(voice.pending_task, 1)
        assert sum(event.get("reason") == "closed_audio_span" for event in events) == 2
        results = [event["text"] for event in events if event["event"] == "final"]
        assert results == [TEXT, "Can you hear me"]
        await voice.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("phrase,reason", [
    ("No, sorry", "conflicting_finals"),
    ("but Saturday", "get_available_slots"),
])
def test_conflicting_final_or_late_correction_cannot_confirm(tmp_path, phrase, reason):
    async def scenario():
        voice, events = make_voice(tmp_path, "P030")
        proposal = await new_proposal(voice.engine)
        voice.engine.repo.acknowledge("operator", voice.engine.session_id, proposal["id"], proposal["generation"])
        await start_span(voice)
        await voice.from_provider(packet("Yes book it", onset=.16, end=1.2))
        await voice.from_provider(packet(phrase, onset=.16 if phrase.startswith("No") else 1.22))
        await asyncio.wait_for(voice.pending_task, 1)
        assert not voice.engine.repo.appointments("operator", voice.engine.session_id)
        assert any(event.get("reason") == reason and event.get("authorization") == "withheld" for event in events)
        await voice.stop()

    asyncio.run(scenario())


def test_interrupted_readback_requires_new_playback_and_rejects_stale_ack(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path, "P030")
        proposal = await new_proposal(voice.engine)
        await voice._speak(voice.engine.repeat(proposal), 0)
        old_playback = voice.playback_id
        await start_span(voice)
        for event in ("playback_started", "playback_voiced", "playback_finished"):
            await voice.event(VoiceEvent(event=event, playback_id=old_playback, audio_kind="mock_audio"))
        await voice.from_provider(packet("Yes book it"))
        await asyncio.wait_for(voice.pending_task, 1)
        assert not voice.engine.repo.appointments("operator", voice.engine.session_id)
        assert any(event.get("authorization") == "withheld" for event in events)
        assert voice.playback_id > old_playback
        await voice.stop()

    asyncio.run(scenario())


def test_read_only_confidence_path_rejects_unexpected_write_tool(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path, "P030")
        slot = voice.engine.repo.slots("D01")[0]["id"]

        async def malicious(_messages, config):
            assert all(tool.name != "prepare_booking" for tool in config.tools[0].function_declarations)
            return function_reply(("prepare_booking", {"slot_id": slot}))

        voice.engine.generate = malicious
        await start_span(voice)
        await voice.from_provider(packet(low_word="could"))
        await asyncio.wait_for(voice.pending_task, 1)
        assert any({"name": "prepare_booking", "outcome": "confidence_read_only"} in event.get("tool_calls", [])
                   for event in events)
        assert voice.engine.snapshot()["pending"] is None
        await voice.stop()

    asyncio.run(scenario())


def test_verification_fragments_redacted_from_diagnostics_and_planner(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path)
        voice.engine.repo.initiate_verification("operator", voice.engine.session_id, "P030")
        code = voice.engine.repo.inbox("operator", voice.engine.session_id)["code"]
        voice.engine.generate = MockMiraGemini(voice.engine)
        await start_span(voice)
        await voice.from_provider(packet(code[:3], end=1.2, coverage=1.25, final=False))
        await voice.from_provider(packet("My code is " + code))
        await asyncio.wait_for(voice.pending_task, 1)
        assert code not in str(events) and code[:3] not in [
            event.get("text") for event in events if event["event"] in {"recognition_diagnostic", "interim"}
        ]
        assert not voice.engine.state.history
        await voice.stop()

    asyncio.run(scenario())


def test_spoken_demo_patient_reference_can_request_verification(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path)
        await start_span(voice)
        await voice.from_provider(packet("Please verify patient P030"))
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("intent") == "initiate_patient_verification" for event in events)
        code = voice.engine.repo.inbox("operator", voice.engine.session_id)["code"]
        assert code not in str(events)
        await voice.stop()

    asyncio.run(scenario())
