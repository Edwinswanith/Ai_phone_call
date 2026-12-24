"""Phase 4D event replays with reconstructed audio and independent safety cases."""

import asyncio
from dataclasses import replace

import pytest
from pipecat.audio.g711 import pcm_to_ulaw

from app.services.mira_appointments import SqliteMiraRepository, VERIFICATION_SECONDS
from app.services.mira_gemini import clean_reply
from app.voice.mira_attribution import classify_confidence, diagnostic_text
from app.voice.mira_providers import RecognitionWord
from app.voice.mira_voice import MiraVoiceSession, VoiceEvent
from test_mira_attribution import QUIET, TEXT, VOICE, ReplayVad, make_voice, packet, start_span
from test_mira_voice import NOW, acknowledge, conversation, new_proposal


def test_phase4d_honorific_confidence(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path)
        await start_span(voice)
        capture = packet(low_word="doctor", onset=.24, end=4.16, coverage=4.64)
        known = {"doctor": .8339844, "Ananya": .99316406, "Deshmukh": .9995117}
        words = tuple(replace(word, confidence=known.get(word.text, word.confidence)) for word in capture.words)
        await voice.from_provider(replace(capture, confidence=.8339844, words=words))
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("intent") == "get_available_slots" for event in events)
        assert voice.engine.state.slots
        await voice.stop()

    asyncio.run(scenario())


def test_phase4d_supported_low_energy_prefix(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path)
        voice.vad = ReplayVad(starts=36, ends=287)
        quiet_speech = pcm_to_ulaw((150).to_bytes(2, "little", signed=True) * 160)
        for index in range(287):
            frame = quiet_speech if 8 <= index < 13 else VOICE if 13 <= index < 264 else QUIET
            await voice.audio(frame)
        text = "List available appointment slots for Ananya Deshmukh on December 24"
        await voice.from_provider(packet(text, onset=.16, end=5.29, coverage=5.52))
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("reason") == "audio_supported_prefix" for event in events)
        assert any(event.get("event") == "final" and event["text"] == text for event in events)
        await voice.stop()

    asyncio.run(scenario())


def test_phase4d_two_finals_resolve_obsolete_interim(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path)
        await start_span(voice)
        await voice.from_provider(packet("Um actually could you check", onset=.16, end=1.48, coverage=1.58,
                                         final=False))
        await voice.from_provider(packet("Actually could you check", onset=.22, end=1.30, coverage=1.60))
        second = packet("available appointments for Ananya Deshmukh tomorrow", onset=1.65, end=4.16)
        await voice.from_provider(replace(second, window_start=1.60))
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("intent") == "get_available_slots" for event in events)
        assert sum(event["event"] == "turn_diagnostic" for event in events) == 1
        await voice.stop()

    asyncio.run(scenario())


def test_phase4d_withdrawal_during_readback_retires_proposal(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path, "P030")
        pending = await new_proposal(voice.engine)
        await voice._speak(voice.engine.repeat(pending), 0)
        old_playback = voice.playback_id
        await start_span(voice)
        await voice.from_provider(packet("Yes, but no. Please do not book it."))
        await asyncio.wait_for(voice.pending_task, 1)
        assert voice.engine.snapshot()["pending"] is None
        assert not voice.engine.repo.appointments("operator", voice.engine.session_id)
        assert any(event.get("intent") == "proposal_withdrawn" for event in events)
        assert not any(event.get("intent") == "readback" and event["id"] > old_playback for event in events)
        await voice.stop()

    asyncio.run(scenario())


def test_phase4d_calendar_year_is_not_a_verification_code(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path)
        text = "List available appointment slots for Ananya Deshmukh on December 24, 2026."
        await start_span(voice)
        await voice.from_provider(packet(text))
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("event") == "final" and event["text"] == text for event in events)
        assert any(event.get("intent") == "get_available_slots" for event in events)
        await voice.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("delivered,reply,confidence,expected", [
    (True, "Tomorrow", .98, "get_available_slots"),
    (True, "Tomorrow", .81, "availability_date_clarification"),
    (True, "Yes", .98, "availability_date_clarification"),
    (False, "Tomorrow", .98, "availability_context_expired"),
])
def test_mira_clarifies_only_the_date_for_a_confirmed_doctor(
    tmp_path, monkeypatch, delivered, reply, confidence, expected,
):
    from datetime import datetime

    from app.services.mira_dataset import KOLKATA
    from app.voice import mira_voice

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2030, 1, 7, 9, tzinfo=KOLKATA)

    monkeypatch.setattr(mira_voice, "datetime", FixedDateTime)

    async def scenario():
        voice, events = make_voice(tmp_path)
        calls = []
        original = voice.engine.generate

        async def generate(*args):
            calls.append(args)
            return await original(*args)

        voice.engine.generate = generate
        await start_span(voice)
        await voice.from_provider(packet("Please list the available appointment slots with", end=2, coverage=2.10))
        second = packet("Ananya Deshmukh tomorrow", onset=2.16, low_word="tomorrow")
        await voice.from_provider(replace(second, window_start=2.10))
        await asyncio.wait_for(voice.pending_task, 1)
        prompt = next(e for e in events if e["event"] == "speak")
        assert prompt["text"] == "Which date should I check for Dr Ananya Deshmukh?"
        assert not calls and voice.engine.snapshot()["pending"] is None
        if delivered:
            for marker in ("playback_started", "playback_voiced", "playback_finished"):
                await voice.event(VoiceEvent(event=marker, playback_id=prompt["id"], audio_kind="mock_audio"))
        else:
            await voice.event(VoiceEvent(event="playback_finished", playback_id=prompt["id"] + 1))
        voice.vad.starts, voice.vad.ends = 255, 320
        for index in range(238, 321):
            await voice.audio(VOICE if 247 <= index < 295 else QUIET)
        answer = packet(reply, onset=5.02, end=5.56, coverage=6.4)
        await voice.from_provider(replace(answer, window_start=4.74, confidence=confidence,
                                          words=tuple(replace(w, confidence=confidence) for w in answer.words)))
        await asyncio.wait_for(voice.pending_task, 1)
        latest = next(e for e in reversed(events) if e["event"] == "speak")
        assert latest["intent"] == expected
        assert not calls and voice.engine.snapshot()["pending"] is None
        if expected == "get_available_slots":
            assert voice.engine.state.slots
            assert all(s["doctor_id"] == "D01" and s["starts_at"].startswith("2030-01-08")
                       for s in voice.engine.state.slots)
        await voice.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("text,low_word,intent", [
    ("Check slots with Ananya Deshmukh tomorrow", "ananya", "availability_doctor_clarification"),
    ("Check slots with Ananya Deshmukh or Vikram Balan tomorrow", "tomorrow", "uncertain_speech"),
    ("Check slots with Ananya Deshmukh tomorrow morning", "tomorrow", "availability_date_clarification"),
    ("Do not book any appointment with Ananya Deshmukh tomorrow", "tomorrow", "uncertain_speech"),
])
def test_mira_date_clarification_preserves_other_uncertainty(tmp_path, text, low_word, intent):
    async def scenario():
        voice, events = make_voice(tmp_path)
        await start_span(voice)
        await voice.from_provider(packet(text, low_word=low_word))
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("intent") == intent for event in events)
        if intent == "availability_date_clarification":
            assert voice.date_clarification.period == "morning"
        elif intent == "availability_doctor_clarification":
            assert voice.date_clarification.doctor_id == ""
        else:
            assert voice.date_clarification is None
        assert voice.engine.snapshot()["pending"] is None
        await voice.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("text,low,duplicate,pending,expected_reason,read_only", [
    ("Could you look for openings with Dr Meera Iyer this Friday", "dr", False, False, None, True),
    ("Any appointment with Doctor Meera Iyer in the evening", "doctor", True, False,
     "low_confidence_doctor_or_detail", False),
    ("Is Doctor Meera available", "doctor", False, False, "low_confidence_doctor_or_detail", False),
    ("Look up appointments with Dr Meera Iyer tomorrow", "iyer", False, False,
     "low_confidence_doctor_or_detail", False),
    ("Would an appointment on Saturday work", "saturday", False, False, "low_confidence_date_or_time", False),
    ("Could we check cardiology appointments", "cardiology", False, False, "low_confidence_specialty", False),
    ("Please see if any appointment is open", "please", False, False, None, True),
    ("Not tomorrow, check available appointments on Friday", "not", False, False, "low_confidence_content", False),
    ("Sure please proceed", "sure", False, True, "low_confidence_appointment_authorization", False),
    ("Yes do not move it", "not", False, True, "low_confidence_appointment_authorization", False),
    ("Verify patient P030", "p030", False, False, "low_confidence_patient_verification", False),
])
def test_independent_confidence_holdout(text, low, duplicate, pending, expected_reason, read_only):
    doctors = [{"name": "Dr Meera Iyer", "specialization": "Cardiology"},
               {"name": "Dr Meera Rao", "specialization": "General Medicine"}]
    if duplicate:
        doctors.append(dict(doctors[0]))
    words = tuple(RecognitionWord(token, .81 if clean_reply(token) == low else .98) for token in text.split())
    _, reason, restricted = classify_confidence(text, .81, words, pending=pending, doctors=lambda: doctors)
    assert (reason, restricted) == (expected_reason, read_only)


@pytest.mark.parametrize("text,redacted", [
    ("Are there slots on 7 February 2030 at 11:30?", False),
    ("Find openings for February 7th, 2030.", False),
    ("Could I move my appointment to 2030-02-07 at 9:45 am?", False),
    ("Please verify patient P030", False),
    ("It is 407193", True),
    ("it is four oh seven one nine three", True),
    ("my code is 20 30", True),
    ("I was given 47 81 33", True),
    ("Check 2030-99-01", True),
    ("Check February 7th, 2030, and the OTP is 281907", True),
    ("May 12 34 56", True),
])
def test_independent_scheduling_and_privacy_holdout(text, redacted):
    assert (diagnostic_text(text) != text) is redacted


def test_stale_verification_never_exposes_codes_or_blocks_calendar_request(tmp_path):
    async def scenario():
        now = NOW
        repo = SqliteMiraRepository(tmp_path / "verification.db", lambda: now)
        engine = conversation(repo)
        await engine.respond("Please verify patient P030")
        code = repo.inbox(engine.owner, engine.session_id)["code"]
        assert diagnostic_text(f"It is {code[:3]}", verification_pending=True) == "[verification code omitted]"
        date_question = "Any appointments with Ananya Deshmukh on January 8, 2030 at 10:30 AM?"
        assert (await engine.respond(date_question)).intent == "get_available_slots"
        now += VERIFICATION_SECONDS + 1
        assert not engine.snapshot()["verification_pending"]
        assert (await engine.respond(code)).intent == "verification"
        assert code not in str(engine.state.history)
        result = await engine.respond(date_question)
        assert result.intent == "get_available_slots" and "10:30 AM" in result.reply

    asyncio.run(scenario())


@pytest.mark.parametrize("withdrawal", ["Please do not book that slot", "Actually, no. Leave it for now."])
def test_unseen_withdrawal_after_acknowledged_readback(tmp_path, withdrawal):
    async def scenario():
        voice, _ = make_voice(tmp_path, "P001")
        engine = voice.engine
        before = engine.repo.appointments(engine.owner, engine.session_id)
        pending = await new_proposal(engine)
        ref = acknowledge(engine, pending)
        result = await engine.respond(withdrawal, heard_proposal=ref)
        assert result.intent == "proposal_withdrawn"
        assert (await engine.respond("Yes, book it", heard_proposal=ref)).result is None
        assert engine.repo.appointments(engine.owner, engine.session_id) == before

    asyncio.run(scenario())


@pytest.mark.parametrize("unsupported_prefix", [False, True])
def test_uncertain_withdrawal_suspends_without_replaying(tmp_path, unsupported_prefix):
    async def scenario():
        voice, events = make_voice(tmp_path, "P030")
        pending = await new_proposal(voice.engine)
        ref = acknowledge(voice.engine, pending)
        if unsupported_prefix:
            voice.vad = ReplayVad()
            for index in range(237):
                await voice.audio(VOICE if 13 <= index < 208 else QUIET)
            await voice.from_provider(packet("Yes, but no. Please do not book it."))
            assert any(event.get("reason") == "outside_utterance_audio" for event in events)
        else:
            await start_span(voice)
            await voice.from_provider(packet("Please do not book this slot", low_word="not"))
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("intent") == "withdrawal_unclear" for event in events)
        assert not any(event.get("intent") == "readback" for event in events)
        revised = voice.engine.snapshot()["pending"]
        assert revised["generation"] > ref.generation and not revised["acknowledged"]
        assert (await voice.engine.respond("Yes, book it", heard_proposal=ref)).result is None
        await voice.stop()

    asyncio.run(scenario())


def test_finalized_interim_ignored_but_independent_late_interim_retained(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path)
        voice.vad = ReplayVad(ends=277)
        for index in range(277):
            await voice.audio(VOICE if 8 <= index < 254 else QUIET)
        await voice.from_provider(packet(TEXT, coverage=4.40))
        await voice.from_provider(packet("Could you check", onset=.16, end=1.1, coverage=4.40, final=False))
        continuation = packet("not tomorrow but on Friday", onset=4.42, end=4.96, coverage=5.01, final=False)
        await voice.from_provider(replace(continuation, window_start=4.4))
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("reason") == "finalized_interim" for event in events)
        assert any(event.get("reason") == "unresolved_interim" for event in events)
        assert sum(event["event"] == "turn_diagnostic" for event in events) == 1
        assert not voice.engine.state.history
        await voice.stop()

    asyncio.run(scenario())


def test_uniform_background_does_not_establish_early_speech(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path)
        voice.vad = ReplayVad()
        background = pcm_to_ulaw((115).to_bytes(2, "little", signed=True) * 160)
        for index in range(237):
            await voice.audio(VOICE if 16 <= index < 208 else background)
        await voice.from_provider(packet())
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("reason") == "outside_utterance_audio" for event in events)
        assert not voice.engine.state.history
        await voice.stop()

    asyncio.run(scenario())


def test_echo_after_playback_boundary_cannot_confirm(tmp_path):
    async def scenario():
        voice, events = make_voice(tmp_path, "P030")
        pending = await new_proposal(voice.engine)
        voice.vad = ReplayVad()
        for _ in range(8):
            await voice.audio(QUIET)
        await voice._speak(voice.engine.repeat(pending), 0)
        for marker in ("playback_started", "playback_voiced", "playback_finished"):
            await voice.event(VoiceEvent(event=marker, playback_id=voice.playback_id, audio_kind="mock_audio"))
        for index in range(8, 237):
            await voice.audio(VOICE if 8 <= index < 208 else QUIET)
        await voice.from_provider(packet("Yes, book it", onset=.14))
        await asyncio.wait_for(voice.pending_task, 1)
        assert any(event.get("reason") == "outside_utterance_audio" for event in events)
        assert not voice.engine.repo.appointments("operator", voice.engine.session_id)
        await voice.stop()

    asyncio.run(scenario())


def test_offline_appointment_conversation_from_availability_to_cancellation(tmp_path):
    async def scenario():
        repo = SqliteMiraRepository(tmp_path / "complete.db", lambda: NOW)
        engine = conversation(repo, "P030")
        events = []

        async def emit(event):
            events.append(event)

        voice = MiraVoiceSession(engine, emit, settle=.001)

        async def say(text):
            await voice.event(VoiceEvent(event="mock_turn", text=text))
            await asyncio.wait_for(voice.pending_task, 1)
            reply = next(event for event in reversed(events) if event["event"] == "speak")
            for marker in ("playback_started", "playback_voiced", "playback_finished"):
                await voice.event(VoiceEvent(event=marker, playback_id=reply["id"], audio_kind="mock_audio"))
            return reply

        assert (await say("Any open slots with Ananya Deshmukh on January 8, 2030?"))["intent"] == "get_available_slots"
        abandoned = (await say("The first slot please"))["pending"]
        assert (await say("On second thought, please don't book it."))["intent"] == "proposal_withdrawn"
        assert not repo.appointments(engine.owner, engine.session_id)
        assert (await say("Could I come at 10:30 AM on January 8, 2030 instead?"))["intent"] == "get_available_slots"
        booking = (await say("The first slot please"))["pending"]
        assert booking["id"] != abandoned["id"] and "10:30 AM" in booking["readback"]
        result = (await say("Yes, book it"))["result"]
        assert result["operation"] == "book"
        appointment_id = result["appointment"]["id"]
        assert (await say(f"Move appointment {appointment_id} to Wednesday"))["intent"] == "get_available_slots"
        moved = (await say("The second slot please"))["pending"]
        assert moved["operation"] == "reschedule"
        assert (await say("Yes, move it"))["result"]["operation"] == "reschedule"
        cancel = (await say(f"Cancel appointment {appointment_id}"))["pending"]
        assert cancel["operation"] == "cancel"
        assert (await say("Yes, cancel it"))["result"]["appointment"]["status"] == "cancelled"
        assert len([e for e in events if e.get("authorization") == "committed"]) == 3
        await voice.stop()

    asyncio.run(scenario())
