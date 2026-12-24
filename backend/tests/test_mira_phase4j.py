"""Offline replays for Mira's public search and provider audio coordinates."""

import asyncio
from dataclasses import replace
from datetime import date

import pytest
from google.genai import types
from pipecat.audio.vad.vad_analyzer import VADState

from app.services.mira_gemini import function_reply
from app.voice.mira_search import parse_search_update
from app.voice.mira_timeline import CAPTURE_HEADER, CapturePacket, SampleMap
from app.voice.mira_providers import RecognitionWord
from app.voice.mira_voice import PublicSearchContext, Utterance, VoiceEvent
from test_mira_attribution import QUIET, TEXT, VOICE, make_voice, packet


def test_sample_map_distinguishes_offsets_and_capture_gaps():
    mapping = SampleMap()
    mapping.begin(1)
    for sequence in range(3):
        mapping.write(sequence * 160, CapturePacket(1, sequence, sequence * 160))
    assert mapping.offset(160, 480) == 0
    mapping.write(480 + 72 * 160, CapturePacket(1, 75, 75 * 160))
    assert mapping.offset(480, 640) == 11520
    assert mapping.offset(320, 640) is None
    assert mapping.offset(480, 641) is None
    mapping.write(480 + 73 * 160, CapturePacket(1, 77, 77 * 160))
    assert mapping.offset(630, 650) is None  # Missing browser packet despite equal backend/provider deltas.
    assert mapping.evidence(480, 800)[0]["source"] == [12000, 12160]
    mapping.begin(2)
    mapping.write(13000, CapturePacket(2, 0, 0))
    assert mapping.offset(0, 160) == 13000


class CountingRecognizer:
    def __init__(self):
        self.samples = 0
        self.finalizes = 0
        self.suppress = False

    async def start(self, *_):
        pass

    async def send(self, audio):
        if self.suppress:
            return 0
        self.samples += len(audio)
        return len(audio)

    async def finalize(self):
        self.finalizes += 1

    async def close(self):
        pass


class ControlledVad:
    speaking = False

    async def analyze_audio(self, _):
        return VADState.SPEAKING if self.speaking else VADState.QUIET

    async def cleanup(self):
        pass


@pytest.mark.parametrize("fault", [None, "timestamp", "stale_stream", "missing", "omitted"])
def test_four_turns_trace_actual_controller(tmp_path, fault):
    async def scenario():
        voice, events = make_voice(tmp_path)
        voice.stt = recognizer = CountingRecognizer()
        voice.vad = vad = ControlledVad()
        epoch, sequence = 1, 0

        async def feed(audio, frames):
            nonlocal sequence
            for _ in range(frames):
                await voice.audio(CAPTURE_HEADER.pack(epoch, sequence, sequence * 160) + audio)
                sequence += 1

        for index, silence in enumerate((10, 95, 8, 200)):
            if index:
                for event in ("playback_started", "playback_voiced", "playback_finished"):
                    await voice.event(VoiceEvent(event=event, playback_id=voice.playback_id, audio_kind="mock_audio"))
            omitted = fault == "omitted" and index == 1
            if omitted:
                recognizer.suppress = True
                await feed(QUIET, 72)
                recognizer.suppress = False
                silence -= 72
            await feed(QUIET, silence)
            start = voice.timeline.cursor / 8000
            vad.speaking = True
            await feed(VOICE, 50)
            if fault == "missing" and index == 1:
                sequence += 1
            vad.speaking = False
            await feed(QUIET, 24)
            gap = 11520 if fault == "omitted" and index >= 1 else 0
            assert voice.timeline.cursor - gap == recognizer.samples == voice.sample_map.written
            onset = start - (1.44 if fault == "timestamp" and index == 1 else gap / 8000)
            first = packet(TEXT, onset=onset, end=onset + .9, coverage=recognizer.samples / 8000)
            generation = 1 if fault == "stale_stream" and index == 1 else voice.sample_map.generation
            first = replace(first, stream_generation=generation, window_start=onset)
            await asyncio.sleep(.01)
            await voice.from_provider(first)
            if index == 0:
                await voice.from_provider(first)
            await asyncio.wait_for(voice.pending_task, 1)
            diagnostic = [e for e in events if e["event"] == "recognition_diagnostic"][-1]
            expected = {"timestamp": "outside_utterance_audio", "stale_stream": "stale_provider_stream",
                        "missing": "unmapped_provider_audio", "omitted": "matching_audio_span"}
            assert diagnostic["reason"] == (expected[fault] if fault and index == 1 else
                                             "duplicate_result" if index == 0 else "matching_audio_span")
            assert diagnostic["timeline"]["provider_acknowledged_samples"] is None
            assert diagnostic["timeline"]["backend_admitted_samples"] == recognizer.samples + gap
            if gap:
                assert diagnostic["provider_start"] == pytest.approx(start)
        assert sum(e["event"] == "turn_diagnostic" for e in events) == 4
        assert recognizer.finalizes == 4
        await voice.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize(("spoken", "field", "value"), [
    ("Ah, tomorrow evening.", "period", "evening"),
    ("This coming Friday.", "day", "2030-01-11"),
    ("No, I meant Saturday.", "day", "2030-01-12"),
    ("Actually, after four.", "hour", 4),
    ("Any time in the morning.", "period", "morning"),
    ("The following week.", "last_day", "2030-01-20"),
    ("A different cardiologist.", "specialty", "cardiology"),
    ("On Wednesday afternoon instead.", "period", "afternoon"),
    ("Next Friday.", "alternatives", ("2030-01-11", "2030-01-18")),
    ("Cancel it on Friday.", None, None),
    ("Friday or Saturday.", "alternatives", ("2030-01-11", "2030-01-12")),
])
def test_contextual_search_holdout(spoken, field, value):
    directory = [{"id": "D01", "name": "Dr Ananya Deshmukh", "department": "Cardiology"},
                 {"id": "D02", "name": "Dr Rohan Iyer", "department": "Cardiology"}]
    update = parse_search_update(spoken, date(2030, 1, 7), "2030-01-08", directory)
    assert getattr(update, field) == value if field else update is None


def test_public_corrections_keep_grounded_fields_without_creating_proposals(tmp_path):
    voice, _ = make_voice(tmp_path)
    directory = voice.engine.repo.directory()
    context = PublicSearchContext("D01", "Dr Ananya Deshmukh", date(2030, 1, 7), 1, 1)

    def follow(text):
        parsed = parse_search_update(text, context.anchor, context.day, directory)
        assert parsed
        return voice._resolve_search(context, parsed, directory)

    assert follow("Tomorrow evening").intent == "get_available_slots"
    assert (context.doctor_id, context.day, context.period) == ("D01", "2030-01-08", "evening")
    assert follow("No, I meant Saturday").intent == "get_available_slots"
    assert (context.doctor_id, context.day, context.period) == ("D01", "2030-01-12", "evening")
    assert follow("Actually, after four").intent == "availability_time_clarification"
    assert follow("4 PM").intent == "get_available_slots"
    assert (context.local_time, context.after) == ("16:00", True)
    assert follow("Any time in the morning").intent == "get_available_slots"
    assert (context.local_time, context.period) == (None, "morning")
    assert follow("A different cardiologist").intent == "get_available_slots"
    assert (context.doctor_id, context.day, context.period) == ("D02", "2030-01-12", "morning")
    assert follow("The following week").intent == "get_available_slots"
    assert (context.day, context.last_day) == ("2030-01-14", "2030-01-20")
    assert voice.engine.snapshot()["pending"] is None


def test_public_planner_excludes_private_history_and_write_tools(tmp_path):
    async def scenario():
        voice, _ = make_voice(tmp_path)
        voice.engine.state.history.append((types.Content(role="user", parts=[types.Part.from_text(
            text="private test sentinel",
        )]),))

        async def generate(contents, config):
            assert all("private test sentinel" not in str(item) for item in contents)
            assert {fn.name for fn in config.tools[0].function_declarations} == {
                "search_doctors", "get_doctor_details", "get_available_slots", "ask_clarification",
            }
            return function_reply(("prepare_booking", {}))

        voice.engine.generate = generate
        result = await voice.engine.respond("Show available slots", public_only=True)
        assert result.tool_calls[0]["outcome"] == "confidence_read_only"
        assert voice.engine.snapshot()["pending"] is None

    asyncio.run(scenario())


def test_same_unresolved_time_escalates_without_dropping_doctor_or_date(tmp_path):
    from time import perf_counter

    voice, _ = make_voice(tmp_path)
    voice.date_clarification = PublicSearchContext(
        "D01", "Dr Ananya Deshmukh", date(2030, 1, 7), 0, 1,
        day="2030-01-08", uncertain=(), expires_at=perf_counter() + 20,
    )
    prompts = []
    for _ in range(4):
        voice.turn_id += 1
        result = voice._public_date_turn(
            Utterance(voice.turn_id, generation=voice.playback_id), "After four", None,
            (RecognitionWord("After", .99), RecognitionWord("four", .99)),
            voice.engine.repo.directory, eligible=True,
        )
        assert result
        prompts.append(result.reply)
        if voice.date_clarification:
            assert (voice.date_clarification.doctor_id, voice.date_clarification.day) == ("D01", "2030-01-08")
            voice.playback_id += 1
            voice.date_clarification.expires_at = perf_counter() + 20
    assert len(set(prompts)) == 4
    assert result.intent == "handoff"
    assert voice.engine.snapshot()["pending"] is None
