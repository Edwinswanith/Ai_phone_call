"""The call of 28 December 2026, 17:23. People near the phone talked without a pause, and Mira stayed silent for 23 seconds."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.audio.vad.vad_analyzer import VADState

from app.api.mira_phone import JUMBLED, NOISE_ONLY, NOISY
from app.services.mira_gemini import MiraTurn, function_reply
from app.voice.mira_providers import RecognitionResult, RecognitionWord
from test_mira_muffled_line import line_for
from test_mira_phone import phone  # noqa: F401
from test_mira_relisten import answer, heard_turns
from test_mira_whole_calls import tell

QUESTION = "Which time suits you?"


def on(phone, scenario, *plans, last=f"Dr Meera Kulkarni is free tomorrow. {QUESTION}"):  # noqa: F811
    async def call():
        line = line_for(phone, *plans)
        line.live = [(None, 0, 0, 0)] * 20
        line.voice.final_wait, line.voice.empty_wait = .05, .5
        line.voice.last_turn, line.talk.engine.last_reply = MiraTurn(last, "reply"), last
        try:
            await scenario(line)
        finally:
            await line.voice.stop()

    asyncio.run(call())


@pytest.fixture(autouse=True)
def detector(monkeypatch):
    """Any loud sound counts as speech, as talking people do for the real voice detector."""
    monkeypatch.setattr("app.voice.mira_voice.SanaPlaybackVAD", lambda **_: Mock(
        analyze_audio=AsyncMock(side_effect=lambda pcm: VADState.SPEAKING if any(pcm) else VADState.QUIET), cleanup=AsyncMock()))


async def words(line, text, confidence=.95):
    now = line.voice.timeline.cursor / 8000
    spoken = tuple(RecognitionWord(word, confidence, now - .5, now - .1) for word in text.split())
    await line.voice.stt.receive(RecognitionResult(now - .5, now, text, confidence, True, False, now - .1, spoken, now - .5, line.voice.stt.generation))


def finished(line):
    """Mira's sentence has been played."""
    line.voice._cancel_playback_timeout()
    line.voice.playback, line.voice.playback_end_sample = None, line.voice.timeline.cursor


def spoken(line):
    return [event["text"] for event in line.events if event["event"] == "speak"]


def test_noise_without_words_gets_a_question_instead_of_silence(phone):  # noqa: F811
    async def scenario(line):
        await line.play(NOISE_ONLY - 1, True)
        assert not spoken(line)
        await line.play(2, True)
        await asyncio.sleep(.1)
        assert spoken(line) == [f"{NOISY} {QUESTION}"]
        assert line.talk.engine.last_reply.endswith(QUESTION) and heard_turns(line)[-1]["audio_note"] == "constant_noise"

    on(phone, scenario)


def test_the_noise_does_not_cut_mira_and_she_listens_again_after_it(phone):  # noqa: F811
    async def scenario(line):
        await line.play(NOISE_ONLY + 1, True)
        await asyncio.sleep(.1)
        await line.play(4, True)
        assert line.voice.playback and len(spoken(line)) == 1
        finished(line)
        await line.play(1, True)
        assert line.voice.input
        await line.play(NOISE_ONLY + 1, True)
        await asyncio.sleep(.1)
        assert "quieter place" in spoken(line)[1]
        finished(line)
        await line.play(NOISE_ONLY + 1, True)
        await asyncio.sleep(.1)
        assert "I'll end the call here" in spoken(line)[2] and line.voice.said_goodbye

    on(phone, scenario)


def test_a_sentence_followed_by_noise_is_answered(phone):  # noqa: F811
    async def scenario(line):
        await line.play(2, True)
        await words(line, "I have a knee pain")
        await line.play(4, True)
        await asyncio.sleep(.6)
        assert spoken(line) == ["I'm sorry to hear that. Since when do you have it?"] and heard_turns(line)[-1]["heard"] == "I have a knee pain"

    on(phone, scenario, tell("Since when do you have it?"))


def test_jumbled_talk_is_not_used(phone):  # noqa: F811
    async def scenario(line):
        for _ in range(int(JUMBLED) + 2):
            await line.play(1, True)
            if not spoken(line):
                await words(line, "cook for the guys", .4)
        assert spoken(line) == [f"{NOISY} {QUESTION}"] and not line.voice.unanswered

    on(phone, scenario)


def test_a_long_clear_story_is_not_interrupted(phone):  # noqa: F811
    async def scenario(line):
        for _ in range(16):
            await line.play(1, True)
            await words(line, "and then my knee started to hurt")
        assert not spoken(line) and line.voice.input

    on(phone, scenario)


def test_an_emergency_in_the_noise_is_heard(phone):  # noqa: F811
    async def scenario(line):
        for text in ("cook for the guys", "he is unconscious", "come here", "come here", "come here", "come here", "come here"):
            await line.play(1, True)
            if not line.voice.noise_goes_on:
                await words(line, text, .5)
        await asyncio.sleep(.6)
        assert heard_turns(line)[-1]["intent"] == "phone_emergency"

    on(phone, scenario)


@pytest.mark.parametrize("seconds", [1, 4])
def test_a_normal_pause_works_as_before(phone, seconds):  # noqa: F811
    async def scenario(line):
        await line.play(seconds, True)
        await line.play(1, False)
        assert not line.voice.noise_goes_on and not line.voice.audio_speech and not spoken(line)

    on(phone, scenario)


def test_noise_at_the_booking_question_never_books(phone):  # noqa: F811
    async def scenario(line):
        engine = line.talk.engine
        engine.name, engine.reason_asked = "Kishore", True
        engine.state.slots = [slot for slot in engine.calendar if slot["id"] == "D06-20261225-0900"]
        turn = engine._run_action("prepare_booking", {"slot_id": "D06-20261225-0900"})
        assert turn.pending
        line.voice.last_turn = turn
        await line.play(NOISE_ONLY + 1, True)
        await asyncio.sleep(.1)
        assert "Shall I book it?" in spoken(line)[0] and line.talk.booked() == []

    on(phone, scenario)


def slow_model(line, reply, seconds=.25):
    async def think(*_, **__):
        await asyncio.sleep(seconds)
        return function_reply(tell(reply))

    line.talk.engine.generate.side_effect = think


async def talk(line, seconds, text=None):
    """Somebody speaks for this long and then pauses."""
    await line.play(seconds, True)
    if text and line.voice.input:
        await words(line, text)
    await line.play(.1, False)


@pytest.mark.parametrize("voices, answered", [(4, True), (1, False)])
def test_voices_near_the_phone_cannot_cancel_every_answer(phone, voices, answered):  # noqa: F811
    async def scenario(line):
        line.voice.quick_settle = .01
        slow_model(line, "Sure. What is the visit about?")
        await talk(line, 2, "So tomorrow I want to come")
        for _ in range(voices):
            await asyncio.sleep(.12)  # The answer is being prepared when the next voice comes.
            await talk(line, 3.6, "come here")
        await line.play(.2, True)
        if answered:
            await asyncio.sleep(.4)
        assert bool(spoken(line)) == answered

    on(phone, scenario)


def test_a_booking_question_still_hears_every_new_word(phone):  # noqa: F811
    async def scenario(line):
        voice = line.voice
        voice.last_turn = MiraTurn("Shall I book it?", "prepare_booking", pending={"readback": "x"})
        voice.pending_task, voice.cancelled, voice.unanswered_from = asyncio.create_task(asyncio.sleep(9)), 3, -60.0
        await voice.speech_start()
        assert voice.input and not voice.noise_goes_on

    on(phone, scenario)


def test_clear_speech_that_live_recognition_missed_is_listened_to_again(phone):  # noqa: F811
    """17:55: twelve seconds of clear speech without a word from live recognition were called noise."""
    async def scenario(line):
        line.again = [answer("I want to come tomorrow because my knee hurts", .9)]
        await line.play(4.5, True)
        await line.play(1.7, False)
        await line.play(4, True)
        await asyncio.sleep(.6)
        assert spoken(line) == ["I'm sorry to hear that. Since when do you have it?"] and len(line.clips) == 1 and len(line.clips[0][0]) > 8 * 8000  # Both parts, up to the limit

    on(phone, scenario, tell("Since when do you have it?"))


def test_an_old_sound_does_not_make_new_speech_noise(phone):  # noqa: F811
    async def scenario(line):
        line.voice.final_wait = 5
        await line.play(1, True)
        await line.play(8, False)
        await line.play(5, True)
        await asyncio.sleep(.1)
        assert not spoken(line) and line.voice.input

    on(phone, scenario)
