"""A faint sound behind the caller must not stop Mira. The caller's own voice always must.

On 24 December 2026, 15:13, sounds twenty times quieter than the caller cut the booking question short again and again.
"""

import asyncio
import math
from array import array
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.audio.g711 import pcm_to_ulaw
from pipecat.audio.vad.vad_analyzer import VADState

from app.voice.mira_phone_identity import PhoneGemini
from app.voice.mira_providers import RecognitionResult, RecognitionWord
from app.voice.mira_voice import MiraVoiceSession, VoiceLevel
from test_mira_phone import CALL_ID, CALLER, phone  # noqa: F401

READBACK = "So, that's Dr Meera Kulkarni, on Monday, 28 December, at 10:00 AM, for Edwin. Shall I book it?"


def sound(decibels):
    size = 10 ** (decibels / 20) * 32768 * math.sqrt(2)
    return array("h", (int(size * math.sin(index * .4)) for index in range(160))).tobytes()


class Line:
    """Mira is speaking, and the test decides what the line carries."""

    def __init__(self, phone, monkeypatch):  # noqa: F811
        _, repo, _, _ = phone
        call, _ = repo.reserve(CALL_ID, CALLER, 180)
        self.events, self.state = [], VADState.QUIET
        monkeypatch.setattr("app.voice.mira_voice.SanaPlaybackVAD", lambda **_: Mock(
            analyze_audio=AsyncMock(side_effect=lambda _: self.state), cleanup=AsyncMock()))

        async def emit(event):
            self.events.append(event["event"])

        self.voice = MiraVoiceSession(PhoneGemini(repo, call), emit, settle=5, final_wait=5)
        self.voice.ignore_faint = self.voice.plan_all_speech = True
        self.voice.speaking_text = lambda: READBACK
        self.voice.playback = SimpleNamespace(id=1, turn_id=1, pending=None)

    async def hear(self, decibels, seconds, talking=True):
        self.state = VADState.SPEAKING if talking else VADState.QUIET
        for _ in range(int(seconds * 50)):
            await self.voice.audio(pcm_to_ulaw(sound(decibels)))

    async def words(self, text, confidence=.9, final=False):
        now = self.voice.timeline.cursor / 8000
        words = tuple(RecognitionWord(word, confidence, now - .2, now) for word in text.split())
        await self.voice.from_provider(RecognitionResult(now - .3, now, text, confidence, final, final, now, words))

    @property
    def stopped(self):
        return "clear" in self.events


def on(phone, monkeypatch, scenario):  # noqa: F811
    async def run():
        line = Line(phone, monkeypatch)
        try:
            await scenario(line)
        finally:
            await line.voice.stop()

    asyncio.run(run())


def test_a_faint_sound_does_not_stop_her(phone, monkeypatch):  # noqa: F811
    async def scenario(line):
        await line.hear(-70, .4, talking=False)
        await line.hear(-44, 1)
        await line.hear(-70, .6, talking=False)
        assert not line.stopped and line.voice.playback and line.voice.input is None
    on(phone, monkeypatch, scenario)


def test_the_callers_voice_stops_her_at_once(phone, monkeypatch):  # noqa: F811
    async def scenario(line):
        await line.hear(-70, .4, talking=False)
        await line.hear(-24, .1)
        assert line.stopped and line.voice.input.barged_in
    on(phone, monkeypatch, scenario)


def test_a_soft_start_that_grows_stops_her(phone, monkeypatch):  # noqa: F811
    async def scenario(line):
        await line.hear(-45, .3)
        assert not line.stopped
        await line.hear(-24, .1)
        assert line.stopped
    on(phone, monkeypatch, scenario)


@pytest.mark.parametrize("text", ("wait", "yes", "no", "another doctor please", "hello"))
def test_soft_words_stop_her_and_are_kept(phone, monkeypatch, text):  # noqa: F811
    async def scenario(line):
        await line.hear(-44, .8)
        await line.words(text)
        assert line.stopped and [value[1] for value in line.voice.input.expected.values()] == [text]
        assert line.voice.input.block_confirmation  # Said over the question, so it can never book anything by itself.
    on(phone, monkeypatch, scenario)


def test_soft_words_that_arrive_after_the_sound_still_count(phone, monkeypatch):  # noqa: F811
    async def scenario(line):
        await line.hear(-44, .5)
        await line.hear(-70, .3, talking=False)
        await line.words("wait please", final=True)
        assert line.stopped and line.voice.input.ends_at is not None
    on(phone, monkeypatch, scenario)


@pytest.mark.parametrize(("text", "confidence"), (("the", .9), ("on monday 28 december", .9), ("some noise there", .3)))
def test_a_stray_word_her_own_echo_or_a_guess_does_not_stop_her(phone, monkeypatch, text, confidence):  # noqa: F811
    async def scenario(line):
        await line.hear(-44, .8)
        await line.words(text, confidence)
        assert not line.stopped
    on(phone, monkeypatch, scenario)


def test_someone_still_talking_softly_when_she_finishes_is_heard(phone, monkeypatch):  # noqa: F811
    async def scenario(line):
        await line.hear(-44, .5)
        line.voice.playback = None
        await line.hear(-44, .1)
        assert line.voice.input and not line.voice.input.barged_in and not line.stopped
    on(phone, monkeypatch, scenario)


def test_a_soft_speaker_lowers_the_limit():
    level = VoiceLevel()
    assert level.voice == -38
    for _ in range(3):
        for _ in range(10):
            level.add(sound(-32))
        level.finished()
        level.understood()
    assert level.voice == pytest.approx(-46, abs=.5)


@pytest.mark.parametrize("words", ("Who are you?", "Am I speaking to the receptionist? Who are you?"))
def test_she_introduces_herself_as_the_receptionist(phone, words):  # noqa: F811
    _, repo, _, _ = phone
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    engine = PhoneGemini(repo, call)
    engine.hospital = "Apollo Hospital"
    assert engine.identity_turn(words, True).reply == "I'm Mira, the receptionist at Apollo Hospital. How can I help you?"


@pytest.mark.parametrize("words", ("Are you a real person?", "Is this AI?", "Am I talking to a robot?", "Are you human?", "Is this a computer?"))
def test_a_direct_question_gets_an_honest_answer(phone, words):  # noqa: F811
    _, repo, _, _ = phone
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    reply = PhoneGemini(repo, call).identity_turn(words, True).reply
    assert reply.startswith("I'm Mira, the digital receptionist at") and "not a person" in reply
